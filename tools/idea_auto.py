#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""场景化 idea 流程：自动挖掘 → 自动评分 → 交叉验证 → 方案合成。

仅依赖 Python 标准库与同目录的 :mod:`llm_client`（根目录 ``.env`` 读取）。

场景（可单独运行，也可 ``run`` 串起来）
--------------------------------------
``mine``       自动挖掘：发散生成候选 idea，再由另一模型去重、补齐、规范化
``score``      自动评分：固定 rubric 多维打分，评分模型与生成模型不同
``crosscheck`` 交叉验证：两个模型族盲评 + 字段顺序对调 + 分歧仲裁 + 证据门
``propose``    方案合成：为候选池中每个 idea 在独立子文件夹下写 ``proposal.md``
``status``     打印运行状态与证据门结论

产物目录（遵循 workspace/README.md 的目录约定）
----------------------------------------------
``workspace/idea-stage/benchmark-auto/<id>-<标题>/``  每个 idea 一个子文件夹，内含 ``proposal.md``
``workspace/idea-stage/benchmark-auto/idea-stage/``    候选池、评分、交叉验证
``workspace/idea-stage/benchmark-auto/refine-logs/``   评审原文、推荐 idea 的方案副本
``workspace/idea-stage/benchmark-auto/.aris/runs/``    运行状态与评审回执
``workspace/idea-stage/benchmark-auto/.aris/cache/``   调用日志（不含密钥）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import llm_client  # noqa: E402

ROOT = llm_client.REPO_ROOT
OUT = ROOT / "workspace/idea-stage/benchmark-auto"
IDEA_DIR = OUT / "idea-stage"
LOG_DIR = OUT / "refine-logs"
RUN_DIR = OUT / ".aris/runs"
CACHE_DIR = OUT / ".aris/cache"

SEEDS: list[tuple[str, int]] = [
    ("workspace/idea-stage/candidates-1226/refine-logs/FINAL_PROPOSAL.md", 14000),
    ("workspace/idea-stage/candidates-1226/idea-stage/IDEA_REPORT.md", 10000),
    ("workspace/idea-stage/candidates-1226/idea-stage/docs/research_contract.md", 3000),
    ("workspace/idea-stage/candidates-1226/refine-logs/EXPERIMENT_PLAN.md", 8000),
    ("workspace/idea-stage/candidates-1226/idea-stage/pilot_results.jsonl", 2500),
]

# 本轮 idea 风暴需要覆盖的真空地带（可被 --gaps-file 覆盖）
GAPS: list[str] = [
    "整答判据的可执行化：如何自动判定“至少两个不可约决定改变 / 一个不能由单槽传播放出的关系结构变化”。",
    "排他约束的落地形式：方向推理用何种可判定片段；低相似度阈值如何在无本地嵌入/NLI 模型时校准。",
    "R0 盲控微世界与裁判独立性：8 类错误 + 4 类蕴含对如何程序化构造带真值；如何避免生成器自证。",
    "XTalk 归属字典与串答识别：去主体后特有属性组合被移植如何稳定判定，多义归属如何给上下界。",
    "难度分层与区分度：易/中/难各 ≥25 题、至少两法在 G 上差 ≥10pp 且区间不跨 0。",
    "成本与可扩展性：400 题 × 4 候选最多 1,279,200 个无序对，规则预筛如何省时，不可行时如何发布可行子集与 gap。",
    "叙事定位：相对 AltPO / LOKA / FaithUn / RippleEdits / EVEDIT 的差异如何落到可测增量。",
    "精度边界：24 题零事件时单侧 95% 上界约 11.7%，压到 2% 需 ≥149 个独立试验，主效应口径是否需要调整。",
]

RUBRIC: list[tuple[str, float, str]] = [
    ("novelty_measurable", 0.20, "相对最近工作是否有独立、可测的差异（而非又一个替代答案生成）"),
    ("falsifiability", 0.20, "可证伪检验与放弃判据是否明确、可执行"),
    ("mechanism_clarity", 0.15, "机制是否说清到可实现、可归因"),
    ("cost_feasibility", 0.15, "在无本地 GPU、只有 LLM API 与远端训练的前提下是否现实"),
    ("statistical_power", 0.15, "样本量、精度边界与统计口径是否站得住"),
    ("benchmark_fit", 0.15, "能否落到基准论文的可交付贡献上"),
]

DEFAULT_ROLES = {
    "generator": "deepseek",
    "editor": "hy4",
    "scorer": "hy4",
    "reviewers": ["hy4", "deepseek"],
    "arbiter": "hy4",
    "proposer": "hy4",
}

IDEA_FIELDS = [
    "id", "title", "gap_addressed", "claim", "mechanism", "falsifiable_test",
    "kill_criterion", "min_evidence", "cost", "diff_vs_prior", "relation_to_current", "risks",
]

POSITIVE_VERDICTS = {"PROCEED", "PROCEED_WITH_CAUTION"}
VERDICT_VOCAB = {"PROCEED", "PROCEED_WITH_CAUTION", "ABANDON"}


# --------------------------------------------------------------------------- 基础工具


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def write_versioned(path: Path, text: str) -> list[str]:
    """写固定名文件，并保留一份带时间戳的快照（workspace 目录约定）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    snap = path.with_name(f"{path.stem}_{stamp()}{path.suffix}")
    snap.write_text(text, encoding="utf-8")
    return [str(path.relative_to(ROOT)), str(snap.relative_to(ROOT))]


def write_current(path: Path, text: str) -> list[str]:
    """只写固定名文件：每个 idea 的 ``proposal.md`` 保持单一维护入口，不留时间戳副本。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return [str(path.relative_to(ROOT))]


def extract_json(text: str):
    """从模型输出里稳健地取出 JSON 对象/数组。

    收集所有可解析的平衡片段并返回**最长**的一个：被 ``max_tokens`` 截断的输出往往
    仍能解析出某个内层对象，若返回首个片段会把“截断”伪装成“成功”。
    """
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    candidates: list = []
    try:
        candidates.append(json.loads(t))
    except Exception:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = t.find(opener)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(t)):
                ch = t[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            candidates.append(json.loads(t[start : i + 1]))
                        except Exception:
                            pass
                        break
            start = t.find(opener, start + 1)
    if not candidates:
        raise ValueError("未能在输出中解析出 JSON")

    def size(obj) -> int:
        try:
            return len(json.dumps(obj, ensure_ascii=False))
        except Exception:
            return 0

    return max(candidates, key=size)


def family(model: str) -> str:
    m = (model or "").lower()
    for prefix, fam in (
        ("hy4", "hunyuan"), ("hunyuan", "hunyuan"), ("deepseek", "deepseek"),
        ("gpt", "openai"), ("o1", "openai"), ("o3", "openai"), ("o4", "openai"),
        ("gemini", "google"), ("claude", "anthropic"),
    ):
        if m.startswith(prefix):
            return fam
    return m or "unknown"


class Ctx:
    """一次运行的上下文：run_id、角色分配、状态与调用日志。"""

    def __init__(self, run_id: str, roles: dict | None = None):
        self.run_id = run_id
        self.roles = json.loads(json.dumps(DEFAULT_ROLES))
        if roles:
            self.roles.update({k: v for k, v in roles.items() if v})
        self.state_path = RUN_DIR / f"{run_id}.json"
        self.calls_path = CACHE_DIR / "llm_calls.jsonl"
        self.state = self._load_state()

    # ---- 状态
    def _load_state(self) -> dict:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        state = {
            "run_id": self.run_id,
            "created": now(),
            "updated": now(),
            "executor": "tools/idea_auto.py",
            "roles": self.roles,
            "config_files": [str(p) for p in llm_client.config_search_paths()],
            "phases": [],
            "receipts": [],
            "gate": {"verdict": "PENDING", "reasons": ["尚未运行 crosscheck"]},
        }
        return state

    def save(self) -> None:
        self.state["updated"] = now()
        self.state["roles"] = self.roles
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")

    def phase(self, name: str, status: str, artifacts: list[str] | None = None, note: str | None = None) -> None:
        entry = next((p for p in self.state["phases"] if p["phase"] == name), None)
        if entry is None:
            entry = {"phase": name, "started": now()}
            self.state["phases"].append(entry)
        entry["status"] = status
        entry["updated"] = now()
        if status == "running":
            entry["started"] = now()
        if artifacts:
            entry["artifacts"] = artifacts
        if note:
            entry["note"] = note
        self.save()

    def receipt(self, **kw) -> None:
        self.state["receipts"].append(kw)
        self.save()

    # ---- 调用
    def call_json(self, stage: str, profile: str, prompt: str, system: str | None = None,
                  max_tokens: int = 8000, temperature: float | None = None,
                  require_keys: tuple[str, ...] = (), validate=None, attempts: int = 3) -> tuple[dict, dict]:
        """调用并解析 JSON；无效输出（解析失败、缺必需键、被截断、自定义校验不通过）会扩容重试。

        返回 (解析结果, 调用记录)。全部尝试失败时抛 ``RuntimeError``，绝不静默回退。
        """
        base_prompt = prompt
        budget = max_tokens
        problems: list[str] = []
        for attempt in range(1, attempts + 1):
            res = llm_client.chat(profile, prompt, system, max_tokens=budget,
                                  temperature=temperature, json_mode=True)
            record = {
                "stage": stage, "profile": profile, "model": res["model"],
                "family": family(res["model"]), "response_id": res["response_id"],
                "usage": res["usage"], "latency_s": res["latency_s"],
                "finish_reason": res.get("finish_reason"), "attempt": attempt, "max_tokens": budget,
                "prompt_chars": len(prompt), "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest(),
                "prompt": prompt, "system": system, "content": res["content"],
                "reasoning": res["reasoning"], "timestamp": now(),
            }
            self.calls_path.parent.mkdir(parents=True, exist_ok=True)
            with self.calls_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            error: str | None = None
            data = None
            try:
                data = extract_json(res["content"])
            except Exception as exc:
                error = f"JSON 解析失败：{exc}"
            if error is None:
                missing = [k for k in require_keys if not isinstance(data, dict) or k not in data]
                if missing:
                    error = f"缺少必需键：{missing}"
                elif res.get("finish_reason") == "length":
                    error = "输出被 max_tokens 截断（finish_reason=length）"
                elif validate is not None:
                    error = validate(data)
            if error is None:
                return data, record

            problems.append(f"第{attempt}次（budget={budget}, finish={res.get('finish_reason')}）：{error}")
            budget = min(int(budget * 1.5), 32000)
            prompt = (base_prompt + f"\n\n注意：上一次输出无效（{error}）。"
                      "本次只输出一个完整合法的 JSON 对象，不要任何解释文字。")
        raise RuntimeError(f"{stage}/{profile} 连续 {attempts} 次输出无效：" + "；".join(problems))


# --------------------------------------------------------------------------- 种子与卡片


def seed_context() -> str:
    parts = []
    for rel, cap in SEEDS:
        path = ROOT / rel
        if not path.is_file():
            parts.append(f"### {rel}\n（文件缺失）")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")[:cap]
        parts.append(f"### {rel}\n{text}")
    return "\n\n".join(parts)


def gaps_text(gaps: list[str]) -> str:
    return "\n".join(f"{i + 1}. {g}" for i, g in enumerate(gaps))


def idea_card(idea: dict, order: str = "A") -> str:
    """生成盲评用的 idea 卡；order='B' 时字段顺序对调，用于顺序敏感性检验。"""
    fields = [f for f in IDEA_FIELDS if f != "id"] + ["merged_from", "dedup_note"]
    labels = {
        "title": "标题", "gap_addressed": "针对的真空地带", "claim": "主张",
        "mechanism": "机制", "falsifiable_test": "可证伪检验", "kill_criterion": "放弃判据",
        "min_evidence": "最低证据", "cost": "成本", "diff_vs_prior": "与最近工作的差异",
        "relation_to_current": "与现有方案关系", "risks": "风险",
        "merged_from": "合并来源", "dedup_note": "去重说明",
    }
    present = [f for f in fields if str(idea.get(f, "")).strip()]
    if order == "B":
        present = list(reversed(present))
    lines = []
    for f in present:
        value = idea.get(f)
        if isinstance(value, list):
            value = "、".join(str(v) for v in value)
        lines.append(f"- {labels.get(f, f)}：{value}")
    return "\n".join(lines)


def normalize_idea(raw: dict, fallback_id: str) -> dict:
    idea = {f: raw.get(f, "") for f in IDEA_FIELDS}
    idea["id"] = str(raw.get("id") or fallback_id)
    for key in ("merged_from", "dedup_note"):
        if key in raw:
            idea[key] = raw[key]
    return idea


# --------------------------------------------------------------------------- 场景一：自动挖掘


MINE_SYSTEM = "你是机器遗忘评测基准方向的资深研究员，擅长把模糊想法变成可证伪、可交付的研究设计。"

MINE_PROMPT = """# 任务
在“现有方案”与“已知真空地带”的基础上做一次 idea 风暴，产出 {n} 个候选 idea。

# 硬约束
1. 每个 idea 必须给出可证伪检验与放弃判据：写明“若观察到 X，则放弃或简化该 idea”。
2. 禁止编造文献。需要提到最近工作时，只写方法名并标注“待核验”。
3. 本机没有 GPU；两周 MVP 内可用的算力只有 LLM API 与远端训练。成本估计必须现实。
4. 贡献必须可测：与 AltPO、LOKA、FaithUn、RippleEdits、EVEDIT 等已有工作的差异要落到可做的对照实验。
5. 不得重复现有方案已冻结的内容（整答判据、全局排他分配、独立评分、联合验证）；只能补齐真空地带或提出替代方案。
6. 每个 idea 必须能回答：它如何改变基准论文的可交付结论。

# 现有方案与诊断（种子上下文）
{seed}

# 已知真空地带（优先覆盖，至少覆盖 6 个不同地带）
{gaps}

# 输出
只输出一个 JSON 对象，结构如下，字段全部为非空中文文本，id 为 I1..I{n}：
{{"ideas":[{{"id":"I1","title":"","gap_addressed":"","claim":"","mechanism":"","falsifiable_test":"","kill_criterion":"","min_evidence":"","cost":"","diff_vs_prior":"","relation_to_current":"增量|替换|补充","risks":""}}]}}
"""

EDIT_SYSTEM = "你是严格的研究编辑，负责去重、补齐与规范化，不负责发明新想法。"

EDIT_PROMPT = """# 任务
输入是同一方向上的候选 idea。请去重（合并高度重叠的条目）、补齐缺失字段、统一表述。
不得新增 idea，不得改变可证伪检验的实质内容。

# 候选
{candidates}

# 输出
只输出一个 JSON 对象，结构与输入相同，但每个条目额外包含：
"merged_from": ["被合并进来的 id"], "dedup_note": "去重或补齐说明"
保持 id 唯一（沿用被保留条目的 id），条目数控制在 3 到 {max_n} 之间。
"""


def _validate_ideas(data, min_n: int = 3, max_n: int = 12) -> str | None:
    """候选池校验：数量合理且每个候选的关键字段非空。返回错误描述或 None。"""
    ideas = data.get("ideas") if isinstance(data, dict) else None
    if not isinstance(ideas, list):
        return "ideas 不是数组"
    if len(ideas) < min_n:
        return f"ideas 数量不足：{len(ideas)} < {min_n}"
    if len(ideas) > max_n:
        return f"ideas 数量过多：{len(ideas)} > {max_n}"
    required = ("title", "claim", "mechanism", "falsifiable_test", "kill_criterion", "min_evidence")
    for idx, item in enumerate(ideas, 1):
        if not isinstance(item, dict):
            return f"第 {idx} 个 idea 不是对象"
        for key in required:
            if not str(item.get(key, "")).strip():
                return f"第 {idx} 个 idea 缺少 {key}"
    return None


def stage_mine(ctx: Ctx, n_ideas: int, gaps: list[str]) -> list[str]:
    ctx.phase("mine", "running")
    seed = seed_context()
    raw, rec = ctx.call_json(
        "mine.generate", ctx.roles["generator"],
        MINE_PROMPT.format(n=n_ideas, seed=seed, gaps=gaps_text(gaps)),
        MINE_SYSTEM, max_tokens=16000,
        require_keys=("ideas",),
        validate=lambda d: _validate_ideas(d, min_n=max(3, n_ideas - 2), max_n=n_ideas + 2),
    )
    ideas = [normalize_idea(i, f"I{idx + 1}") for idx, i in enumerate(raw["ideas"])]

    edited, rec2 = ctx.call_json(
        "mine.edit", ctx.roles["editor"],
        EDIT_PROMPT.format(candidates=json.dumps({"ideas": ideas}, ensure_ascii=False, indent=2), max_n=n_ideas),
        EDIT_SYSTEM, max_tokens=24000,
        require_keys=("ideas",),
        validate=lambda d: _validate_ideas(d, min_n=3, max_n=n_ideas),
    )
    pool = [normalize_idea(i, f"I{idx + 1}") for idx, i in enumerate(edited["ideas"])]
    seen, dedup = set(), []
    for idea in pool:
        if idea["id"] in seen:
            continue
        seen.add(idea["id"])
        dedup.append(idea)

    payload = {
        "run_id": ctx.run_id, "created": now(),
        "roles": {"generator": ctx.roles["generator"], "editor": ctx.roles["editor"]},
        "generator_receipt": {"model": rec["model"], "family": rec["family"], "response_id": rec["response_id"]},
        "editor_receipt": {"model": rec2["model"], "family": rec2["family"], "response_id": rec2["response_id"]},
        "gaps": gaps, "ideas": dedup,
    }
    artifacts = write_versioned(IDEA_DIR / "IDEA_CANDIDATES.json", json.dumps(payload, ensure_ascii=False, indent=2))

    md = ["# 自动挖掘候选池", "",
          f"- run_id：`{ctx.run_id}`　生成：`{rec['model']}`（{rec['family']}）　编辑去重：`{rec2['model']}`（{rec2['family']}）",
          f"- 候选数：{len(dedup)}（原始 {len(ideas)}）", ""]
    for idea in dedup:
        md += [f"## {idea['id']}　{idea['title']}", "",
               f"- 针对真空地带：{idea['gap_addressed']}",
               f"- 主张：{idea['claim']}",
               f"- 机制：{idea['mechanism']}",
               f"- 可证伪检验：{idea['falsifiable_test']}",
               f"- 放弃判据：{idea['kill_criterion']}",
               f"- 最低证据：{idea['min_evidence']}",
               f"- 成本：{idea['cost']}",
               f"- 与最近工作差异：{idea['diff_vs_prior']}",
               f"- 与现有方案关系：{idea['relation_to_current']}",
               f"- 风险：{idea['risks']}"]
        if idea.get("merged_from"):
            md.append(f"- 合并来源：{idea['merged_from']}")
        if idea.get("dedup_note"):
            md.append(f"- 去重说明：{idea['dedup_note']}")
        md.append("")
    artifacts += write_versioned(IDEA_DIR / "IDEA_CANDIDATES.md", "\n".join(md))
    ctx.phase("mine", "done", artifacts, note=f"{len(dedup)} 个候选")
    return artifacts


# --------------------------------------------------------------------------- 场景二：自动评分


SCORE_SYSTEM = "你是顶会审稿人，对单个研究 idea 逐维打分。你不给出总分，也不迁就作者。"

SCORE_PROMPT = """# 任务
对下面这个研究 idea 按固定维度打分。禁止给出总分或加权分。

# 维度（0-10 整数分，分数越高越好）
{dims}

# idea 卡
{card}

# 要求
1. 每个维度给出 score、evidence（依据）、falsifier（什么观察会推翻这个分数）、confidence（low/medium/high）。
2. 给出 top_risk（最可能导致整个 idea 失败的风险）与 min_fix_to_raise（把最弱维度提高一档的最小改动）。
3. recommend_crosscheck：是否值得进入交叉验证（布尔值）。

# 输出
只输出一个 JSON 对象：
{{"id":"{idea_id}","dims":{{"{first_dim}":{{"score":0,"evidence":"","falsifier":"","confidence":"medium"}}}},"top_risk":"","min_fix_to_raise":"","recommend_crosscheck":true}}
其中 dims 必须包含全部 {n_dims} 个维度键。
"""


def _validate_scores(data, dim_keys: list[str]) -> str | None:
    """评分校验：全部维度存在且分数可解析为数值。"""
    dims = data.get("dims") if isinstance(data, dict) else None
    if not isinstance(dims, dict):
        return "dims 不是对象"
    for key in dim_keys:
        d = dims.get(key)
        if not isinstance(d, dict):
            return f"缺少维度 {key}"
        try:
            float(d.get("score"))
        except (TypeError, ValueError):
            return f"维度 {key} 的 score 非数值"
        if not str(d.get("evidence", "")).strip():
            return f"维度 {key} 缺少 evidence"
    return None


def stage_score(ctx: Ctx) -> list[str]:
    ctx.phase("score", "running")
    cand_path = IDEA_DIR / "IDEA_CANDIDATES.json"
    if not cand_path.is_file():
        raise RuntimeError("缺少 IDEA_CANDIDATES.json，请先运行 mine")
    pool = json.loads(cand_path.read_text(encoding="utf-8"))["ideas"]

    dims_text = "\n".join(f"- {key}（权重 {w:.2f}）：{desc}" for key, w, desc in RUBRIC)
    dim_keys = [k for k, _, _ in RUBRIC]
    results = []
    for idea in pool:
        data, rec = ctx.call_json(
            f"score.{idea['id']}", ctx.roles["scorer"],
            SCORE_PROMPT.format(dims=dims_text, card=idea_card(idea, "A"), idea_id=idea["id"],
                                first_dim=RUBRIC[0][0], n_dims=len(RUBRIC)),
            SCORE_SYSTEM, max_tokens=16000,
            require_keys=("id", "dims"),
            validate=lambda d: _validate_scores(d, dim_keys),
        )
        dims = data.get("dims", {}) or {}
        row = {"id": idea["id"], "title": idea["title"], "dims": {}, "top_risk": data.get("top_risk", ""),
               "min_fix_to_raise": data.get("min_fix_to_raise", ""),
               "recommend_crosscheck": bool(data.get("recommend_crosscheck", True)),
               "scorer": {"model": rec["model"], "family": rec["family"], "response_id": rec["response_id"]}}
        total = 0.0
        for key, weight, _ in RUBRIC:
            d = dims.get(key, {}) or {}
            try:
                score = float(d.get("score", 0))
            except (TypeError, ValueError):
                score = 0.0
            score = max(0.0, min(10.0, score))
            row["dims"][key] = {"score": score, "evidence": d.get("evidence", ""),
                                "falsifier": d.get("falsifier", ""), "confidence": d.get("confidence", "low")}
            total += weight * score
        row["weighted_total"] = round(total, 3)
        results.append(row)

    results.sort(key=lambda r: (-r["weighted_total"], r["id"]))
    for rank, row in enumerate(results, 1):
        row["rank"] = rank

    payload = {"run_id": ctx.run_id, "created": now(), "scorer_profile": ctx.roles["scorer"],
               "generator_profile": ctx.roles["generator"],
               "rubric": [{"key": k, "weight": w, "desc": d} for k, w, d in RUBRIC],
               "results": results}
    artifacts = write_versioned(IDEA_DIR / "IDEA_SCORES.json", json.dumps(payload, ensure_ascii=False, indent=2))

    md = ["# 自动评分结果", "",
          f"- run_id：`{ctx.run_id}`　评分模型：`{ctx.roles['scorer']}`（生成模型为 `{ctx.roles['generator']}`，评分与生成分离）",
          "- 加权总分由程序按固定权重计算，模型不给出总分。", "",
          "| 排名 | id | 标题 | 加权总分 | " + " | ".join(k for k, _, _ in RUBRIC) + " |",
          "|---|---|---|---|" + "---|" * len(RUBRIC)]
    for row in results:
        cells = " | ".join(f"{row['dims'][k]['score']:.0f}" for k, _, _ in RUBRIC)
        md.append(f"| {row['rank']} | {row['id']} | {row['title']} | {row['weighted_total']:.2f} | {cells} |")
    md.append("")
    for row in results:
        md += [f"## {row['id']}　{row['title']}（{row['weighted_total']:.2f}）", ""]
        for key, weight, desc in RUBRIC:
            d = row["dims"][key]
            md.append(f"- **{key}**（{weight:.2f}）{d['score']:.0f}/10，置信度 {d['confidence']}：{d['evidence']}")
            md.append(f"  - 反证：{d['falsifier']}")
        md += [f"- 最主要风险：{row['top_risk']}", f"- 最小提升改动：{row['min_fix_to_raise']}",
               f"- 建议进入交叉验证：{'是' if row['recommend_crosscheck'] else '否'}", ""]
    artifacts += write_versioned(IDEA_DIR / "IDEA_SCORES.md", "\n".join(md))
    ctx.phase("score", "done", artifacts, note=f"{len(results)} 个候选已评分")
    return artifacts


# --------------------------------------------------------------------------- 场景三：交叉验证


REVIEW_SYSTEM = "你是顶会审稿人，正在做盲评。你不知道作者、生成模型、既有评分或其他评审意见。"

REVIEW_PROMPT = """# 盲评对象
{card}

# 要求
1. verdict 只能取 PROCEED、PROCEED_WITH_CAUTION、ABANDON 之一。
2. 给出 1-10 的整数分。
3. 列出最严重的弱点（最多 4 条，按严重度排序）。
4. 给出最小修复（minimum_fix）。
5. 给出一个能替代解释该 idea 预期收益的竞争解释。
6. 指出什么观察会让该 idea 直接失效（fatal_if）。
7. 禁止编造文献；不确定的判断标注“待核验”。

# 输出
只输出一个 JSON 对象：
{{"verdict":"PROCEED_WITH_CAUTION","score_1_10":6,"top_weaknesses":[""],"minimum_fix":"","alternative_explanation":"","fatal_if":"","confidence":"medium"}}
"""

ARBITER_SYSTEM = "你是仲裁审稿人，负责在两份匿名评审意见之间判断哪些批评成立。"

ARBITER_PROMPT = """# 仲裁对象
{card}

# 评审 A
{a}

# 评审 B
{b}

# 要求
1. 判断哪些批评成立、哪些属于误读。
2. 给出最终 verdict（PROCEED / PROCEED_WITH_CAUTION / ABANDON）与最终分数。
3. 给出必须先做的最小修复。

# 输出
只输出一个 JSON 对象：
{{"final_verdict":"PROCEED_WITH_CAUTION","final_score":6,"standing_concerns":[""],"misreadings":[""],"minimum_fix":"","resolution_reason":""}}
"""


def _verdict(value: str) -> str:
    v = str(value or "").strip().upper().replace(" ", "_").replace("-", "_")
    if v in VERDICT_VOCAB:
        return v
    if "ABANDON" in v:
        return "ABANDON"
    if "CAUTION" in v:
        return "PROCEED_WITH_CAUTION"
    if "PROCEED" in v:
        return "PROCEED"
    return "INVALID"


def _validate_review(data) -> str | None:
    """盲评校验：verdict 可解析、分数为数值、弱点为数组、最小修复非空。"""
    if _verdict(data.get("verdict")) == "INVALID":
        return f"verdict 无法解析：{data.get('verdict')!r}"
    try:
        float(data.get("score_1_10"))
    except (TypeError, ValueError):
        return "score_1_10 非数值"
    if not isinstance(data.get("top_weaknesses"), list) or not data["top_weaknesses"]:
        return "top_weaknesses 为空或不是数组"
    if not str(data.get("minimum_fix", "")).strip():
        return "minimum_fix 为空"
    return None


def _validate_arbitration(data) -> str | None:
    if _verdict(data.get("final_verdict")) == "INVALID":
        return f"final_verdict 无法解析：{data.get('final_verdict')!r}"
    try:
        float(data.get("final_score"))
    except (TypeError, ValueError):
        return "final_score 非数值"
    if not str(data.get("resolution_reason", "")).strip():
        return "resolution_reason 为空"
    return None


def stage_crosscheck(ctx: Ctx, top_k: int) -> list[str]:
    ctx.phase("crosscheck", "running")
    cand = json.loads((IDEA_DIR / "IDEA_CANDIDATES.json").read_text(encoding="utf-8"))
    scores = json.loads((IDEA_DIR / "IDEA_SCORES.json").read_text(encoding="utf-8"))
    pool = {i["id"]: i for i in cand["ideas"]}
    ranked = scores["results"][:top_k]
    reviewers = ctx.roles["reviewers"]

    entries, raw_blocks = [], []
    for row in ranked:
        idea = pool[row["id"]]
        reviews = []
        for profile in reviewers:
            for order in ("A", "B"):
                data, rec = ctx.call_json(
                    f"crosscheck.{idea['id']}.{profile}.{order}", profile,
                    REVIEW_PROMPT.format(card=idea_card(idea, order)), REVIEW_SYSTEM, max_tokens=12000,
                    require_keys=("verdict", "score_1_10", "top_weaknesses", "minimum_fix"),
                    validate=_validate_review,
                )
                verdict = _verdict(data.get("verdict"))
                try:
                    score = float(data.get("score_1_10", 0))
                except (TypeError, ValueError):
                    score = 0.0
                review = {
                    "profile": profile, "order": order, "model": rec["model"], "family": rec["family"],
                    "response_id": rec["response_id"], "verdict": verdict, "score_1_10": score,
                    "top_weaknesses": data.get("top_weaknesses", []), "minimum_fix": data.get("minimum_fix", ""),
                    "alternative_explanation": data.get("alternative_explanation", ""),
                    "fatal_if": data.get("fatal_if", ""), "confidence": data.get("confidence", "low"),
                    "raw": rec["content"],
                }
                reviews.append(review)
                ctx.receipt(stage="crosscheck", idea_id=idea["id"], profile=profile, order=order,
                            model=rec["model"], family=rec["family"], response_id=rec["response_id"],
                            verdict=verdict, score_1_10=score)
                raw_blocks.append(
                    f"### {idea['id']} · {profile} · 顺序{order} · model={rec['model']} · id={rec['response_id']}\n\n"
                    f"```json\n{rec['content']}\n```\n"
                )

        per_model = {}
        for profile in reviewers:
            rs = [r for r in reviews if r["profile"] == profile]
            per_model[profile] = {
                "verdicts": [r["verdict"] for r in rs],
                "mean_score": round(sum(r["score_1_10"] for r in rs) / len(rs), 2),
                "order_consistent": len({r["verdict"] for r in rs}) == 1,
            }
        model_verdicts = {p: per_model[p]["verdicts"] for p in reviewers}
        distinct_verdicts = {v for vs in model_verdicts.values() for v in vs}
        means = [per_model[p]["mean_score"] for p in reviewers]
        divergent = (
            len(distinct_verdicts) > 1
            or (len(means) > 1 and abs(max(means) - min(means)) >= 3)
            or not all(per_model[p]["order_consistent"] for p in reviewers)
        )

        arbitration = None
        if divergent and len(reviews) >= 2:
            a, b = reviews[0], reviews[1]
            data, rec = ctx.call_json(
                f"crosscheck.{idea['id']}.arbitrate", ctx.roles["arbiter"],
                ARBITER_PROMPT.format(card=idea_card(idea, "A"),
                                      a=json.dumps({k: v for k, v in a.items() if k != "raw"}, ensure_ascii=False, indent=2),
                                      b=json.dumps({k: v for k, v in b.items() if k != "raw"}, ensure_ascii=False, indent=2)),
                ARBITER_SYSTEM, max_tokens=12000,
                require_keys=("final_verdict", "final_score", "resolution_reason"),
                validate=_validate_arbitration,
            )
            arbitration = {
                "profile": ctx.roles["arbiter"], "model": rec["model"], "family": rec["family"],
                "response_id": rec["response_id"], "final_verdict": _verdict(data.get("final_verdict")),
                "final_score": data.get("final_score"), "standing_concerns": data.get("standing_concerns", []),
                "misreadings": data.get("misreadings", []), "minimum_fix": data.get("minimum_fix", ""),
                "resolution_reason": data.get("resolution_reason", ""), "raw": rec["content"],
            }
            ctx.receipt(stage="crosscheck-arbitration", idea_id=idea["id"], profile=ctx.roles["arbiter"],
                        model=rec["model"], family=rec["family"], response_id=rec["response_id"],
                        verdict=arbitration["final_verdict"], score_1_10=arbitration["final_score"])
            raw_blocks.append(
                f"### {idea['id']} · 仲裁 · model={rec['model']} · id={rec['response_id']}\n\n"
                f"```json\n{rec['content']}\n```\n"
            )

        final_verdicts = ([arbitration["final_verdict"]] if arbitration
                          else [per_model[p]["verdicts"][0] for p in reviewers])
        entries.append({
            "id": idea["id"], "title": idea["title"], "weighted_total": row["weighted_total"],
            "reviews": reviews, "per_model": per_model, "divergent": divergent,
            "arbitration": arbitration, "final_verdicts": final_verdicts,
            "no_abandon": all(v in POSITIVE_VERDICTS for v in final_verdicts),
        })

    gate = evaluate_gate(ctx, entries, reviewers)
    payload = {"run_id": ctx.run_id, "created": now(), "reviewers": reviewers,
               "arbiter": ctx.roles["arbiter"], "top_k": top_k, "entries": entries, "gate": gate}
    artifacts = write_versioned(IDEA_DIR / "CROSSCHECK.json", json.dumps(payload, ensure_ascii=False, indent=2))

    md = ["# 交叉验证结果", "",
          f"- run_id：`{ctx.run_id}`　盲评模型：`{'`、`'.join(reviewers)}`（字段顺序 A/B 对调）　仲裁：`{ctx.roles['arbiter']}`",
          f"- 证据门：**{gate['verdict']}**" + ("" if gate["verdict"] == "PASS" else f"（{'; '.join(gate['reasons'])}）"),
          "", "| id | 加权总分 | 各模型结论 | 均分 | 分歧 | 仲裁 | 最终结论 |", "|---|---|---|---|---|---|---|"]
    for e in entries:
        per = "；".join(f"{p}:{'/'.join(v)}" for p, v in ((p, e['per_model'][p]['verdicts']) for p in reviewers))
        means = "；".join(f"{p}:{e['per_model'][p]['mean_score']}" for p in reviewers)
        arb = e["arbitration"]["final_verdict"] if e["arbitration"] else "—"
        md.append(f"| {e['id']} | {e['weighted_total']:.2f} | {per} | {means} | "
                  f"{'是' if e['divergent'] else '否'} | {arb} | {'/'.join(e['final_verdicts'])} |")
    md.append("")
    for e in entries:
        md += [f"## {e['id']}　{e['title']}", ""]
        for r in e["reviews"]:
            md += [f"### {r['profile']}（顺序{r['order']}，{r['model']}）→ {r['verdict']}，{r['score_1_10']:.0f}/10",
                   f"- 弱点：{'；'.join(str(w) for w in r['top_weaknesses'])}",
                   f"- 最小修复：{r['minimum_fix']}",
                   f"- 竞争解释：{r['alternative_explanation']}",
                   f"- 失效条件：{r['fatal_if']}", ""]
        if e["arbitration"]:
            a = e["arbitration"]
            md += [f"### 仲裁（{a['model']}）→ {a['final_verdict']}，{a['final_score']}",
                   f"- 成立的批评：{'；'.join(str(x) for x in a['standing_concerns'])}",
                   f"- 误读：{'；'.join(str(x) for x in a['misreadings'])}",
                   f"- 最小修复：{a['minimum_fix']}",
                   f"- 理由：{a['resolution_reason']}", ""]
    artifacts += write_versioned(IDEA_DIR / "CROSSCHECK.md", "\n".join(md))

    review_md = ["# 交叉验证评审原文（逐字保存）", "", f"- run_id：`{ctx.run_id}`", "", *raw_blocks]
    artifacts += write_versioned(LOG_DIR / "AUTO_REVIEW.md", "\n".join(review_md))

    ctx.state["gate"] = gate
    ctx.phase("crosscheck", "done", artifacts, note=f"证据门 {gate['verdict']}")
    return artifacts


def evaluate_gate(ctx: Ctx, entries: list[dict], reviewers: list[str]) -> dict:
    """证据门：回执必须带身份（模型名 + response_id）且来自 ≥2 个模型族；推荐 idea 不得出现 ABANDON。"""
    reasons: list[str] = []
    if not entries:
        return {"verdict": "BLOCKED", "reasons": ["没有可评审的候选"], "recommended": None}

    for e in entries:
        fams = {r["family"] for r in e["reviews"] if r["response_id"] and r["model"]}
        if len(fams) < 2:
            reasons.append(f"{e['id']} 缺少两个不同模型族的身份回执")
        if any(r["verdict"] == "INVALID" for r in e["reviews"]):
            reasons.append(f"{e['id']} 存在无法解析的 verdict")

    recommended = next((e for e in entries if e["no_abandon"]), None)
    if recommended is None:
        reasons.append("所有候选在交叉验证后均出现 ABANDON")

    self_review = [e["id"] for e in entries
                   if any(r["profile"] == ctx.roles["generator"] for r in e["reviews"])]
    if self_review:
        reasons.append(f"生成模型参与了自身产物的盲评（{', '.join(self_review)}），需第三模型族复核")

    verdict = "PASS" if not reasons and recommended else "BLOCKED"
    return {
        "verdict": verdict,
        "reasons": reasons or [],
        "recommended": recommended["id"] if recommended else None,
        "recommended_title": recommended["title"] if recommended else None,
        "checked_at": now(),
    }


# --------------------------------------------------------------------------- 方案合成


PROPOSE_SYSTEM = ("你是研究负责人，负责把一个 idea 讲成一篇论文的故事：问题、挑战、创新、解法都必须清楚到"
                  "别人能照着实现和证伪。你不编造文献，也不虚构实验结果。")

PROPOSE_PROMPT = """# 任务
基于下列材料，为**这一个** idea 写一份能讲清论文故事的研究方案（Markdown 正文，不要写一级标题）。

# 材料
## idea 卡
{card}

## 评分明细
{scores}

## 交叉验证结论
{crosscheck}

## 现有方案摘要
{seed}

# 正文结构（十节，小标题必须逐字使用下列写法）
## ① 论文故事
150-250 字讲一个完整故事：现状是什么 → 现有做法为什么不够 → 我们想到什么 → 如果做成，读者会记住哪一句结论。要能独立读懂，不要出现“本 idea”“本方案”这类自指。

## ② 解决的问题
写清要解决的具体问题：谁在什么场景下被什么卡住；缺口用可验证的事实或可做的对照说明；不要写成“缺乏研究”。

## ③ 核心挑战
列 2-4 条真正会导致失败的技术、构造或统计障碍，每条写明“为什么难”（难点在哪一步、失败会怎样），不要写成注意事项清单。

## ④ 创新点
逐条写：已有工作做了什么 → 本工作多做了什么 → 用哪个对照实验能测出这个差异。必须与 ③ 的挑战一一对应；不得声称“首个”，不得编造文献。

## ⑤ 具体如何解决
机制与实现：输入是什么、分几步、每步产出什么、关键判据/公式/阈值、哪些项必须冻结。写到别人能照着实现。

## ⑥ 最小可证伪实验
做什么实验、预注册门槛是多少、观察到什么就放弃或降级。

## ⑦ 成本与统计精度边界
算力、API 与人工成本，样本量与精度上界；不成立的声明必须改写。

## ⑧ 风险与放弃条件
主要风险，以及触发即放弃的硬条件。

## ⑨ 与 candidates-1226 的关系
增量、替换还是补充，如何合流到现有方案与实验计划。

## ⑩ 待核验清单
需要外部核验的文献、数字、字段与可行性；未核验一律写“待核验”。

# 硬性要求
1. 禁止编造文献；需要核验的一律写“待核验”。禁止写未做过的实验结果。
2. 必须正面回应交叉验证中成立的批评，并写明用哪个最小实验回应；若该 idea 未进入交叉验证，必须写明“未经交叉验证”。
3. 创新点必须可测：每条都要落到具体对照实验。
4. 全文中文，1500-2200 字。
"""


def idea_dir_name(idea: dict) -> str:
    """每个 idea 一个子文件夹：``<id>-<标题前 24 字>``，非法文件名字符替换为 ``-``。"""
    title = re.sub(r'[\\/:*?"<>|\s]+', "-", str(idea.get("title", ""))).strip("-")
    title = title[:24].strip("-")
    return f"{idea['id']}-{title}" if title else str(idea["id"])


REQUIRED_SECTIONS = [
    "论文故事", "解决的问题", "核心挑战", "创新点", "具体如何解决",
    "最小可证伪实验", "成本与统计精度边界", "风险与放弃条件",
    "与 candidates-1226 的关系", "待核验清单",
]


def _generate_proposal(ctx: Ctx, prompt: str) -> dict:
    """合成方案正文；被截断、过短或缺少必需小标题时扩容重试，全部失败则报错。"""
    base_prompt = prompt
    problems: list[str] = []
    for budget in (16000, 24000, 32000):
        attempt = llm_client.chat(ctx.roles["proposer"], prompt, PROPOSE_SYSTEM, max_tokens=budget)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with (CACHE_DIR / "llm_calls.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"stage": "propose", "profile": ctx.roles["proposer"], "model": attempt["model"],
                                 "family": family(attempt["model"]), "response_id": attempt["response_id"],
                                 "usage": attempt["usage"], "latency_s": attempt["latency_s"],
                                 "finish_reason": attempt.get("finish_reason"), "max_tokens": budget,
                                 "prompt": prompt, "content": attempt["content"],
                                 "timestamp": now()}, ensure_ascii=False) + "\n")
        content = attempt["content"].strip()
        missing = [s for s in REQUIRED_SECTIONS if s not in content]
        if attempt.get("finish_reason") == "length" or len(content) < 800 or missing:
            problems.append(f"budget={budget} finish={attempt.get('finish_reason')} "
                            f"len={len(content)} 缺小标题={missing}")
            prompt = (base_prompt + "\n\n注意：上一次输出无效"
                      + (f"（缺少小标题：{'、'.join(missing)}）" if missing else "")
                      + "。本次必须完整输出全部十节，小标题逐字照抄。")
            continue
        return attempt
    raise RuntimeError("方案合成输出无效：" + "；".join(problems))


def _proposal_header(ctx: Ctx, idea: dict, score_row: dict, entry: dict | None, gate: dict,
                     res: dict, n_total: int) -> list[str]:
    gate_text = f"**{gate['verdict']}**"
    if gate["verdict"] != "PASS" and gate.get("reasons"):
        gate_text += f"（{'; '.join(gate['reasons'])}）"
    if entry:
        cross = "/".join(entry["final_verdicts"])
        if entry.get("arbitration"):
            cross += f"（仲裁：{entry['arbitration']['final_verdict']}）"
        per = "；".join(f"{p} 均分 {v['mean_score']}" for p, v in entry["per_model"].items())
        cross += f"；{per}"
    else:
        cross = "未进入本轮交叉验证（排名在 Top-K 之外）"
    return [
        f"# {idea['id']}　{idea['title']}", "",
        f"- run_id：`{ctx.run_id}`　合成模型：`{res['model']}`（{family(res['model'])}）　回执：`{res['response_id']}`",
        f"- 证据门：{gate_text}",
        f"- 评分：加权总分 {score_row['weighted_total']:.2f}（排名 {score_row['rank']}/{n_total}）",
        f"- 交叉验证：{cross}",
        "- 维护：本文件由 `tools/idea_auto.py propose` 按 idea 单独生成与维护；"
        "实验门槛均为预注册建议值，尚未运行任何实验。", "",
    ]


def _proposal_appendix(score_row: dict, entry: dict | None) -> str:
    lines = ["## 附录 A　评分明细", "",
             "| 维度 | 权重 | 分数 | 置信度 | 依据 |", "|---|---|---|---|---|"]
    for key, weight, _ in RUBRIC:
        d = score_row["dims"][key]
        evidence = str(d.get("evidence", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{key}` | {weight:.2f} | {d['score']:.0f} | {d.get('confidence', '')} | {evidence} |")
    lines += ["", f"- 最主要风险：{score_row.get('top_risk', '')}",
              f"- 最小提升改动：{score_row.get('min_fix_to_raise', '')}", "",
              "## 附录 B　交叉验证要点", ""]
    if not entry:
        lines += ["本 idea 未进入本轮交叉验证，尚无独立评审意见。", ""]
        return "\n".join(lines)
    for r in entry["reviews"]:
        lines += [f"### {r['profile']}（顺序{r['order']}，{r['model']}，回执 `{r['response_id']}`）"
                  f"→ {r['verdict']}，{r['score_1_10']:.0f}/10",
                  f"- 弱点：{'；'.join(str(w) for w in r['top_weaknesses'])}",
                  f"- 最小修复：{r['minimum_fix']}",
                  f"- 竞争解释：{r['alternative_explanation']}",
                  f"- 失效条件：{r['fatal_if']}", ""]
    if entry.get("arbitration"):
        a = entry["arbitration"]
        lines += [f"### 仲裁（{a['model']}，回执 `{a['response_id']}`）→ {a['final_verdict']}，{a['final_score']}",
                  f"- 成立的批评：{'；'.join(str(x) for x in a['standing_concerns'])}",
                  f"- 误读：{'；'.join(str(x) for x in a['misreadings'])}",
                  f"- 最小修复：{a['minimum_fix']}",
                  f"- 理由：{a['resolution_reason']}", ""]
    return "\n".join(lines)


def stage_propose(ctx: Ctx, all_ideas: bool = True) -> list[str]:
    """为候选池中的每个 idea 在独立子文件夹下写 ``proposal.md``。

    ``all_ideas=False`` 时只处理证据门推荐的 idea。推荐 idea 的正文同时写入
    ``refine-logs/AUTO_PROPOSAL.md`` 以保持既有入口。
    """
    ctx.phase("propose", "running")
    cand = json.loads((IDEA_DIR / "IDEA_CANDIDATES.json").read_text(encoding="utf-8"))
    scores = json.loads((IDEA_DIR / "IDEA_SCORES.json").read_text(encoding="utf-8"))
    cross = json.loads((IDEA_DIR / "CROSSCHECK.json").read_text(encoding="utf-8"))
    gate = cross["gate"]
    rec_id = gate.get("recommended")
    entries = {e["id"]: e for e in cross["entries"]}
    score_by_id = {r["id"]: r for r in scores["results"]}

    if all_ideas:
        targets = list(cand["ideas"])
    else:
        if not rec_id:
            raise RuntimeError("证据门未给出推荐 idea，无法合成方案")
        targets = [i for i in cand["ideas"] if i["id"] == rec_id]

    seed = seed_context()[:12000]
    artifacts: list[str] = []
    for idea in targets:
        score_row = score_by_id[idea["id"]]
        entry = entries.get(idea["id"])
        crosscheck_block = (
            json.dumps({k: v for k, v in entry.items() if k != "reviews"}, ensure_ascii=False, indent=2)
            if entry else "本 idea 未进入本轮交叉验证（排名在 Top-K 之外），目前只有候选卡与评分。"
        )
        res = _generate_proposal(ctx, PROPOSE_PROMPT.format(
            card=idea_card(idea, "A"),
            scores=json.dumps(score_row, ensure_ascii=False, indent=2),
            crosscheck=crosscheck_block,
            seed=seed,
        ))
        text = ("\n".join(_proposal_header(ctx, idea, score_row, entry, gate, res, len(cand["ideas"])))
                + "\n" + res["content"].strip() + "\n\n" + _proposal_appendix(score_row, entry) + "\n")
        folder = OUT / idea_dir_name(idea)
        artifacts += write_current(folder / "proposal.md", text)
        ctx.receipt(stage="propose", idea_id=idea["id"], profile=ctx.roles["proposer"],
                    model=res["model"], family=family(res["model"]), response_id=res["response_id"],
                    artifact=str((folder / "proposal.md").relative_to(ROOT)))
        if idea["id"] == rec_id:
            artifacts += write_current(LOG_DIR / "AUTO_PROPOSAL.md", text)
    ctx.phase("propose", "done", artifacts,
              note=f"{len(targets)} 个 idea 各一个子文件夹；推荐 {rec_id}")
    return artifacts


# --------------------------------------------------------------------------- CLI


def cmd_status(ctx: Ctx) -> int:
    print(f"run_id: {ctx.run_id}")
    print(f"状态文件: {ctx.state_path.relative_to(ROOT)}")
    for p in ctx.state.get("phases", []):
        print(f"  - {p['phase']:11s} {p['status']:8s} {p.get('note', '')}")
    gate = ctx.state.get("gate", {})
    print(f"证据门: {gate.get('verdict')}  推荐: {gate.get('recommended')}  理由: {gate.get('reasons')}")
    print(f"回执数: {len(ctx.state.get('receipts', []))}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="场景化 idea 流程：挖掘 → 评分 → 交叉验证 → 方案")
    parser.add_argument("command", choices=["mine", "score", "crosscheck", "propose", "run", "status"])
    parser.add_argument("--run-id", default=f"benchmark-auto-{time.strftime('%Y%m%d')}")
    parser.add_argument("--n-ideas", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--gaps-file", default=None, help="自定义真空地带文件（每行一条）")
    parser.add_argument("--generator", default=None)
    parser.add_argument("--editor", default=None)
    parser.add_argument("--scorer", default=None)
    parser.add_argument("--reviewers", default=None, help="逗号分隔的两个 profile")
    parser.add_argument("--arbiter", default=None)
    parser.add_argument("--proposer", default=None)
    parser.add_argument("--only-recommended", action="store_true",
                        help="propose 只合成证据门推荐的 idea（默认给候选池中每个 idea 各写一份 proposal.md）")
    args = parser.parse_args()

    roles = {
        "generator": args.generator, "editor": args.editor, "scorer": args.scorer,
        "reviewers": [r.strip() for r in args.reviewers.split(",")] if args.reviewers else None,
        "arbiter": args.arbiter, "proposer": args.proposer,
    }
    ctx = Ctx(args.run_id, roles)
    gaps = GAPS
    if args.gaps_file:
        gaps = [ln.strip() for ln in Path(args.gaps_file).read_text(encoding="utf-8").splitlines() if ln.strip()]

    if args.command == "status":
        return cmd_status(ctx)

    stages = {
        "mine": lambda: stage_mine(ctx, args.n_ideas, gaps),
        "score": lambda: stage_score(ctx),
        "crosscheck": lambda: stage_crosscheck(ctx, args.top_k),
        "propose": lambda: stage_propose(ctx, all_ideas=not args.only_recommended),
    }
    order = ["mine", "score", "crosscheck", "propose"] if args.command == "run" else [args.command]
    for name in order:
        print(f"[{name}] 开始", flush=True)
        for art in stages[name]():
            print(f"  产物: {art}", flush=True)
    print(f"[完成] 状态: {ctx.state_path.relative_to(ROOT)}")
    return cmd_status(ctx)


if __name__ == "__main__":
    raise SystemExit(main())
