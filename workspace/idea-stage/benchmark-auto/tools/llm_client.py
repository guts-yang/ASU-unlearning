#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""根目录 API 配置读取 + 统一 LLM 调用（仅依赖 Python 标准库）。

本文件是 ``benchmark-auto/tools/`` 下的自包含副本（与仓库根 ``tools/llm_client.py`` 同源）。

配置读取顺序
------------
1. 环境变量 ``LLM_CONFIG_FILE`` 指向的文件（若设置）
2. 本目录的上一级 ``<benchmark-auto>/.env``
3. 从该目录向上最多 8 级父目录的 ``.env``（例如 ``/usr/local/workspace/.env``）
4. 进程环境变量（优先级最高，可临时覆盖文件中的同名键）

同级目录中先出现的键不被后出现的覆盖；进程环境变量覆盖所有文件值。
密钥只从上述来源读取，不写入任何产物、日志或报告。

配置档（profile）
-----------------
| profile    | 端点类型          | 键                                              | 默认 base_url                                              |
|------------|-------------------|-------------------------------------------------|------------------------------------------------------------|
| ``hy4``    | OpenAI 兼容       | ``LLM_API_KEY`` / ``Hy4_TOKEN``                | 必须由 ``LLM_BASE_URL`` 给出                              |
| ``deepseek`` | OpenAI 兼容     | ``DEEPSEEK_API_KEY``                            | ``https://api.deepseek.com/chat/completions``              |
| ``gpt``    | OpenAI 兼容       | ``OPENAI_API_KEY`` / ``GPT_API_KEY``            | ``https://api.openai.com/v1/chat/completions``             |
| ``gemini`` | Gemini 原生       | ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``         | ``https://generativelanguage.googleapis.com/v1beta``       |

模型名分别取 ``LLM_MODEL`` / ``DEEPSEEK_MODEL`` / ``OPENAI_MODEL`` (``GPT_MODEL``) /
``GEMINI_MODEL``；未配置密钥的 profile 视为不可用，调用时抛 ``LLMError``。

命令行
------
``python3 tools/llm_client.py config``   打印解析结果（密钥掩码）
``python3 tools/llm_client.py ping``     对每个可用 profile 发一次最小请求
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

# 自包含副本：本文件位于 ``<benchmark-auto>/tools/``，parents[1] 即 benchmark-auto 目录。
BASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BASE_DIR  # 兼容 idea_auto.py 的引用

GEMINI_DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_DEFAULT_MODEL = "gemini-2.5-pro"
OPENAI_DEFAULT_BASE = "https://api.openai.com/v1/chat/completions"
DEEPSEEK_DEFAULT_BASE = "https://api.deepseek.com/chat/completions"


class LLMError(RuntimeError):
    """配置缺失或调用失败。"""


# --------------------------------------------------------------------------- 配置


def config_search_paths() -> list[Path]:
    """返回按优先级排列的候选配置文件路径（去重、仅保留存在的）。"""
    paths: list[Path] = []
    override = os.environ.get("LLM_CONFIG_FILE")
    if override:
        paths.append(Path(override).expanduser())
    paths.append(BASE_DIR / ".env")
    for parent in BASE_DIR.parents[:8]:
        paths.append(parent / ".env")
    seen: set[Path] = set()
    found: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if rp.is_file():
            found.append(rp)
    return found


def _split_inline_comment(value: str) -> tuple[str, str]:
    """拆出行内注释：``a  # b`` → ``("a", "b")``。只识别空白后的 ``#``，避免误伤 URL 片段。"""
    for sep in (" #", "\t#"):
        idx = value.find(sep)
        if idx != -1:
            return value[:idx].strip(), value[idx + len(sep) :].strip()
    return value.strip(), ""


def parse_env_file(path: Path) -> dict[str, str]:
    """解析极简 ``KEY=VALUE`` 文件：忽略空行与 ``#`` 注释，支持 ``export`` 前缀、引号与行内注释。"""
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value[:1] in "\"'":
            quote = value[0]
            end = value.find(quote, 1)
            value = value[1:end] if end != -1 else value[1:]
        else:
            value, _comment = _split_inline_comment(value)
        if key:
            out[key] = value
    return out


def parse_env_model_alternates(path: Path) -> dict[str, list[str]]:
    """从 ``*_MODEL`` 行的行内注释里收集备用模型名，例如 ``GEMINI_MODEL=a  # b`` 得到 ``{"GEMINI_MODEL": ["b"]}``。"""
    out: dict[str, list[str]] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        if not key.upper().endswith("MODEL"):
            continue
        _value, comment = _split_inline_comment(value.strip())
        tokens = [t for t in re.split(r"[\s,;]+", comment) if re.fullmatch(r"[A-Za-z0-9._-]+", t)]
        if tokens:
            out[key] = tokens
    return out


def load_model_alternates() -> dict[str, list[str]]:
    """按 :func:`config_search_paths` 合并备用模型名（先出现的键不被覆盖）。"""
    alts: dict[str, list[str]] = {}
    for path in config_search_paths():
        for key, tokens in parse_env_model_alternates(path).items():
            alts.setdefault(key, tokens)
    return alts


def load_env() -> dict[str, str]:
    """按 :func:`config_search_paths` 合并文件配置，再让进程环境变量覆盖。"""
    env: dict[str, str] = {}
    for path in config_search_paths():
        for key, value in parse_env_file(path).items():
            env.setdefault(key, value)
    for key, value in os.environ.items():
        if key in env or key.split("_")[0] in {"LLM", "OPENAI", "GPT", "GEMINI", "GOOGLE", "DEEPSEEK", "Hy4"}:
            env[key] = value
    return env


def _first(env: dict[str, str], *keys: str) -> str | None:
    for key in keys:
        value = env.get(key)
        if value:
            return value
    return None


def _first_key(env: dict[str, str], *keys: str) -> tuple[str | None, str | None]:
    for key in keys:
        value = env.get(key)
        if value:
            return key, value
    return None, None


def _normalize_openai_url(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return url + "/chat/completions"


def _normalize_gemini_base(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/models"):
        url = url[: -len("/models")]
    return url


def _normalize_model(model: str | None) -> str | None:
    if model and model.startswith("models/"):
        return model.split("/", 1)[1]
    return model


def resolve_profiles(env: dict[str, str] | None = None) -> dict[str, dict]:
    """把环境配置解析成 profile 表；``available`` 表示密钥与端点是否齐备。"""
    env = load_env() if env is None else env

    specs = [
        {
            "name": "hy4",
            "provider": "openai",
            "keys": ("LLM_API_KEY", "Hy4_TOKEN"),
            "bases": ("LLM_BASE_URL",),
            "models": ("LLM_MODEL",),
            "default_base": None,
            "default_model": "hy4",
        },
        {
            "name": "deepseek",
            "provider": "openai",
            "keys": ("DEEPSEEK_API_KEY",),
            "bases": ("DEEPSEEK_BASE_URL",),
            "models": ("DEEPSEEK_MODEL",),
            "default_base": DEEPSEEK_DEFAULT_BASE,
            "default_model": "deepseek-chat",
        },
        {
            "name": "gpt",
            "provider": "openai",
            "keys": ("OPENAI_API_KEY", "GPT_API_KEY", "CODEX_API_KEY"),
            "bases": ("OPENAI_BASE_URL", "GPT_BASE_URL", "CODEX_BASE_URL"),
            "models": ("OPENAI_MODEL", "GPT_MODEL", "CODEX_MODEL"),
            "default_base": OPENAI_DEFAULT_BASE,
            "default_model": None,
        },
        {
            "name": "gemini",
            "provider": "gemini",
            "keys": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            "bases": ("GEMINI_BASE_URL",),
            "models": ("GEMINI_MODEL",),
            "default_base": GEMINI_DEFAULT_BASE,
            "default_model": GEMINI_DEFAULT_MODEL,
        },
    ]

    profiles: dict[str, dict] = {}
    alternates = load_model_alternates()
    for spec in specs:
        api_key = _first(env, *spec["keys"])
        base_url = _first(env, *spec["bases"]) or spec["default_base"]
        model_key, model = _first_key(env, *spec["models"])
        model = _normalize_model(model or spec["default_model"])
        model_alternates = [m for m in alternates.get(model_key or "", []) if m != model]
        if spec["provider"] == "openai" and base_url:
            base_url = _normalize_openai_url(base_url)
        elif spec["provider"] == "gemini" and base_url:
            base_url = _normalize_gemini_base(base_url)
        available = bool(api_key and base_url and model)
        profiles[spec["name"]] = {
            "name": spec["name"],
            "provider": spec["provider"],
            "api_key": api_key,
            "base_url": base_url,
            "model": model,
            "model_alternates": model_alternates,
            "available": available,
        }
    return profiles


def mask(secret: str | None) -> str:
    """掩码显示密钥：仅保留前 4 位与后 2 位。"""
    if not secret:
        return "<未配置>"
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-2:]}（长度 {len(secret)}）"


# --------------------------------------------------------------------------- 调用


def _post_json(url: str, payload: dict, api_key: str | None, timeout: int) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        body = exc.read()[:400].decode("utf-8", errors="replace")
        raise LLMError(f"HTTP {exc.code} @ {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"网络错误 @ {url}: {exc}") from exc
    except Exception as exc:  # 读超时、连接中断、非 JSON 响应等
        raise LLMError(f"请求失败 @ {url}: {type(exc).__name__}: {exc}") from exc


def _call_openai(cfg: dict, model: str, system: str | None, prompt: str, max_tokens: int,
                 temperature: float | None, json_mode: bool, timeout: int) -> dict:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload: dict = {"model": model, "messages": messages, "stream": False}
    token_field = "max_completion_tokens" if "api.openai.com" in (cfg["base_url"] or "") else "max_tokens"
    payload[token_field] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = _post_json(cfg["base_url"], payload, cfg["api_key"], timeout)
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message", {}) or {}
    return {
        "content": message.get("content") or "",
        "reasoning": message.get("reasoning_content") or "",
        "model": data.get("model") or model,
        "response_id": data.get("id"),
        "usage": data.get("usage") or {},
        "finish_reason": choice.get("finish_reason"),
    }


def _call_gemini(cfg: dict, model: str, system: str | None, prompt: str, max_tokens: int,
                 temperature: float | None, json_mode: bool, timeout: int) -> dict:
    base = _normalize_gemini_base(cfg["base_url"] or GEMINI_DEFAULT_BASE)
    model = _normalize_model(model) or model
    url = f"{base}/models/{model}:generateContent?key={cfg['api_key']}"
    gen: dict = {"maxOutputTokens": max_tokens}
    if temperature is not None:
        gen["temperature"] = temperature
    if json_mode:
        gen["responseMimeType"] = "application/json"
    payload: dict = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    data = _post_json(url, payload, None, timeout)
    candidates = data.get("candidates") or [{}]
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    return {
        "content": text,
        "reasoning": "",
        "model": data.get("modelVersion") or model,
        "response_id": data.get("responseId"),
        "usage": data.get("usageMetadata") or {},
        "finish_reason": candidates[0].get("finishReason"),
    }


_FAILED_MODELS: set[tuple[str, str]] = set()


def _model_candidates(profile: str, cfg: dict) -> list[str]:
    """主模型在前、备用模型在后；本进程内已失败的模型排到最后。"""
    cands = [cfg["model"], *cfg.get("model_alternates", [])]
    fresh = [m for m in cands if (profile, m) not in _FAILED_MODELS]
    stale = [m for m in cands if (profile, m) in _FAILED_MODELS]
    return fresh + stale


def _is_model_level_error(message: str) -> bool:
    """模型级失败（未授权/不存在/超时）不值得在同一模型上重试，直接换备用模型。"""
    m = message.lower()
    return ("model_not_allowed" in m or "not authorized for this api key" in m
            or "model not found" in m or "http 404" in m
            or "timeout" in m or "timed out" in m)


def chat(profile: str, prompt: str, system: str | None = None, *, max_tokens: int = 4000,
         temperature: float | None = None, json_mode: bool = False, retries: int = 2,
         timeout: int = 180) -> dict:
    """调用指定 profile，返回统一结构。

    返回字段：``ok`` / ``profile`` / ``provider`` / ``model``（服务端实际返回的模型名）/
    ``response_id`` / ``content`` / ``reasoning`` / ``usage`` / ``latency_s`` / ``attempts``。

    推理型模型（如 hy4）若把预算全部花在 ``reasoning_content`` 上导致 ``content`` 为空，
    会自动加倍 ``max_tokens`` 重试（上限 16000）。主模型不可用（未授权/不存在/超时）时
    自动换 ``*_MODEL`` 行内注释里的备用模型，并把失败模型记入本进程缓存。
    """
    profiles = resolve_profiles()
    if profile not in profiles:
        raise LLMError(f"未知 profile: {profile}（可选：{', '.join(sorted(profiles))}）")
    cfg = profiles[profile]
    if not cfg["available"]:
        raise LLMError(f"profile `{profile}` 未配置完整（缺密钥、端点或模型名）")

    caller = _call_openai if cfg["provider"] == "openai" else _call_gemini
    problems: list[str] = []
    for model in _model_candidates(profile, cfg):
        budget = max_tokens
        last_error: Exception | None = None
        for attempt in range(1, retries + 2):
            started = time.time()
            try:
                result = caller(cfg, model, system, prompt, budget, temperature, json_mode, timeout)
            except LLMError as exc:
                last_error = exc
                if _is_model_level_error(str(exc)) or attempt > retries:
                    break
                time.sleep(min(2 * attempt, 6))
                continue
            latency = round(time.time() - started, 2)
            if not result["content"].strip() and result["reasoning"].strip() and budget < 16000:
                budget = min(budget * 2, 16000)
                continue
            result.update({
                "ok": True,
                "profile": profile,
                "provider": cfg["provider"],
                "requested_model": model,
                "latency_s": latency,
                "attempts": attempt,
                "max_tokens_used": budget,
            })
            return result
        _FAILED_MODELS.add((profile, model))
        problems.append(f"{model}: {last_error or '推理预算耗尽且内容为空'}")
    raise LLMError(f"profile `{profile}` 调用失败：" + "；".join(problems))


# --------------------------------------------------------------------------- CLI


def _cmd_config() -> int:
    paths = config_search_paths()
    print("配置文件搜索顺序（实际存在）：")
    for p in paths or []:
        print(f"  - {p}")
    if not paths:
        print("  （未找到任何 .env，仅使用进程环境变量）")
    print("\nprofile 解析结果：")
    for name, cfg in resolve_profiles().items():
        status = "可用" if cfg["available"] else "不可用"
        alts = "、".join(cfg.get("model_alternates") or []) or "无"
        print(f"  [{status}] {name:9s} provider={cfg['provider']:7s} model={cfg['model'] or '<未配置>'}")
        print(f"           base_url={cfg['base_url'] or '<未配置>'}")
        print(f"           备用模型={alts}")
        print(f"           api_key={mask(cfg['api_key'])}")
    return 0


def _cmd_ping() -> int:
    profiles = resolve_profiles()
    ok_any = False
    for name, cfg in profiles.items():
        if not cfg["available"]:
            print(f"[跳过] {name}: 未配置")
            continue
        try:
            res = chat(name, "只输出 JSON：{\"ok\":true}", max_tokens=2000, json_mode=True, retries=0)
            print(f"[成功] {name}: model={res['model']} id={res['response_id']} "
                  f"延迟={res['latency_s']}s 内容={res['content'][:60]!r}")
            ok_any = True
        except LLMError as exc:
            print(f"[失败] {name}: {str(exc)[:200]}")
    return 0 if ok_any else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="根目录 API 配置读取与统一 LLM 调用")
    parser.add_argument("command", choices=["config", "ping"])
    args = parser.parse_args()
    raise SystemExit(_cmd_config() if args.command == "config" else _cmd_ping())
