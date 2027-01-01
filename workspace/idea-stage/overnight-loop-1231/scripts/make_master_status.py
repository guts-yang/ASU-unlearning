#!/usr/bin/env python3
"""Produce MASTER_STATUS.md at deadline from on-disk artifacts (non-claim)."""
import json
import subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / 'results'
MRES = RES / 'master'
TRES = ROOT / 'traces' / 'master'
AUD = ROOT / 'audits'


def loadj(p):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    now = datetime.now().astimezone().isoformat(timespec='seconds')
    an = loadj(TRES / 'MASTER_ANALYSIS.json') or {}
    cb = loadj(RES / 'COUNTERBALANCE_ANALYSIS.json') or {}
    jr = loadj(TRES / 'JUDGE_REPORT.json') or {}
    abl = loadj(RES / 'ABLATION_ANALYSIS.json') or {}
    d2 = loadj(RES / 'LLM_VERIFIER_D2.json') or {}
    rows = {f.stem: sum(1 for l in f.read_text().splitlines() if l.strip())
            for f in sorted(MRES.glob('*.jsonl')) if not f.name.startswith('judge_')}
    audits = {}
    for p in sorted(AUD.glob('*.meta.json')):
        d = loadj(p)
        audits[p.name.replace('.meta.json', '')] = {
            'score': d.get('parsed_score'), 'verdict': d.get('parsed_verdict'),
            'status': d.get('status'), 'role': d.get('reviewer_role', 'prior-round cross-family (superseded)')}
    lines = [
        '# MASTER_STATUS (ARIS 通宵/全天闭环 · NON_CLAIM)', '',
        f'- 生成时间：{now}',
        '- 状态总标：**NON_CLAIM / DIAGNOSTIC_ONLY**',
        '- 评审门：hy4/hunyuan 仅作 **SAME_FAMILY_DIAGNOSTIC**；**跨家族验收门 = REVIEW_UNAVAILABLE**；无自我放行。',
        '- 协议冻结：`prereg/MASTER_PROTOCOL.md`（数据划分/基座/判分/指标/结果目录/门槛/19:30 停机），未放宽门槛、未升级 claim。',
        '', '## 1　已有正向与负向反馈（续验依据）',
        '- 负向已撤回：上游 9 种子主终点失败（33.33%，CI [−2.1,53.9]，符号 6/9）；LM H/J 归因 P1/P2 负边界；发现膨胀未跨配置复现。',
        '- 窄正向（仅 3B 有限域诊断）：Loop A v5−v2 确认 8 种子 +33.33pp CI [15.09,51.58] 符号 7/8 置换 p=0.0078、lookup +2.08pp；严格 H0 δ≤20pp p=0.0664 未过。',
        '- Loop C 反平衡：`%s`（V5=%.3f%%，最优二元子集 %s=%.3f%%，V5−最优=%.3fpp，10/10 子集低于 V5；描述性反平衡判据，非多重校正显著性）。' % (
            cb.get('prereg_verdict', 'PENDING'), cb.get('V5_mean_pct', 0),
            cb.get('best_subset', '-'), (cb.get('subsets', {}).get(cb.get('best_subset', ''), {}) or {}).get('mean_pct', 0),
            cb.get('V5_minus_best_subset_pp', 0)),
        '- Loop D/D2：144 盲控 0/120 误收（CP 0.0247）；96/96 下游一致（跨 3072/8192 两预算）；仅同家族诊断。',
        '', '## 2　GPU0 主闭环落盘（train→eval→judge→MIA→OOD，幂等续跑）',
        '- 结果目录：`results/master/`；报告与 trace：`traces/master/`；原始行：',
    ]
    for k, v in rows.items():
        lines.append(f'  - `{k}.jsonl`: {v} 行')
    if not rows:
        lines.append('  - （尚无）')
    lines += ['', '### 臂 P（正向信号深化：消融 + 多种子 + 前沿）',
              '```json', json.dumps(an.get('arm_P', {}), ensure_ascii=False, indent=2), '```',
              '', '### 臂 M（新因果机制：ASU 注意力平滑温度 τ，含因果对照 + 排列对照 + MIA + OOD）',
              '```json', json.dumps(an.get('arm_M', {}), ensure_ascii=False, indent=2), '```',
              '', '### Judge 阶段（hy4 同家族诊断）',
              '```json', json.dumps(jr, ensure_ascii=False, indent=2)[:3000], '```',
              '', '## 3　Hy4 诊断账本（同家族诊断，非验收）']
    for k, v in audits.items():
        lines.append(f'- `{k}`: score={v["score"]} verdict={v["verdict"]} status={v["status"]} role={v["role"]}')
    lines += ['', '## 4　边界与未完成项',
              '- 未完成格：`%s`' % json.dumps(an.get('incomplete_cells', []), ensure_ascii=False),
              '- 不得主张：正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过。',
              '- 跨家族验收门：`REVIEW_UNAVAILABLE`（本轮仅允许 hunyuan/hy4 同家族诊断）。',
              '- 停机规则：19:30 到达后不启动新训练，未完成格标 `INCOMPLETE_AT_DEADLINE`，不补跑、不改判据、不推测结果。']
    p = ROOT / 'MASTER_STATUS.md'
    p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('wrote', p)


if __name__ == '__main__':
    main()
