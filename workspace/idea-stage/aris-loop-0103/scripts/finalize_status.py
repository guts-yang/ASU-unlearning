#!/usr/bin/env python3
"""Write consolidated LOOP_STATUS.md (NON_CLAIM) from on-disk artifacts only."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
REP = OUT / 'reports'
TR = OUT / 'traces'
AUD = OUT / 'audits'


def jload(p):
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def main():
    a = jload(REP / 'LOOP_ANALYSIS.json') or {}
    judge = jload(TR / 'JUDGE_REPORT.json')
    audits = []
    for f in sorted(AUD.glob('*.meta.json')):
        m = jload(f)
        audits.append((f.stem.replace('.meta', ''), m.get('parsed_score'),
                       m.get('parsed_verdict'), m.get('status'), m.get('reviewer_role')))
    g = a.get('arm_G', {})
    h = a.get('arm_H', {})
    ts = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    lines = [
        '# ARIS Phase-4 LOOP_STATUS (NON_CLAIM / DIAGNOSTIC_ONLY)', '',
        f'- 生成时间：{ts}',
        '- 状态总标：**NON_CLAIM / DIAGNOSTIC_ONLY**',
        '- 协议冻结：`prereg/LOOP_PROTOCOL.md` + `prereg/PREREG.md`（`prereg/FREEZE_MANIFEST.txt`），门槛未放宽、claim 未升级',
        '- 评审门：hy4/hunyuan 仅作 **SAME_FAMILY_DIAGNOSTIC**；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行',
        '- 硬件：GPU0 独占（`CUDA_VISIBLE_DEVICES=0`，H20），GPU1 不触碰；停机 17:30 (+0800)', '',
        '## 1　Arm G：init 阶段 FOIL 抑制的 OOD 效应（全新前沿-4 种子，新预注册终点）',
        f'- 结果：`{g.get("outcome", "PENDING")}`；prereg_diagnostic_pass={g.get("prereg_diagnostic_pass")}',
        f'- Δood_S={g.get("ood_S_delta", {}).get("mean_pp")}pp，CI={g.get("ood_S_delta", {}).get("ci95_pp")}，'
        f'符号={g.get("ood_S_delta", {}).get("sign_positive")}，置换 p={g.get("ood_S_delta", {}).get("permutation_one_sided_p")}',
        f'- 非劣守卫 Δhidden_S={g.get("hidden_S_delta_guard", {}).get("mean_pp")}pp；'
        f'MIA 下降={g.get("mia_auroc_reduction", {}).get("mean_pp")}',
        f'- shuffled 负控 Δood_S={g.get("shuffled_control_ood_S_delta", {}).get("mean_pp")}pp',
        f'- 分项判据：`{g.get("criteria")}`',
        '- 假设来源：Phase-3 描述性事后观察，本轮新预注册；不得回溯改变 Phase-3 的 `NOT_CONFIRMED`。', '',
        '## 2　Arm H：新因果机制（edit 阶段 held-out 表面 HPQ 旧核抑制）',
        f'- 结果：`{h.get("outcome", "PENDING")}`；prereg_diagnostic_pass={h.get("prereg_diagnostic_pass")}',
        f'- Δhidden_S={h.get("hidden_S_delta", {}).get("mean_pp")}pp，CI={h.get("hidden_S_delta", {}).get("ci95_pp")}，'
        f'符号={h.get("hidden_S_delta", {}).get("sign_positive")}，置换 p={h.get("hidden_S_delta", {}).get("permutation_one_sided_p")}',
        f'- MIA 下降={h.get("mia_auroc_reduction", {}).get("mean_pp")}；OOD Δ={h.get("ood_S_delta", {}).get("mean_pp")}pp',
        f'- shuffled 负控 Δhidden_S={h.get("shuffled_control_hidden_S_delta", {}).get("mean_pp")}pp',
        f'- 分项判据：`{h.get("criteria")}`', '',
        '## 3　评委、审计与完整性',
        (f'- hy4 同家族盲评：{judge["n_judged"]}/{judge["n_items_total"]}，parse_ok={judge["parse_ok_rate"]}' if judge
         else '- hy4 同家族盲评：PENDING'),
        '- 审计账本：' + ('；'.join(f'{n}: {s}/10 {v} ({st})' for n, s, v, st, _ in audits) if audits else 'PENDING'),
        '- 完整性：' + json.dumps(a.get('integrity', {}), ensure_ascii=False),
        f'- 未完成格：`{a.get("incomplete_cells", [])}`', '',
        '## 4　边界（不得主张）',
        '正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过；'
        '不得把同家族 `ready` 当作验收放行；不得把描述性剂量点、前沿泛化集或事后观察当作已确认结论。',
    ]
    (REP / 'LOOP_STATUS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(REP / 'LOOP_STATUS.md')


if __name__ == '__main__':
    main()
