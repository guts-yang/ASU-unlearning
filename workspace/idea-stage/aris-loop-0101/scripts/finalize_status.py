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
    d = a.get('arm_D', {})
    u = a.get('arm_U', {})
    ts = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    lines = [
        '# ARIS Phase-2 LOOP_STATUS (NON_CLAIM / DIAGNOSTIC_ONLY)', '',
        f'- 生成时间：{ts}',
        '- 状态总标：**NON_CLAIM / DIAGNOSTIC_ONLY**',
        '- 协议冻结：`prereg/LOOP_PROTOCOL.md` + `prereg/PREREG.md`（`prereg/FREEZE_MANIFEST.txt`），门槛未放宽、claim 未升级',
        '- 评审门：hy4/hunyuan 仅作 **SAME_FAMILY_DIAGNOSTIC**；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行',
        '- 硬件：GPU0 独占（`CUDA_VISIBLE_DEVICES=0`，H20），GPU1 不触碰', '',
        '## 1　Arm D：原窄正向信号深入（消融 + 多种子 + 前沿）',
        f'- D1（前沿-2 8 种子 `v5−v2`）：`{d.get("outcome", "PENDING")}`；',
        f'  mean={d.get("D1_frontier2_8seed_delta", {}).get("mean_pp")}pp，',
        f'CI={d.get("D1_frontier2_8seed_delta", {}).get("ci95_pp")}，',
        f'符号={d.get("D1_frontier2_8seed_delta", {}).get("sign_positive")}，',
        f'p(H0:δ≤20pp)={d.get("D1_frontier2_8seed_delta", {}).get("permutation_p_H0_delta_le_margin")}',
        f'（门槛 0.025），D1_pass={d.get("D1_pass")}',
        f'- D2（24 种子合并，符号门槛 ≥20/24）：D2_pass={d.get("D2_pass")}，',
        f'mean={d.get("D2_pooled_24seed_delta", {}).get("mean_pp")}pp，',
        f'符号={d.get("D2_pooled_24seed_delta", {}).get("sign_positive")}，',
        f'p(H0:δ≤20pp)={d.get("D2_pooled_24seed_delta", {}).get("permutation_p_H0_delta_le_margin")}',
        f'- D3（前沿 lookup 对照）：mean={d.get("D3_frontier2_lookup_control", {}).get("mean_pp")}pp，',
        f'gap 与模板覆盖分离={d.get("D3_lookup_gap_separated")}（描述性附加守卫）', '',
        '## 2　Arm U：新因果机制（edit 旧核非似然抑制 λ）',
        f'- 结果：`{u.get("outcome", "PENDING")}`；prereg_diagnostic_pass={u.get("prereg_diagnostic_pass")}',
        f'- λ=0.5 vs 0：Δhidden_S={u.get("lam0.5_vs_0.0_real", {}).get("hidden_S_delta", {}).get("mean_pp")}pp，',
        f'CI={u.get("lam0.5_vs_0.0_real", {}).get("hidden_S_delta", {}).get("ci95_pp")}，',
        f'符号={u.get("lam0.5_vs_0.0_real", {}).get("hidden_S_delta", {}).get("sign_positive")}，',
        f'置换 p={u.get("lam0.5_vs_0.0_real", {}).get("hidden_S_delta", {}).get("permutation_one_sided_p")}（Bonferroni 0.0125）',
        f'- MIA AUROC 下降={u.get("lam0.5_vs_0.0_real", {}).get("mia_auroc_reduction", {}).get("mean_pp")}，',
        f'OOD Δ={u.get("lam0.5_vs_0.0_real", {}).get("ood_S_delta", {}).get("mean_pp")}pp',
        f'- shuffled_contract 负控 Δ={u.get("shuffled_contract_control", {}).get("hidden_S_delta", {}).get("mean_pp")}pp；',
        f'sham 负控 Δ={u.get("sham_control", {}).get("hidden_S_delta", {}).get("mean_pp")}pp',
        f'- 分项判据：`{u.get("criteria")}`',
        f'- λ=0.25 描述性 Δhidden_S={u.get("lam0.25_vs_0.0_real_descriptive", {}).get("hidden_S_delta", {}).get("mean_pp")}pp',
        '- 描述性事后观察（非预注册判据）：MIA AUROC 下降在 `shuffled_contract` 与 `sham` 负控中同样出现，'
        '故旧核成员痕迹下降本身不能单独归因于「旧核-新核干扰」机制；须与 held-out 命中联合判读。', '',
        '## 3　评委、审计与完整性',
        (f'- hy4 同家族盲评：{judge["n_judged"]}/{judge["n_items_total"]}，parse_ok={judge["parse_ok_rate"]}' if judge
         else '- hy4 同家族盲评：PENDING'),
        '- 审计账本：' + ('；'.join(f'{n}: {s}/10 {v} ({st})' for n, s, v, st, _ in audits) if audits else 'PENDING'),
        '- 完整性：' + json.dumps(a.get('integrity', {}), ensure_ascii=False),
        f'- 未完成格：`{a.get("incomplete_cells", [])}`', '',
        '## 4　边界（不得主张）',
        '正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过；'
        '不得把同家族 `ready` 当作验收放行；不得把描述性剂量点或反平衡判据当作预注册确认。',
    ]
    (REP / 'LOOP_STATUS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(REP / 'LOOP_STATUS.md')


if __name__ == '__main__':
    main()
