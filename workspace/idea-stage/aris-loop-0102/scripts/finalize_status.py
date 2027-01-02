#!/usr/bin/env python3
"""Write consolidated MASTER_STATUS.md (NON_CLAIM) from on-disk artifacts only."""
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
    f = a.get('arm_F', {})
    g = a.get('frontier3_generalization', {})
    ts = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    u5 = f.get('lamF0.5_vs_0.0_real', {})
    hd = u5.get('hidden_S_delta') or {}
    lines = [
        '# MASTER_STATUS (ARIS Phase-3 闭环 · NON_CLAIM / DIAGNOSTIC_ONLY)', '',
        f'- 生成时间：{ts}',
        '- 状态总标：**NON_CLAIM / DIAGNOSTIC_ONLY**',
        '- 协议冻结：`prereg/LOOP_PROTOCOL.md` + `prereg/PREREG.md` + `prereg/CLOSURE_N1.md` + `prereg/IMPLEMENTATION_NOTE.md`（`prereg/FREEZE_MANIFEST.txt`），门槛未放宽、claim 未升级',
        '- 评审门：hy4/hunyuan 仅作 **SAME_FAMILY_DIAGNOSTIC**；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行',
        '- 硬件：GPU0 独占（`CUDA_VISIBLE_DEVICES=0`，H20），GPU1 不触碰；停机 2027-01-02 17:30 (+0800)', '',
        '## 1　原 idea 收口',
        '- 「训练视图多样性 → held-out 正向收益」正式收口（`prereg/CLOSURE_N1.md`）：两轮全新种子复验未过冻结门槛，本轮不追加种子；维持 N1 撤回。', '',
        '## 2　Arm F：新因果机制（init 阶段等频配对旧史 FOIL 非似然抑制）',
        f'- 结果：`{f.get("outcome", "PENDING")}`；prereg_diagnostic_pass={f.get("prereg_diagnostic_pass")}',
        f'- λ_F=0.5 vs 0（确认 8 种子）：Δhidden_S={hd.get("mean_pp")}pp，CI={hd.get("ci95_pp")}，'
        f'符号={hd.get("sign_positive")}，置换 p={hd.get("permutation_one_sided_p")}（Bonferroni 0.0125）',
        f'- MIA AUROC 下降={u5.get("mia_auroc_reduction", {}).get("mean_pp")}（基线 {u5.get("mia_auroc_base")} → 处理 {u5.get("mia_auroc_treat")}）；'
        f'OOD Δ={u5.get("ood_S_delta", {}).get("mean_pp")}pp',
        f'- shuffled_foil 负控 Δ={f.get("shuffled_foil_control", {}).get("hidden_S_delta", {}).get("mean_pp")}pp；'
        f'sham 负控 Δ={f.get("sham_control", {}).get("hidden_S_delta", {}).get("mean_pp")}pp',
        f'- 分项判据：`{f.get("criteria")}`',
        f'- λ_F=0.25 描述性 Δhidden_S={f.get("lamF0.25_vs_0.0_real_descriptive", {}).get("hidden_S_delta", {}).get("mean_pp")}pp'
        f'（OOD Δ={f.get("lamF0.25_vs_0.0_real_descriptive", {}).get("ood_S_delta", {}).get("mean_pp")}pp）',
        '- 描述性事后观察（非预注册判据、无多重校正）：真实臂 OOD_S 在 λ_F=0.5 与 0.25 下分别 +'
        f'{u5.get("ood_S_delta", {}).get("mean_pp")}pp 与 '
        f'{f.get("lamF0.25_vs_0.0_real_descriptive", {}).get("ood_S_delta", {}).get("mean_pp")}pp，'
        f'而 shuffled/sham 负控 OOD Δ 为 {f.get("shuffled_foil_control", {}).get("ood_S_delta", {}).get("mean_pp")}pp / '
        f'{f.get("sham_control", {}).get("ood_S_delta", {}).get("mean_pp")}pp；'
        '但主终点 hidden_S 未过门槛，且 OOD 在预注册中仅为「不退化守卫」而非确认终点，'
        '因此**不得**据此主张泛化收益，仅作为下一轮预注册候选假设。',
        '- 与 Phase-2（N6）对照：edit 阶段压制同一旧核使 MIA AUROC 降至 0.024；本轮 init 阶段压制配对 FOIL 后 MIA 恒 1.0，'
        '即旧核成员痕迹未被削弱。', '',
        '## 3　前沿-3 泛化集（预先声明，仅描述性，不得救援主检验）',
        (f'- n={g.get("n_seeds")}；Δhidden_S={g.get("hidden_S_delta", {}).get("mean_pp")}pp，'
         f'CI={g.get("hidden_S_delta", {}).get("ci95_pp")}，符号={g.get("hidden_S_delta", {}).get("sign_positive")}；'
         f'MIA 下降={g.get("mia_auroc_reduction", {}).get("mean_pp")}' if g else '- PENDING'), '',
        '## 4　评委、审计与完整性',
        (f'- hy4 同家族盲评：{judge["n_judged"]}/{judge["n_items_total"]}，parse_ok={judge["parse_ok_rate"]}' if judge
         else '- hy4 同家族盲评：PENDING'),
        '- 审计账本：' + ('；'.join(f'{n}: {s}/10 {v} ({st})' for n, s, v, st, _ in audits) if audits else 'PENDING'),
        '- 完整性：' + json.dumps(a.get('integrity', {}), ensure_ascii=False),
        f'- 未完成格：`{a.get("incomplete_cells", [])}`', '',
        '## 5　边界（不得主张）',
        '正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过；'
        '不得把同家族 `ready` 当作验收放行；不得把描述性剂量点、前沿泛化集或反平衡判据当作预注册确认。',
    ]
    (OUT / 'MASTER_STATUS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(OUT / 'MASTER_STATUS.md')


if __name__ == '__main__':
    main()
