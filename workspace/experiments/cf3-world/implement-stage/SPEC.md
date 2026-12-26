# 严格事实池扩展

Target: 修改现有cf3-world构造器，扩展明确事实字段、修复实体和问题依赖识别、将叙述留作迁移候选，然后重新生成全部文本工件并报告新旧差异。

Inputs: 原始forget10/retain90、reviewed.json、现有构造与来源质检规则。

Outputs: outputs/k3下全量ledger、严格pairs、profiles、bindings、isolation、stats、REPORT.md；新增COMPARISON.md、EXAMPLES.md和具体拒收记录。修改前文件保存在implement-stage/baseline。

Success command: python3 -B build.py && python3 -B audit.py && python3 -B -m unittest -v

Base commit: 90f4aeecb09395333bf1f512f6b8f5401c0d36e1

Scope cuts: 不做判断/否定、性别目标、强制姓名替换、不生成叙述、不改原问题、不引入模型或外部数据、不提交用户工作区改动。来源可定位不等于语义审计通过。
