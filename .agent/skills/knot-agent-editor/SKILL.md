---
name: knot-agent-editor
description: 用于在 Knot 平台上创建和修改智能体（Agent）。当用户需要新建智能体、修改智能体配置（名称、描述、系统提示词、欢迎语、模型等），或发布智能体新版本时使用。触发关键词：创建智能体、新建 Agent、修改智能体、编辑 Agent、更新 system prompt、修改提示词、发布 Agent 等。
---

# Knot Agent 创建与修改

## 基本原则

### 确认目标 Agent

用户未明确目标 Agent 时，必须先询问，不得默认操作当前对话的 Agent。

只有用户明确表示“修改当前智能体”“改这个 Agent”，或上下文已无歧义地确认目标时，才可使用当前对话的 `agent_id`。

### 认证场景选择

按以下顺序选择认证场景：

1. **用户未提及认证场景**：直接调用封装脚本，不传 `--scene`，使用脚本默认认证。不得预先检查太湖 OAuth 登录状态或主动切换场景。
2. **用户主动指定太湖 OAuth**：先完整阅读并遵循 [references/taihu-oauth-guide.md](references/taihu-oauth-guide.md)，再为所有相关脚本显式传入 `--scene taihu-oauth`。
3. **默认认证执行失败**：仅当脚本明确报告 `KNOT_JWT_TOKEN` 或 `KNOT_USERNAME` 缺失、Knot API Token 获取失败，或其他明确的默认认证不可用错误时，才退化到太湖 OAuth。保留原始错误，先完整阅读并遵循 [references/taihu-oauth-guide.md](references/taihu-oauth-guide.md)，再使用 `--scene taihu-oauth` 重试相关封装脚本。

普通业务错误、参数错误、网络错误和版本冲突均不得触发认证场景退化。太湖 OAuth 场景必须明确提供 `agent_id`。切换认证场景不改变草稿校验、版本冲突处理、发布确认及临时文件清理规则。

### 明确关键参数

不得省略或猜测以下参数：

- 导出：必须明确 `--content LATEST|DRAFT|SPECIFIED`。
- 导入：必须明确 `--target NEW_AGENT|NEW_DRAFT|NEW_VERSION`。
- `NEW_DRAFT` 和 `NEW_VERSION`：必须传入导出时获得的 `agent_latest_revision`。

### 每次重新导出

不得复用工作区中的历史定义文件。每次修改都必须重新导出最新内容，即使已有同名文件。

流程结束后，无论成功、失败或中途终止，都必须删除本次产生的临时定义文件。

### 不猜测配置

编辑前，必须通过 [references/agent-definition.md](references/agent-definition.md) 确认字段名称、层级和格式。

若配置含义或合法取值不明确：

1. 先查阅 [references/agent-definition.md](references/agent-definition.md)。
2. 再查阅 [references/query-helpers.md](references/query-helpers.md) 并运行对应查询脚本。
3. 仍无法确认时，使用产品语言向用户澄清，不得编造字段或取值。

优先展示可选项让用户选择，不要直接要求用户提供 ID：

| 用户需求 | 查询脚本 |
|----------|----------|
| 选择智能体或子智能体 | `list_agents.py` |
| 选择模型 | `list_models.py` |
| 选择标签 | `list_tags.py` |
| 选择知识库 | `list_knowledge_bases.py` |
| 选择规则 | `list_rules.py` |
| 选择 Skill | `list_skills.py` |
| 选择 MCP 服务 | `list_mcps.py` |
| 选择插件 | `list_plugins.py` |
| 选择工作区 | `list_workspaces.py` |

用户提供名称关键字时，使用 `--keyword <关键字>` 缩小范围；用户选定具体项目后，使用 `--ids <id>` 精确确认。详细参数见 [references/query-helpers.md](references/query-helpers.md)。

最大工具调用次数应询问：

> 请问您希望智能体每轮最多调用几次工具？可选：0（使用系统默认）、50、200、500、1000 次。

### 使用产品语言沟通

向用户展示方案时，优先描述实际效果，不直接展示字段名、ID 或枚举值。

| 配置 | 用户语言表达 |
|------|--------------|
| `workspace.policy: SPECIFIED` | 将工作区固定为「{工作区名称}」 |
| `workspace.policy: AUTO_ASSIGN_FOR_USER` | 为每个用户自动分配独立工作区 |
| `workspace.policy: UNSET` | 不指定工作区，使用平台默认配置 |
| `workspace.hide_selector: true` | 隐藏工作区切换入口 |
| `workspace.hide_selector: false` | 显示工作区切换入口 |
| `model.policy: SPECIFIED` | 将模型固定为「{模型名称}」，用户不可切换 |
| `model.policy: UNSET` / `DEFAULT` | 使用默认模型，允许用户切换 |
| `model.hide_selector: true` | 隐藏模型切换入口 |
| `conversation.welcome_message` | 欢迎语 |
| `conversation.suggested_questions` | 推荐问题 |
| `conversation.enable_guess_question: true` | 开启“猜你想问” |
| `conversation.max_model_calls` | 每轮对话最多调用工具的次数 |
| `memory.disable: true` | 关闭记忆功能 |
| `skills.config.forbid_local_skills: true` | 禁止加载本地 Skill，仅使用平台配置的技能 |

未列出的字段也应优先描述实际效果；必要时可在括号中补充技术字段。

## 核心工作流

新建或修改 Agent 时，按以下顺序执行：

1. **确认目标**：明确要操作的 Agent。
2. **获取定义**：修改 Agent 时重新导出 `DRAFT`；新建 Agent 时导出现有 Agent 作为模板，或创建符合定义格式的新文件。
3. **编辑定义**：确认字段名称和层级后再修改 Markdown。
4. **导入草稿**：修改 Agent 使用 `NEW_DRAFT`；新建 Agent 使用 `NEW_AGENT`。
5. **校验草稿**：修改 Agent 后再次导出 `DRAFT` 并回读，确认字段和值已正确写入。
6. **发布新版本（可选）**：草稿校验通过并获得用户明确确认后，使用 `NEW_VERSION`。
7. **校验正式版**：发布后导出 `LATEST` 并回读，确认修改已生效。
8. **清理文件**：删除本次操作产生的全部临时定义文件。

`NEW_AGENT` 会自动创建首个草稿并发布首个正式版本，成功后无需重复发布，可直接清理临时文件。

> 导入接口可能静默忽略无法识别的字段。因此，“导入成功”不代表修改已经生效，必须执行导出回读校验，尤其是在发布之前。

## 脚本

脚本位于本 Skill 的 `scripts/` 目录，调用时使用绝对路径。`--scene` 的传递方式必须遵循“认证场景选择”：用户未指定时不传；进入太湖 OAuth 场景后显式传入 `--scene taihu-oauth`。

### 核心脚本

| 脚本 | 功能 |
|------|------|
| `prepare_taihu_oauth_cli.py` | 太湖 OAuth 场景下准备认证 CLI；仅在指南要求且 CLI 缺失或不可执行时使用 |
| `export_agent.py` | 导出 Agent 定义文件 |
| `import_agent.py` | 新建 Agent、覆盖草稿或发布新版本 |

### 查询脚本

| 脚本 | 对应配置 |
|------|----------|
| `list_agents.py` | Agent、子智能体 |
| `list_models.py` | 模型 |
| `list_tags.py` | 标签 |
| `list_knowledge_bases.py` | 知识库 |
| `list_rules.py` | 规则 |
| `list_skills.py` | Skill |
| `list_mcps.py` | MCP Server |
| `list_plugins.py` | 插件 |
| `list_workspaces.py` | 工作区 |

查询脚本参数见 [references/query-helpers.md](references/query-helpers.md)。`common.py` 是公共模块，不直接调用。

## 导出定义

```bash
# 导出草稿
python <skill_path>/scripts/export_agent.py \
  --agent_id <agent_id> \
  --content DRAFT \
  --output <workspace>/<agent_id>_draft.md

# 导出最新正式版本
python <skill_path>/scripts/export_agent.py \
  --agent_id <agent_id> \
  --content LATEST \
  --output <workspace>/<agent_id>_latest.md

# 导出指定历史版本
python <skill_path>/scripts/export_agent.py \
  --agent_id <agent_id> \
  --content SPECIFIED \
  --revision <revision> \
  --output <workspace>/<agent_id>_revision.md
```

参数规则：

- `--agent_id`：目标 Agent ID。操作其他 Agent 时必填；只有明确操作当前对话 Agent 时才可省略。太湖 OAuth 场景始终必填。
- `--content`：必填，可选 `DRAFT`、`LATEST`、`SPECIFIED`。
- `--revision`：仅 `SPECIFIED` 时必填。
- `--output`：可选；省略时输出到标准输出。
- `--scene`：按“认证场景选择”传递。

导出时记录脚本输出的版本信息：

- `agent_latest_revision`：当前最新正式版本号。
- `agent_draft_revision`：草稿基于的正式版本号；太湖 OAuth 场景可能无法提供，此时不得伪造。

### 处理过期草稿

导出草稿时，如果脚本以退出码 `2` 退出，说明草稿基于旧版本，且文件没有写入。不得继续编辑，必须向用户说明：

> 这个智能体有一份基于旧版本的未完成编辑记录，而当前正式版本已经更新。请选择：
>
> - 从最新版本重新开始编辑：保留当前正式版本，放弃旧草稿中的未完成修改。
> - 继续使用之前的编辑记录：保留旧草稿，但可能缺少新版本中的部分配置。

根据用户选择执行：

- **重新开始**：改用 `--content LATEST` 导出。
- **继续旧草稿**：使用 `--content DRAFT --force` 重新导出。

## 导入定义

```bash
# 创建 Agent
python <skill_path>/scripts/import_agent.py \
  --target NEW_AGENT \
  --file <workspace>/<definition_file>.md

# 覆盖草稿
python <skill_path>/scripts/import_agent.py \
  --target NEW_DRAFT \
  --file <workspace>/<agent_id>_draft.md \
  --agent_id <agent_id> \
  --agent_latest_revision <latest_revision>

# 发布新版本
python <skill_path>/scripts/import_agent.py \
  --target NEW_VERSION \
  --file <workspace>/<agent_id>_draft.md \
  --agent_id <agent_id> \
  --agent_latest_revision <latest_revision>
```

| target | 说明 | Agent ID |
|--------|------|----------|
| `NEW_AGENT` | 创建 Agent，并自动生成和发布首个版本 | 不需要 |
| `NEW_DRAFT` | 覆盖已有草稿 | 操作其他 Agent 或使用太湖 OAuth 时必填 |
| `NEW_VERSION` | 发布新的正式版本 | 操作其他 Agent 或使用太湖 OAuth 时必填 |

`NEW_DRAFT` 和 `NEW_VERSION` 必须使用导出步骤得到的 `agent_latest_revision`，防止覆盖编辑期间他人发布的新版本。

### 处理版本冲突

如果导入脚本以退出码 `3` 退出，说明导入未执行，不得继续校验。向用户说明：

> 保存失败：在编辑期间，有人发布了这个智能体的新版本。请选择：
>
> - 基于最新版本重新修改：重新获取最新版本后再修改，本次尚未保存的修改将丢失。
> - 强行覆盖：使用当前修改覆盖，可能丢失他人刚发布的变更。

根据用户选择执行：

- **重新修改**：重新导出 `LATEST`，获取新的版本号后重新编辑和导入。
- **强行覆盖**：从原始错误信息中取得当前最新版本号，并使用该版本号重试导入。

必须保留并反馈原始错误信息，不得猜测版本号。

## 发布约束

`NEW_VERSION` 属于高风险操作，必须同时满足：

1. 已导入并回读校验草稿。
2. 已确认目标字段和值正确。
3. 已向用户说明：“发布后，所有用户将立即使用新版本，且无法回退。请确认是否继续？”
4. 已获得用户明确确认。

用户仅要求“修改”“调整”“优化”或“测试”时，不得自动发布。

发布成功后，必须重新导出 `LATEST` 回读确认，再向用户反馈结果。

## 参考资料

- Agent 字段、层级及易错字段：[references/agent-definition.md](references/agent-definition.md)
- 查询脚本参数与交互流程：[references/query-helpers.md](references/query-helpers.md)
- API 说明：[references/api.md](references/api.md)
- 太湖 OAuth 场景操作指南（明确指定或退化到该场景时先读）：[references/taihu-oauth-guide.md](references/taihu-oauth-guide.md)
