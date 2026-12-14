# 太湖 OAuth 场景操作指南

本文档仅适用于 `taihu-oauth` 场景。出现以下任一情况时，先阅读本文档，再执行相关操作：

1. 用户明确指定使用太湖 OAuth。
2. 默认认证因环境变量缺失、Knot API Token 获取失败或其他明确的认证错误而不可用，需要退化到太湖 OAuth。

从默认认证退化时，保留原始错误。进入本场景后，所有 Skill 接口脚本均须显式传入 `--scene taihu-oauth`。

## 1. 操作原则

- 智能体查询、创建、修改、导出、导入和发布均使用 `scripts/` 下的封装脚本。
- CLI 仅用于 `auth status`、`auth login` 和经用户确认后的 `auth logout`，不得直接调用 CLI 业务命令。
- 本次对话首次执行任意 Skill 接口脚本前，必须确认登录状态和当前账号；确认成功后，后续脚本复用该结果，不得逐个脚本重复检查。
- 仅当执行过 `auth login` / `auth logout`、切换账号、认证明确失效，或当前对话尚未完成过账号确认时，才重新运行 `auth status`。
- 太湖 OAuth 场景无法识别当前对话 Agent，涉及已有 Agent 时必须显式提供 `agent_id`。

## 2. 准备认证 CLI

认证 CLI 位于：

- Linux / macOS：`<skill_path>/cli/knot-agent-editor`
- Windows：`<skill_path>\cli\knot-agent-editor.exe`

若文件缺失或不可执行，先运行：

```bash
python <skill_path>/scripts/prepare_taihu_oauth_cli.py
```

仅当脚本明确提示准备成功后继续。若准备失败，保留原始错误并停止后续操作，不得从其他来源下载或绕过该步骤。

## 3. 检查与完成登录

在本次对话首次执行任意 Skill 接口脚本前检查登录状态：

```bash
<cli_path> auth status
```

按结果处理：

- **未登录**：运行 `<cli_path> auth login`，由用户本人完成授权，再次检查登录状态。
- **已登录且账号一致**：记录本次对话已完成账号确认，继续执行 Skill 接口脚本。
- **已登录但账号不一致**：暂停操作，告知用户当前登录账号。仅在用户明确同意切换后执行 `auth logout` 和 `auth login`；用户确认继续使用当前账号时，方可继续。

不得使用目标接口脚本、CLI 业务命令或 `--help` 代替首次登录状态检查。登录成功后仍须确认 `auth status` 中的账号与预期一致。

首次确认成功后，同一对话中的查询、导出、导入、草稿校验、发布和正式版校验直接复用该结果，不得在每个脚本前重复调用 `auth status`。仅在以下情况重新检查：

- 执行过 `auth login` 或 `auth logout`。
- 用户确认切换账号。
- 封装脚本明确报告认证失效或需要重新登录。
- 当前对话尚未完成过账号确认。

## 4. 执行 Skill 接口脚本

完成首次登录检查后，通过封装脚本执行操作，并显式添加：

```text
--scene taihu-oauth
```

查询脚本的参数见 [query-helpers.md](query-helpers.md)。Agent 字段和格式见 [agent-definition.md](agent-definition.md)。导出、导入、草稿校验、版本冲突、发布确认和临时文件清理继续遵循 [SKILL.md](../SKILL.md)。

太湖 OAuth 场景下还需注意：

- 导出或修改已有 Agent 时显式提供 `agent_id`。
- 记录导出结果中的 `agent_latest_revision`，并在 `NEW_DRAFT` 或 `NEW_VERSION` 时原样传入。
- `agent_draft_revision` 无法取得时不得伪造。
- 封装脚本失败时保留原始错误，不得改用 CLI 业务命令绕过。
