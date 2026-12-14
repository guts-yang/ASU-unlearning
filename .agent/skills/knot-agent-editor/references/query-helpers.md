# 辅助查询脚本

本文件收纳创建/修改 Agent 过程中用到的**资源查询与校验脚本**。这类脚本不直接改动 Agent 配置，仅用于：

- 确认目标 Agent 的 `agent_id` 与编辑权限
- 在编辑定义文件的某个字段前，查出该字段需要的合法 ID（模型名、Skill ID、MCP ID、规则 ID 等）

> 仅当需要确认目标 Agent，或编辑相关字段需要校验合法 ID 时，才需读取本文件。

脚本路径为本 Skill 目录下的 `scripts/<script_name>.py`，使用绝对路径调用。

所有查询脚本均支持：

```text
--scene knot-token|taihu-oauth
```

不传时默认 `knot-token`，且不自动切换场景。用户明确指定 `taihu-oauth`，或 Knot Token 失败需要退化到该场景时，必须先阅读并遵循 [taihu-oauth-guide.md](taihu-oauth-guide.md)，完成登录状态与账号检查后再显式传入 `--scene taihu-oauth`。从默认场景退化时必须保留原始错误。

---

## list_agents.py — 查询 Agent 列表（澄清目标 / 查找子智能体）

`--scope` 为可选参数，默认为 `MANAGE`：
- `MANAGE`：查询名下有**管理权限**的 Agent，用于确认待编辑的目标 Agent 的 `agent_id` 及编辑权限（`can_edit`）。
- `EXECUTE`：查询名下有**执行权限**的 Agent，用于查找可配置为子智能体（`sub_agents`）的 Agent ID。

```bash
# 列出名下所有有管理权限的 Agent（默认范围，查找待编辑的 Agent）
python <skill_path>/scripts/list_agents.py

# 列出名下所有有执行权限的 Agent（查找可用的子智能体）
python <skill_path>/scripts/list_agents.py --scope EXECUTE

# 按名称/描述关键字过滤（默认查询有管理权限的 Agent）
python <skill_path>/scripts/list_agents.py --keyword 客服

# 按 agent_id 精确查询（默认查询有管理权限的 Agent）
python <skill_path>/scripts/list_agents.py --agent_id <agent_id>
```

---

## list_models.py — 查询可用模型（编辑 model 字段前）

编辑定义文件的 `model.name` 字段前，用此脚本确认合法的 `model_name`，避免填入不存在的模型导致导入失败。

```bash
# 查看指定 Agent 可用的大模型列表
python <skill_path>/scripts/list_models.py --agent_id <agent_id>

# 不传 --agent_id 则查询创建场景下允许使用的模型
python <skill_path>/scripts/list_models.py
```

---

## list_tags.py — 查询可用标签（编辑 tags 字段前）

编辑 Agent 定义文件的 `tags` 字段前，用此脚本列出平台上所有可用标签。

```bash
# 列出所有可用标签
python <skill_path>/scripts/list_tags.py
```

输出列：`id`、`tag_name`（内部名称）、`display_name`（展示名称）。

> Agent 定义文件的 `tags` 字段填写 **`tag_name`**，而非 `id` 或 `display_name`。

---

## list_knowledge_bases.py — 查询可用知识库（编辑 knowledge_bases 字段前）

编辑 Agent 定义文件的 `knowledge_bases` 字段前，用此脚本查出合法的知识库 ID。

```bash
# 列出所有可用知识库
python <skill_path>/scripts/list_knowledge_bases.py

# 按关键字过滤
python <skill_path>/scripts/list_knowledge_bases.py --keyword 产品

# 按 ID 精确查询（可多个）
python <skill_path>/scripts/list_knowledge_bases.py --ids kb_xxx kb_yyy
```

输出列：`id`、`name`、`display_name`、`desc`。Agent 定义文件中填写 **`id`** 字段。

---

## list_rules.py — 查询可用规则（编辑 rules 字段前）

编辑 Agent 定义文件的 `rules` 字段前，用此脚本查出合法的规则 ID。

```bash
# 列出所有可用规则
python <skill_path>/scripts/list_rules.py

# 按关键字过滤
python <skill_path>/scripts/list_rules.py --keyword 安全

# 按 ID 精确查询
python <skill_path>/scripts/list_rules.py --ids rule_xxx
```

输出列：`id`、`name`、`display_name`、`desc`。Agent 定义文件中填写 **`id`** 字段。

---

## list_skills.py — 查询可用技能（编辑 skills 字段前）

编辑 Agent 定义文件的 `skills` 字段前，用此脚本查出合法的技能 ID。

```bash
# 列出所有可用技能
python <skill_path>/scripts/list_skills.py

# 按关键字过滤
python <skill_path>/scripts/list_skills.py --keyword pdf

# 按 ID 精确查询
python <skill_path>/scripts/list_skills.py --ids skill_xxx
```

输出列：`id`、`name`、`display_name`、`desc`。Agent 定义文件中填写 **`id`** 字段。

---

## list_mcps.py — 查询可用 MCP Server（编辑 mcps 字段前）

编辑 Agent 定义文件的 `mcps` 字段前，用此脚本查出合法的 MCP ID 及 `server` 配置。

```bash
# 列出所有可用 MCP Server（同时打印 server 配置）
python <skill_path>/scripts/list_mcps.py

# 按关键字过滤
python <skill_path>/scripts/list_mcps.py --keyword browser

# 按 ID 精确查询
python <skill_path>/scripts/list_mcps.py --ids mcp_xxx
```

输出列：`id`、`name`、`display_name`、`desc`，以及每条的 `server` JSON 配置。
Agent 定义文件中填写 **`id`** 和 **`server`** 字段，`server` 内容直接取输出的 JSON。

---

## list_plugins.py — 查询可用插件（编辑 plugins 字段前）

编辑 Agent 定义文件的 `plugins` 字段前，用此脚本查出合法的插件 ID。

```bash
# 列出所有可用插件
python <skill_path>/scripts/list_plugins.py

# 按关键字过滤
python <skill_path>/scripts/list_plugins.py --keyword browser

# 按 ID 精确查询
python <skill_path>/scripts/list_plugins.py --ids plugin_xxx
```

请求支持 `ids` / `keyword`，输出列为 `id`、`name`、`display_name`、`desc`。Agent 定义文件中填写 **`id`** 字段。

---

## list_workspaces.py — 查询可用工作区（编辑工作区相关字段前）

编辑 Agent 定义文件的工作区相关字段前，用此脚本查出合法的工作区 ID。

```bash
# 列出所有可用工作区
python <skill_path>/scripts/list_workspaces.py

# 按关键字过滤
python <skill_path>/scripts/list_workspaces.py --keyword dev

# 按 ID 精确查询（可多个）
python <skill_path>/scripts/list_workspaces.py --ids ws_xxx ws_yyy
```

输出列：`id`、`name`、`path`、`host`、`desc`、`os`、`enable`。Agent 定义文件中填写 **`id`** 字段。

---

## 扩展约定

新增资源查询脚本统一追加到本文件，并在 `SKILL.md` 的脚本目录表中登记一行即可。新增脚本应遵循现有约定：

- 复用 `common.py` 的认证与请求函数
- 用于编辑定义文件某字段前，查出该字段的合法 ID
