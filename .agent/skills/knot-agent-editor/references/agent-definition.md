# Agent 定义文件

> ⚠️ **重要提示：本文档字段说明可能存在滞后**
>
> Knot 平台的 Agent 定义格式会持续迭代，可能新增字段或调整结构，但本文档未必同步更新。
> **请以实际导出的 Agent 定义文件中的字段为准**——通过导出接口获取的真实文件是最权威的字段参考，优先级高于本文档的任何描述。
> 如发现本文档与实际导出内容不一致，以实际导出内容为准。

Agent 定义文件是描述 Knot 平台智能体完整配置的 YAML 前置元数据文件，格式与 SKILL.md 类似，通过 `---` 包裹的 YAML 块定义智能体的所有属性，正文为智能体的系统提示词。

## ⚠️ 易错字段速查（编辑前必读）

导入接口**只识别下表中的合法字段名，无法匹配的字段会被静默丢弃且不报错**。编辑下列字段前务必按此处的准确名称与层级填写，不要凭记忆拼写：

| 配置项 | ✅ 正确字段（含层级） | ❌ 常见错误写法 |
|--------|----------------------|-----------------|
| 欢迎语 | `conversation.welcome_message` | 顶层 `welcome_msg` / 顶层 `welcome_message` |
| 推荐问题 | `conversation.suggested_questions` | 顶层 `suggested_questions` |
| 对话模型调用上限 | `conversation.max_model_calls` | 顶层 `max_model_calls` |
| 模型名称 | `model.name`（需 `model.policy: SPECIFIED`） | 顶层 `model` 直接写字符串 |
| 系统提示词 | YAML 块**之后的正文**，不是 YAML 字段 | 写成 `system_prompt` 字段 |
| 图标 | 顶层 `icon_url` | `icon` / `avatar` |

> 凡涉及 `conversation`（欢迎语、推荐问题、猜你想问、沙箱）下的字段，必须嵌在 `conversation:` 块内，不能提升到顶层。编辑后务必导出草稿回读，确认字段已生效（见 SKILL.md 核心工作流）。

## 字段索引

| 字段 | 必填 | 说明 |
|------|------|------|
| `schema` | ✅ | 文件类型标识，固定值 |
| `name` | ✅ | 智能体显示名称 |
| `description` | ✅ | 功能描述 |
| `tags` | 可选 | 分类标签列表 |
| `scene_type` | 可选 | 对话场景类型（`COMMON` / `CODE`） |
| `knowledge_bases` | 可选 | 关联知识库 |
| `mcps` | 可选 | MCP 工具服务 |
| `rules` | 可选 | 关联规则 |
| `sub_agents` | 可选 | 子智能体 |
| `skills` | 可选 | 加载的 Skill |
| `client_tools` | 可选 | 客户端工具（如 terminal） |
| `plugins` | 可选 | 插件配置 |
| `model` | 可选 | 大模型配置 |
| `workspace` | 可选 | 工作区配置 |
| `memory` | 可选 | 记忆功能配置 |
| `conversation` | 可选 | 欢迎语、推荐问题等对话设置 |
| `icon_url` | 可选 | 智能体图标 URL |

## 文件结构

```
---
schema:
    type: agent
    version: "1.0"
    platform: knot
name: <智能体名称>
description: <智能体描述>
... （其他配置字段）
---
<系统提示词正文>
```

## 字段说明

### schema（必需）

标识文件类型和版本，固定值：

```yaml
schema:
    type: agent
    version: "1.0"
    platform: knot
```

### name（必需）

智能体的显示名称。

### description（必需）

智能体的功能描述，用于帮助用户了解该智能体的用途。

### tags（可选）

智能体的分类标签列表，用于在平台上归类和检索。

> ⚠️ 列表中每项填写标签的 **`tag_name`**（内部英文标识符），而非 `id` 或 `display_name`。
> 可通过 `list_tags.py` 查询所有合法的 `tag_name`（见 `references/query-helpers.md`）。

```yaml
tags:
    - agent-autonomous-planning
    - agent-development
```

### scene_type（可选）

对话场景类型，影响界面交互模式。

- `COMMON`：通用对话模式（默认）
- `CODE`：代码开发模式，提供代码编辑器等增强功能

### knowledge_bases（可选）

配置智能体关联的知识库。

```yaml
knowledge_bases:
    items:
        - id: "<知识库 ID>"
        - id: "<知识库 ID>"
```

### mcps（可选）

配置智能体可使用的 MCP 工具服务。

其中 `server` 是一个自由结构的 JSON/Map，字段内容取决于具体 MCP 服务的接入方式，以下示例仅供参考，实际以平台配置为准。

```yaml
mcps:
    items:
        - id: "<MCP 服务 ID>"
          config:
            server:                               # JSON/Map，结构因服务而异，以下仅供参考
                url: http://example.com/sse       # 服务地址
                transportType: ""                 # 传输类型，streamable-http 或留空（SSE）
                timeout: 0                        # 超时时间（秒），0 表示默认
                disabled: false                   # 是否禁用
                addr_type: ""
                args: []
                command: ""
                env: {}
                headers: {}
                metadata: {}
                polaris: null
                security_zone: ""
            tool_policy: ALLOW_ALL                # 工具访问策略
            tool_whitelist:                       # 仅 WHITELIST_ONLY 时生效
                - tool_name_1
                - tool_name_2
```

**tool_policy 可选值：**
- `ALLOW_ALL`：允许使用该 MCP 服务的所有工具（默认）
- `WHITELIST_ONLY`：仅允许使用 `tool_whitelist` 中列出的工具

### rules（可选）

配置智能体关联的规则（Rule）。

```yaml
rules:
    items:
        - id: "<规则 ID>"
        - id: "<规则 ID>"
```

### sub_agents（可选）

配置智能体可调用的子智能体。

```yaml
sub_agents:
    items:
        - id: "<子智能体 ID>"
          config:
            model:
                name: <模型名称>        # 子智能体使用的模型（覆盖子智能体自身配置）
            workspace:
                id: "<工作区 ID>"       # 子智能体使用的工作区 ID
            enable_history: false       # 是否在会话内保留子智能体的上下文（默认 false）
```

### skills（可选）

配置智能体加载的 Skill。

```yaml
skills:
    items:
        - id: "<Skill ID>"
        - id: "<Skill ID>"
    config:
        forbid_local_skills: true           # 是否禁止加载工作区本地 Skill（默认 false，即支持加载）
        filter_unauthorized_skills: true    # 对话时过滤掉没有权限的 Skill（默认 false）
```

**config 字段说明：**
- `forbid_local_skills`：设为 `true` 时，禁止加载工作区本地 Skill，仅使用 `items` 中配置的平台 Skill。
- `filter_unauthorized_skills`：设为 `true` 时，对话中会自动过滤掉当前用户没有访问权限的 Skill。**仅当 `forbid_local_skills: true` 时此字段才生效。**

### client_tools（可选）

配置智能体可使用的客户端工具（在用户侧执行的工具）。

其中 `config` 是一个自由结构的 JSON/Map，字段内容取决于具体工具类型。目前已知的特殊配置：

- `name: terminal`（终端工具）的 `config` 支持 `command_blacklist` 字段，用于设置禁止执行的命令黑名单。

```yaml
client_tools:
    items:
        - name: terminal            # 工具名称
          config:                   # JSON/Map，结构因工具类型而异
            command_blacklist:      # 仅 terminal 工具支持，命令黑名单
                - "rm -rf"
                - "sudo"
        - name: other_tool
          config:                   # 其他工具的 config 结构由该工具自身定义
            key: value
```

### plugins（可选）

配置智能体加载的插件（Plugin）。对应 YAML 写法：

```yaml
plugins:
    items:
        - id: "<Plugin ID>"
        - id: "<Plugin ID>"
    config:
        forbid_local_plugins: false     # 是否禁止加载工作区本地 Plugin（默认 false，即支持加载）
```

**config 字段说明：**
- `forbid_local_plugins`：设为 `true` 时，禁止加载工作区本地 Plugin，仅使用 `items` 中配置的平台 Plugin。

### model（可选）

```yaml
model:
    policy: SPECIFIED                   # 模型选择策略
    name: <模型名称>                     # 指定或默认的模型名称
    temperature: 1.0                    # 温度参数
    hide_selector: false                # 是否在对话页面隐藏模型选择器（默认 false，即显示选择器）
    fallback_model_name: <备用模型名称>  # 备用模型名称，policy 为 SPECIFIED 时才允许填入
    specified_model_config:             # 指定模型的其他配置，policy 为 SPECIFIED 时才允许填入
        reasoning_effort: ""            # 推理强度，空字符串表示不配置
        enable_thinking: true           # 是否开启思考模式（三态，见下方说明）
        max_context_tokens: 8192        # 最大上下文令牌数（三态，见下方说明）
```

**policy 可选值：**
- `UNSET`：未设置，使用平台默认模型，对话时允许用户切换
- `SPECIFIED`：使用 `name` 字段指定的模型，对话时不允许用户切换
- `INTERNAL_ONLY`：仅允许使用内部模型，不允许使用外部模型
- `DEFAULT`：使用用户指定的默认模型，对话时允许用户切换

**fallback_model_name**：备用模型名称，仅 `policy: SPECIFIED` 时允许填入。当指定模型不可用时，自动切换到该备用模型。

**specified_model_config**：指定模型的额外参数，仅 `policy: SPECIFIED` 时允许填入。不同模型支持的配置项不同，以下字段需特别注意三态语义：

> ⚠️ **`enable_thinking` 三态说明**
>
> 该字段使用 `google.protobuf.BoolValue` 包装类型，区分"未设置"与"设置为 false"两种状态：
> - **字段缺失（未填写）**：表示"未配置"，由模型自身决定是否开启思考模式。不同模型的默认行为不同，部分模型默认开启，部分默认关闭。
> - **`enable_thinking: false`**：明确关闭思考模式。
> - **`enable_thinking: true`**：明确开启思考模式。
>
> 因此，"不填写该字段"与"填写 `false`"效果不同，请根据实际需求明确设置。

> ⚠️ **`max_context_tokens` 三态说明**
>
> 该字段使用 `google.protobuf.UInt32Value` 包装类型，同样区分"未设置"与"设置为 0"：
> - **字段缺失（未填写）**：表示"未配置"，使用模型默认的上下文长度限制。不同模型默认值不同。
> - **`max_context_tokens: <数值>`**：明确限制最大上下文令牌数，覆盖模型默认值。
>
> 如无特殊需求，建议不填写该字段，让模型使用其默认上下文长度。

### workspace（可选）

配置智能体的工作区。

```yaml
workspace:
    policy: SPECIFIED       # 工作区分配策略
    id: "<工作区 ID>"        # 指定工作区 ID（policy 为 SPECIFIED 时生效）
    hide_selector: false    # 是否隐藏工作区选择器（policy 为 AUTO_ASSIGN_FOR_USER 时此字段无效）
```

**policy 可选值：**
- `UNSET`：未设置
- `SPECIFIED`：使用 `id` 字段指定的工作区
- `AUTO_ASSIGN_FOR_USER`：自动为每个用户分配独立工作区（此时 `hide_selector` 无效）

### memory（可选）

配置智能体的记忆功能。

```yaml
memory:
    disable: false   # 是否禁用记忆功能（默认 false，即对话默认开启记忆）
```

### conversation（可选）

配置对话相关设置，对应 proto 定义如下：

```proto
message Conversation {
    string welcome_message = 1;
    repeated string suggested_questions = 2;
    bool enable_guess_question = 3; // 是否开启"猜你想问"
    AgentSandboxInfo sandbox = 4;   // 安全沙箱配置
    uint32 max_model_calls = 5;     // 对话模型调用最大调用次数；0 表示未配置使用系统默认，可选：0,50,200,500,1000
}
```

对应 YAML 写法：

```yaml
conversation:
    welcome_message: "<欢迎语>"                  # 欢迎语
    suggested_questions:                         # 推荐问题列表，展示在对话入口
        - "<推荐问题 1>"
        - "<推荐问题 2>"
    enable_guess_question: true                  # 是否开启"猜你想问"功能
    sandbox:
        enable_sandbox: true                     # 是否启用安全沙箱（代码执行隔离）
    max_model_calls: 0                           # 对话模型调用最大调用次数；0 表示未配置，可选值：0、50、200、500、1000
```

### icon_url（可选）

智能体的图标 URL。

```yaml
icon_url: https://example.com/icon.png
```

## 完整示例

```yaml
---
schema:
    type: agent
    version: "1.0"
    platform: knot
name: <智能体名称>
description: <智能体描述>
tags:
    - <标签 1>
    - <标签 2>
scene_type: CODE
knowledge_bases:
    items:
        - id: "<知识库 ID>"
rules:
    items:
        - id: "<规则 ID>"
mcps:
    items:
        - id: "<MCP 服务 ID>"         # 使用白名单策略的示例
          config:
            server:                   # JSON/Map，结构因服务而异，以下仅供参考
                url: http://example.com/sse
                transportType: ""
                timeout: 0
                disabled: false
                addr_type: ""
                args: []
                command: ""
                env: {}
                headers: {}
                metadata: {}
                polaris: null
                security_zone: ""
            tool_policy: WHITELIST_ONLY
            tool_whitelist:
                - tool_name_1
                - tool_name_2
        - id: "<MCP 服务 ID>"         # 使用全量策略的示例
          config:
            server:                   # JSON/Map，结构因服务而异，以下仅供参考
                url: http://example.com/mcp
                transportType: streamable-http
                timeout: 60
                disabled: false
                addr_type: ""
                args: []
                command: ""
                env: {}
                headers: {}
                metadata: {}
                polaris: null
                security_zone: ""
            tool_policy: ALLOW_ALL
sub_agents:
    items:
        - id: "<子智能体 ID>"
          config:
            model:
                name: <模型名称>
            workspace:
                id: "<工作区 ID>"
            enable_history: false
skills:
    items:
        - id: "<Skill ID>"
        - id: "<Skill ID>"
    config:
        forbid_local_skills: true
        filter_unauthorized_skills: true
client_tools:
    items:
        - name: terminal
          config:                     # JSON/Map，terminal 工具支持 command_blacklist
            command_blacklist:
                - "rm -rf"
plugins:
    items:
        - id: "<Plugin ID>"
    config:
        forbid_local_plugins: false
model:
    policy: SPECIFIED
    name: <模型名称>
    temperature: 1.0
    hide_selector: false
    fallback_model_name: <备用模型名称>
    specified_model_config:
        reasoning_effort: ""
        enable_thinking: true
        max_context_tokens: 8192
workspace:
    policy: SPECIFIED
    id: "<工作区 ID>"
    hide_selector: false
memory:
    disable: false
conversation:
    welcome_message: "<欢迎语>"
    suggested_questions:
        - "<推荐问题 1>"
        - "<推荐问题 2>"
    enable_guess_question: true
    sandbox:
        enable_sandbox: true
    max_model_calls: 0
icon_url: https://example.com/icon.png
---
智能体系统提示词写在这里。
```
