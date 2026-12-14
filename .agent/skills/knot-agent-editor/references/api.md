# Knot Agent API 参考

> ⚠️ **重要声明：本文档所列接口仅供本技能内部使用**
>
> 本文档中涉及的所有 API 接口均为**专门为本技能提供的内部接口，并非对外公开接口**。
> 这些接口**随时可能被调整、变更或下线，不保证稳定性与兼容性**。
> **请勿在本技能脚本之外直接使用或依赖这些接口**，也不要将其用于其他项目或系统集成。

> ⚠️ **重要提示：本文档内容可能存在滞后**
>
> Knot 平台的 API 接口会持续迭代，可能新增字段或调整结构，但本文档未必同步更新。
> **请以实际接口返回的字段为准**——真实响应是最权威的字段参考，优先级高于本文档的任何描述。
> 如发现本文档与实际返回内容不一致，以实际返回内容为准。

BASE_URL: 取 `scripts/common.py` 中的 `BASE_URL`

所有请求需忽略 SSL 校验（`verify=False`），除 `get_config` 外均需 header：`x-knot-api-token: <token>`

---

## 获取 API Token

**POST** `/api/v1/mcpport/get_config`

Headers: `X-Username: {KNOT_USERNAME}`

Request:
```json
{
  "jwt_token": "<KNOT_JWT_TOKEN>",
  "for_knot_api_token": true
}
```

Response:
```json
{
  "code": 0,
  "data": { "knot_api_token": "<token>" },
  "msg": "ok"
}
```

---

## 查询管理的 Agent 列表

**POST** `/openapi/v1/agents/list`

Request:
```json
{
  "scope": "MANAGE",  // 必填，查询范围枚举：MANAGE=有管理权限的，EXECUTE=有执行权限的
  "agent_id": "",     // 可选，按 id 精确查询
  "keyword": ""       // 可选，按名称/描述关键字过滤
}
```

`scope` 枚举值：
- `MANAGE`：查询当前用户有管理权限的 Agent
- `EXECUTE`：查询当前用户有执行权限的 Agent

Response:
```json
{
  "code": 0,
  "msg": "ok",
  "data": [
    {
      "id": "agent_xxx",
      "name": "智能体名称",
      "desc": "描述",
      "can_edit": true,
      "create_time": "2024-01-01 00:00:00",
      "update_time": "2024-01-01 00:00:00"
    }
  ]
}
```

---

## 查询可用大模型列表

**POST** `/openapi/v1/agents/list_available_llm_model`

Request:
```json
{ "agent_id": "<agent_id>" }
```

Response:
```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "models": [
      {
          "display_name": "DeepSeek-V4-Pro",
          "model_name": "tokenhub_deepseek-v4-pro",
          "desc": "DeepSeek 最新旗舰模型。不支持多模态",
          "is_outer_model": true,
          "icon_url": "",
          "is_support_thinking": true,
          "reasoning_effort": [
              {
                  "name": "high",
                  "display_name": "High",
                  "tip": "高的推理深度，适合复杂的任务"
              },
              {
                  "name": "max",
                  "display_name": "Max",
                  "tip": "超高的推理深度，适合大型复杂的任务"
              }
          ],
          "token_cost_rate": "0.12x"
      }
    ],
    "default_model": "claude-3-5-sonnet",
    "specified_model": ""
  }
}
```

---

## 导出 Agent 定义文件

**GET** `/openapi/v1/agents/export`

Query 参数：

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `agent_id` | string | 是 | 目标 Agent 的 ID |
| `content` | string | 是 | 导出内容类型：`LATEST`=正式版本，`DRAFT`=草稿，`SPECIFIED`=指定版本 |
| `revision` | uint32 | 否 | 版本号，仅 `content=SPECIFIED` 时有效 |

`content` 枚举值（对应 proto `Content.Option`）：
- `LATEST`：导出正式版本
- `DRAFT`：导出草稿
- `SPECIFIED`：导出指定版本（必须同时传 `revision`）

Response: 直接返回 Agent 定义文件的 Markdown 字符串（无 JSON 包装）。

---

## 导入 Agent 定义文件

**POST** `/openapi/v1/agents/import`

Content-Type: `multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` | file | 是 | Agent 定义文件（Markdown 格式），作为文件字段上传 |
| `target` | string | 是 | 操作类型枚举，见下方说明 |
| `agent_id` | string | 否 | 目标 Agent ID，`NEW_DRAFT` / `NEW_VERSION` 时必填 |
| `agent_latest_revision` | uint32 | `NEW_DRAFT`/`NEW_VERSION` 时必填 | 导出时记录的最新正式版本号，用于并发冲突检测。服务端校验当前版本是否与该值一致；不一致则报错 |

`target` 枚举值（对应 proto `Target.Option`）：
- `NEW_AGENT`：从定义文件创建全新 Agent，`agent_id` 可不传
- `NEW_VERSION`：为已有 Agent 发布新的不可变版本并设为最新正式版，`agent_id` 必填（**高危**）
- `NEW_DRAFT`：为已有 Agent 创建或覆盖草稿，`agent_id` 必填

`content` 必须为合法的 Agent 定义文件内容（Markdown 字符串），通常由导出接口获得。

Response:
```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "agent_id": "877c45a6f2f542e0b3dadb089f6ef532",
    "revision": 5
  }
}
```

**⚠️ `target=NEW_VERSION` 为高危操作**：发布后所有用户的正式对话立即使用新版本，执行前必须获得用户明确确认。

---

## 查询 Agent 标签列表

**POST** `/openapi/v1/agents/list_tags`

Request: 空 JSON 对象 `{}`

Response:
```json
{
  "code": 0,
  "msg": "ok",
  "data": [
    {
      "id": "tag_xxx",
      "tag_name": "internal_name",
      "display_name": "显示名称"
    }
  ]
}
```

字段说明：
- `id`：标签唯一 ID
- `tag_name`：标签内部名称（英文标识符），用于 Agent 定义文件的 `tags` 字段
- `display_name`：标签展示名称（用于展示给用户）

---

## 列出可用知识库

**POST** `/openapi/v1/agents/list_knowledge_bases`

Request:
```json
{
  "ids": [],       // 可选，按 ID 精确过滤
  "keyword": ""    // 可选，按名称/描述关键字过滤
}
```

Response:
```json
{
  "code": 0,
  "msg": "ok",
  "data": [
    {
      "id": "kb_xxx",
      "name": "内部名称",
      "display_name": "展示名称",
      "desc": "描述"
    }
  ]
}
```

---

## 列出可用规则（Rule）

**POST** `/openapi/v1/agents/list_rules`

Request / Response 结构与"列出可用知识库"相同。

---

## 列出可用技能（Skill）

**POST** `/openapi/v1/agents/list_skills`

Request / Response 结构与"列出可用知识库"相同。

---

## 列出可用 MCP Server

**POST** `/openapi/v1/agents/list_mcps`

Request:
```json
{
  "ids": [],       // 可选，按 ID 精确过滤
  "keyword": ""    // 可选，按名称/描述关键字过滤
}
```

Response:
```json
{
  "code": 0,
  "msg": "ok",
  "data": [
    {
      "id": "mcp_xxx",
      "name": "内部名称",
      "display_name": "展示名称",
      "desc": "描述",
      "server": { }   // MCP Server 配置对象（结构由平台定义）
    }
  ]
}
```

---

## 列出可用插件（Plugin）

**POST** `/openapi/v1/agents/list_plugins`

Request:
```json
{
  "ids": [],       // 可选，按 ID 精确过滤
  "keyword": ""    // 可选，按名称/描述关键字过滤
}
```

Response:
```json
{
  "code": 0,
  "msg": "ok",
  "data": [
    {
      "id": "plugin_xxx",
      "name": "内部名称",
      "display_name": "展示名称",
      "desc": "描述"
    }
  ]
}
```

该接口的输入输出结构与 `/openapi/v1/agents/list_knowledge_bases` 保持一致，仅资源类型不同。

---

## 列出可用工作区（Workspace）

**POST** `/openapi/v1/agents/list_workspaces`

Request:
```json
{
  "ids": [],       // 可选，按 ID 精确过滤
  "keyword": ""    // 可选，按名称/描述关键字过滤
}
```

Response:
```json
{
  "code": 0,
  "msg": "ok",
  "data": [
    {
      "id": "ws_xxx",
      "name": "工作区名称",
      "path": "/data/workspace",
      "desc": "描述",
      "host": "主机地址",
      "os": "linux",
      "enable": true
    }
  ]
}
```

字段说明：
- `id`：工作区唯一 ID
- `name`：工作区名称
- `path`：工作区的工作路径
- `desc`：工作区描述
- `host`：工作区的主机地址
- `os`：工作区的操作系统
- `enable`：是否启用

---

## 错误处理

- `code != 0`：操作失败，展示 `msg` 字段内容给用户
- 网络异常：提示用户稍后重试
- `can_edit=false`：提示用户无该 agent 的编辑权限
