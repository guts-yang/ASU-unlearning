---
name: knot-cli
description: 调用Knot平台智能体并取回结果。可在 CodeBuddy、WorkBuddy 等外部产品中使用 Knot 智能体，也可在 Knot 平台内使用。触发条件：用户要求使用或指定某个 Knot 智能体；要把任务交给 Knot 侧处理，需要其知识库、Skills、MCP 工具；要列出可用的 Knot 智能体；要续聊之前的 Knot 会话；要在脚本中调用 Knot。不适用：创建或修改智能体配置。
metadata:
  version: "0.4.0"
---

# Knot CLI Skill

## 0. 使用前检查：是否已安装 knot-cli

每次使用前先检查：

```bash
# Linux / macOS
command -v knot-cli
```

```powershell
# Windows
Get-Command knot-cli
```

- 已安装：直接看下面的对话章节。
- 未安装（常见于 CodeBuddy、WorkBuddy 等外部平台）：按「附录：安装 knot-cli」引导用户完成网页授权安装。**必须经用户在网页上点击确认后才能安装，不得绕过授权，也不得自行索取或拼接用户的 token。**

---

## 1. 快速对话

用 `-p` 发送一次性问题，命令会等回答完成后才返回：

```bash
knot-cli chat -p "帮我分析这个项目的代码结构"
```

输出示例（文本模式）：

```text
[任务规划中]
回答内容……
requestID: 5ceb64d54b654593ac5e97c83cc2c6a7
sessionID: 63c383d8-d2af-45a1-bc62-f8b9635fc3b5
```

- 回答在中间，最后两行是本次的 `requestID` 和 `sessionID`，续聊要用到 `sessionID`。
- 简单问题几秒内返回；复杂任务可能持续数分钟，耗时长时参见「5. 在脚本中使用」。
- 不加 `-p` 会进入交互模式，需要人工输入，脚本和 AI 助手调用时务必带 `-p`。

---

## 2. 常用参数

| 参数 | 作用 | 示例 |
|------|------|------|
| `-p` | 一次性提问（必填，非交互） | `-p "你的问题"` |
| `-w` | 指定工作区目录，可重复；不传则用当前目录 | `-w /path/to/project` |
| `-a` | 指定智能体 ID，见「3. 指定智能体」 | `-a <agent_id>` |
| `--sessionId` | 沿用已有会话继续聊，见「4. 多轮对话」 | `--sessionId <id>` |
| `-o` | 输出格式：`text`（默认）、`json`、`stream-json` | `-o json` |
| `--files` | 附带文件，**必须是绝对路径**，可重复 | `--files /abs/a.log` |
| `--images` | 附带图片，**必须是绝对路径**，可重复 | `--images /abs/a.png` |
| `--no-update` | 跳过启动时的版本检查，脚本里建议加上 | `--no-update` |
| `--status-out` | 结束时额外输出成败状态，见「5. 在脚本中使用」 | `--status-out` |

模型一般无需指定，使用默认即可。确需指定时，先用 `knot-cli model list` 查看当前可用模型，再用 `-m <模型名>`。

---

## 3. 指定智能体

先查可用智能体及其 ID：

```bash
knot-cli list-agents
```

输出形如：

```text
智能体名称: Knot 数字分身
id: dfdb7457e1ff4ae9a004d737ad900969
---------------------------------------------
```

再用 `-a` 指定：

```bash
knot-cli chat -a <agent_id> -p "帮我做代码审查"
```

**注意**：智能体 ID 写错时不会报错，会悄悄退化成默认对话并正常返回。务必先用 `list-agents` 核对 ID，不要凭记忆填写。

---

## 4. 多轮对话

每次 `chat -p` 默认是一个全新会话。需要接着上一轮聊时，带上上一轮输出末尾的 `sessionID`：

```bash
knot-cli chat -p "再补充一下刚才的第二点" --sessionId 63c383d8-d2af-45a1-bc62-f8b9635fc3b5
```

---

## 5. 在脚本中使用

### 取结构化结果

用 `-o json`，结果是一行 JSON，回答在 `response` 字段，另有 `request_id` 和 token 用量 `stats`：

```bash
knot-cli chat -p "帮我分析这段日志" -o json --no-update
```

JSON 之后还会跟 `requestID`、`sessionID` 两行文本。**解析时只取第一行**，例如：

```bash
knot-cli chat -p "..." -o json --no-update | head -n1 | jq -r .response
```

### 判断成败

加 `--status-out`，末尾会多一行 `requestStatusResult`，用其中的 `status` 判断：

```text
requestStatusResult: {"status":"Success","error_msg":"",...}
```

`status` 为 `Success` 表示成功，否则读 `error_msg` 了解原因。

### 长任务放后台（Linux / macOS）

任务可能很久时，用 `nohup` 放到后台，输出写到文件，稍后再读：

```bash
nohup knot-cli chat -p "帮我分析这段日志中的异常" --no-update > /tmp/knot_result.log 2>&1 &
echo $! > /tmp/knot.pid

# 期间可以做别的事，需要结果时：
wait "$(cat /tmp/knot.pid)"
cat /tmp/knot_result.log
```

指定智能体同理，把命令换成 `knot-cli chat -a <agent_id> -p "..." --no-update` 即可。

---

## 6. 排错与任务管理

| 场景 | 命令 |
|------|------|
| 查看版本 | `knot-cli --version` |
| 命令无响应或服务异常，检查并自动修复 | `knot-cli doctor --fix` |
| 查看有哪些对话正在运行 | `knot-cli list-running` |
| 取消某个对话 | `knot-cli cancel --session-id <id>` 或 `--request-id <id>` |
| 升级到最新版本 | `knot-cli update` |

---

## 附录：安装 knot-cli

安装需要用户本人授权：脚本发起授权请求，用户在 Knot 页面点击确认，之后脚本自动完成安装。脚本位于本 skill 的 `scripts/` 目录（下文 `<skill目录>` 指本 SKILL.md 所在目录）。执行前先确认 `<skill目录>` 的真实路径：取读取本 SKILL.md 时使用的路径，不要凭经验猜测各平台的 skills 目录，路径不存在时再搜索 `setup.sh` / `setup.ps1`。

### 步骤

1. **直接发起授权并告知用户**（无需事先询问，发起授权本身不会安装任何东西，真正的同意由用户在网页上点击完成；命令立即返回，不会阻塞）：

```bash
# Linux / macOS
bash <skill目录>/scripts/setup.sh start
```

```powershell
# Windows
powershell -NoProfile -ExecutionPolicy Bypass -File <skill目录>\scripts\setup.ps1 start
```

2. **转述授权链接**：脚本会输出「授权链接」和「有效期」。必须**原样**转述链接（不要改写、不要缩短、不要遗漏参数），并在同一条消息里说明原因和操作，一次说清：

> 当前电脑还没有安装 knot-cli，需要你在网页上确认一次才能安装。请在浏览器打开下面的链接，点击「是我发起的，确认安装」。链接仅 5 分钟内有效（有效期至 HH:MM），请立即操作，确认后回到本对话，回复我「已确认」。

3. **等待确认并安装**：用户回复「已确认」后执行：

```bash
bash <skill目录>/scripts/setup.sh wait
```

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File <skill目录>\scripts\setup.ps1 wait
```

4. **按退出码处理**：

| 退出码 | 含义 | 处理 |
|--------|------|------|
| 0 | knot-cli 已安装可用 | 按脚本提示检查 PATH，然后继续使用 |
| 10 | 用户还没确认 | 提醒用户点击链接中的「确认安装」，随后再次执行 `wait` |
| 11 | 已过期或被拒绝 | 脚本输出为「已过期/已失效」：直接重新执行 `start`，并把新链接转述给用户，无需先询问。脚本输出为「用户拒绝了」：不要自动重发，先问用户是否需要重新安装 |
| 1 | 其他失败 | 把脚本输出的错误原因告诉用户，不要自行重试超过 2 次 |
| 2 | 参数错误 | 检查命令参数后重试 |

### 选择环境

默认连接正式环境，**不要**主动加环境参数。只有用户明确说要用测试环境（如「用 test 环境」「连测试服」）时，才在 `start` 后追加环境参数（域名为 test.knot.woa.com）：

```bash
# Linux / macOS
bash <skill目录>/scripts/setup.sh start --env test
```

```powershell
# Windows
powershell -NoProfile -ExecutionPolicy Bypass -File <skill目录>\scripts\setup.ps1 start -Env test
```

`wait` 会自动沿用 `start` 时的环境，不需要再加参数。测试环境输出里会多一行「【环境】测试环境」，转述链接时一并告诉用户。

### 注意事项

- 同一个授权请求在 5 分钟内重复执行 `start` 会沿用同一个链接，脚本会提示剩余有效时间。
- 安装命令只能领取一次；如果领取后安装失败，需要重新执行 `start` 授权。
- 脚本把授权进度保存在用户目录下的 `.knot-cli-setup/`，请勿读取、打印或转发其中的内容。
- 安装完成后如果提示找不到 `knot-cli`，按脚本给出的 `PATH` 提示在当前终端执行，或使用完整路径调用。
- 更多安装说明：https://iwiki.woa.com/p/4016921090
