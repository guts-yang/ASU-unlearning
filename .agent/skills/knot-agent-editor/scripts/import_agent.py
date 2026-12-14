#!/usr/bin/env python3
"""导入/修改/发布智能体配置。详细 target 说明与示例见 --help。"""
import sys
import os
import re
import argparse
import requests
import urllib3

sys.path.insert(0, os.path.dirname(__file__))
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
from common import (
    BASE_ORIGIN,
    BASE_URL,
    add_scene_argument,
    get_auth_headers,
    get_knot_env,
    parse_current_agent_id,
    run_cli,
)

TARGET_DESC = {
    "NEW_AGENT": "创建全新 Agent",
    "NEW_DRAFT": "覆盖 Agent 草稿",
    "NEW_VERSION": "发布新的正式版本",
}

# NEW_DRAFT / NEW_VERSION 必须显式指定 --agent_id
NEED_AGENT_ID = {"NEW_DRAFT", "NEW_VERSION"}


def do_import(scene: str, content_str: str, target: str, agent_id: str,
              agent_latest_revision: int) -> dict:
    """按场景调用 HTTP import 接口或太湖 OAuth CLI。"""
    if scene == "taihu-oauth":
        cli_args = ["--target", target, "--content", content_str]
        if agent_id:
            cli_args.extend(["--agent_id", agent_id])
        if agent_latest_revision:
            cli_args.extend(["--agent_latest_revision", str(agent_latest_revision)])
        result = run_cli("import-agent", cli_args, check_code=False)
        if "code" in result and result.get("code") != 0 and not _is_conflict(result):
            print(f"错误：CLI import-agent 请求失败：{result.get('msg')}", file=sys.stderr)
            sys.exit(1)
        return result

    headers = get_auth_headers()
    upload_headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
    files = {"file": ("agent.md", content_str.encode("utf-8"), "text/markdown")}
    data = {"target": target, "agent_latest_revision": str(agent_latest_revision)}
    if agent_id:
        data["agent_id"] = agent_id
    resp = requests.post(
        f"{BASE_URL}/openapi/v1/agents/import",
        headers=upload_headers,
        files=files,
        data=data,
        verify=False,
        timeout=30,
    )

    resp.raise_for_status()
    result = resp.json()
    if _is_conflict(result):
        _print_conflict(result)
        sys.exit(3)
    if "code" in result and result.get("code") != 0:
        print(f"错误：API 请求失败：{result.get('msg')}", file=sys.stderr)
        sys.exit(1)
    return result


def _is_conflict(result: dict) -> bool:
    return result.get("code") == 400 and "revision mismatch" in (result.get("msg") or "").lower()


def _print_conflict(result: dict):
    """打印版本冲突信息，原始 msg 中含有当前最新 revision，供调用方决策使用。"""
    msg = result.get("msg", "revision mismatch")
    print(f"⚠️  版本冲突：{msg}", file=sys.stderr)
    print("ℹ️  请从上方错误信息中获取当前最新 agent_latest_revision", file=sys.stderr)


def load_file_content(path: str) -> str:
    """读取 Markdown 定义文件内容"""
    if not os.path.isfile(path):
        print(f"错误：文件不存在：{path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        print("错误：文件内容为空", file=sys.stderr)
        sys.exit(1)
    return raw


def print_result(result: dict, target: str):
    data = result.get("data", {})
    agent_id = data.get("agent_id", "")
    revision = data.get("revision", "")
    print(f"✅ {TARGET_DESC[target]} 成功")
    if agent_id:
        print(f"   Agent ID : {agent_id}")
    if revision:
        print(f"   版本号   : {revision}")
    if target == "NEW_AGENT" and agent_id:
        print(f"   查看链接 : {BASE_ORIGIN}/agent/detail/{agent_id}")


def main():
    parser = argparse.ArgumentParser(
        description="导入/修改/发布 Knot 智能体配置",
        formatter_class=argparse.RawDescriptionHelpFormatter,
epilog="""
target 说明：
  NEW_AGENT    从文件创建全新 Agent（--file 必填）
  NEW_DRAFT    从文件覆盖 Agent 草稿（--file、--agent_id、--agent_latest_revision 必填）
  NEW_VERSION  从文件发布新正式版本（--file、--agent_id、--agent_latest_revision 必填，高危）

--agent_latest_revision 说明：
  必填。传入导出时记录的 agent_latest_revision 值，服务端校验当前最新正式版本号是否一致。
  若不一致（说明本地修改期间有人发布了新版本），脚本以退出码 3 退出，并从错误响应中打印
  当前最新 agent_latest_revision，供后续决策使用：
    - 强行覆盖：使用错误信息中打印的 agent_latest_revision 重新执行导入命令
    - 重新拉取：改用 --content LATEST 重新导出，导出时会打印新的 agent_latest_revision

退出码：
  0  成功
  1  参数错误 / API 失败
  3  版本冲突（本地修改期间有人发布了新版本）

示例：
  python import_agent.py --target NEW_AGENT --file /path/to/workspace/<agent_id>_draft.md
  python import_agent.py --target NEW_DRAFT --file /path/to/workspace/<agent_id>_draft.md --agent_id <id> --agent_latest_revision 5
  python import_agent.py --target NEW_VERSION --file /path/to/workspace/<agent_id>_draft.md --agent_id <id> --agent_latest_revision 5
        """,
    )
    parser.add_argument(
        "--target",
        required=True,
        choices=list(TARGET_DESC.keys()),
        help="操作类型：NEW_AGENT / NEW_DRAFT / NEW_VERSION",
    )
    parser.add_argument(
        "--file",
        required=True,
        help="Agent 定义文件路径（Markdown 格式）",
    )
    parser.add_argument(
        "--agent_id",
        default="",
        help="目标 Agent ID（NEW_DRAFT / NEW_VERSION 时必填）",
    )
    parser.add_argument(
        "--agent_latest_revision",
        type=int,
        default=0,
        help="导出时记录的 agent_latest_revision，NEW_DRAFT / NEW_VERSION 时必填，用于检测并发修改冲突。",
    )
    add_scene_argument(parser)

    args = parser.parse_args()
    target = args.target

    if target in NEED_AGENT_ID and not args.agent_latest_revision:
        parser.error(f"--agent_latest_revision 在 target={target} 时为必填项，请传入导出时记录的版本号")

    scene = args.scene
    agent_id = args.agent_id.strip()
    if target in NEED_AGENT_ID and not agent_id:
        if scene == "taihu-oauth":
            parser.error("太湖 OAuth 场景无法识别当前对话 Agent，必须显式指定 --agent_id")
        jwt_token, _ = get_knot_env()
        agent_id = parse_current_agent_id(jwt_token)

    content_str = load_file_content(args.file.strip())
    result = do_import(
        scene,
        content_str,
        target,
        agent_id,
        agent_latest_revision=args.agent_latest_revision,
    )
    if _is_conflict(result):
        _print_conflict(result)
        sys.exit(3)
    print_result(result, target)


if __name__ == "__main__":
    main()
