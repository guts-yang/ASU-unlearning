#!/usr/bin/env python3
"""查询 Agent 列表。详细参数与示例见 --help。"""
import sys
import os
import json
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from common import BASE_URL, add_scene_argument, api_post


def main():
    parser = argparse.ArgumentParser(
        description="查询 Agent 列表",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 查询名下有管理权限的 Agent（默认范围，用于查找待编辑的 Agent）
  python list_agents.py
  python list_agents.py --keyword 客服
  python list_agents.py --agent_id <agent_id>

  # 查询名下有执行权限的 Agent（用于查找可用的子智能体）
  python list_agents.py --scope EXECUTE
  python list_agents.py --scope EXECUTE --keyword 助手
        """,
    )
    parser.add_argument(
        "--scope",
        default="MANAGE",
        choices=["MANAGE", "EXECUTE"],
        help="查询范围（默认：MANAGE）：MANAGE=有管理权限的（用于查找待编辑的 Agent），EXECUTE=有执行权限的（用于查找可用的子智能体）",
    )
    parser.add_argument("--agent_id", default="", help="按 agent_id 精确查询")
    parser.add_argument("--keyword", default="", help="按名称/描述关键字过滤")
    add_scene_argument(parser)
    args = parser.parse_args()
    scene = args.scene

    payload = {"scope": args.scope}
    agent_id = args.agent_id.strip()
    keyword = args.keyword.strip()
    if agent_id:
        payload["agent_id"] = agent_id
    if keyword:
        payload["keyword"] = keyword

    result = api_post(
        scene,
        f"{BASE_URL}/openapi/v1/agents/list",
        payload,
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
