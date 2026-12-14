#!/usr/bin/env python3
"""查看指定 Agent 可用的大模型列表。详细参数与示例见 --help。"""
import sys
import os
import json
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from common import BASE_URL, add_scene_argument, api_post


def main():
    parser = argparse.ArgumentParser(
        description="查看指定 Agent 可用的大模型列表",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python list_models.py
  python list_models.py --agent_id <agent_id>
        """,
    )
    parser.add_argument("--agent_id", default="", help="目标 Agent ID（可选，不传则查询创建场景下允许使用的模型）")
    add_scene_argument(parser)
    args = parser.parse_args()
    scene = args.scene

    agent_id = args.agent_id.strip()

    result = api_post(
        scene,
        f"{BASE_URL}/openapi/v1/agents/list_available_llm_model",
        {"agent_id": agent_id},
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
