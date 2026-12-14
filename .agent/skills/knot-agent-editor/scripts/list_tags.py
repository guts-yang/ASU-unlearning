#!/usr/bin/env python3
"""查询 Knot 平台上所有可用的 Agent 标签列表。"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import BASE_URL, add_scene_argument, api_post

def main():
    parser = argparse.ArgumentParser(description="列出可用标签")
    add_scene_argument(parser)
    args = parser.parse_args()
    scene = args.scene

    data = api_post(scene, f"{BASE_URL}/openapi/v1/agents/list_tags", {})
    tags = data.get("data", [])
    if not tags:
        print("暂无可用标签")
        return

    print(f"{'ID':<30}  {'tag_name':<30}  display_name")
    print("-" * 80)
    for tag in tags:
        print(f"{tag.get('id', ''):<30}  {tag.get('tag_name', ''):<30}  {tag.get('display_name', '')}")


if __name__ == "__main__":
    main()
