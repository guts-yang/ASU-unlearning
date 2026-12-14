"""
列出当前用户可用的 MCP Server 列表
用于编辑 Agent 定义文件的 mcps 字段前，查出合法的 MCP ID 及 server 配置
"""
import sys
import json
import argparse
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import add_scene_argument, api_post, BASE_URL


def main():
    parser = argparse.ArgumentParser(description="列出可用 MCP Server")
    parser.add_argument("--ids", nargs="*", default=[], help="按 ID 精确过滤（可多个）")
    parser.add_argument("--keyword", default="", help="按名称/描述关键字过滤")
    add_scene_argument(parser)
    args = parser.parse_args()
    scene = args.scene

    payload = {}
    if args.ids:
        payload["ids"] = args.ids
    if args.keyword:
        payload["keyword"] = args.keyword

    data = api_post(scene, f"{BASE_URL}/openapi/v1/agents/list_mcps", payload)
    items = data.get("data", [])

    if not items:
        print("（无可用 MCP Server）")
        return

    col_w = [4, 30, 30, 40]
    header = f"{'ID':<{col_w[0]}}  {'name':<{col_w[1]}}  {'display_name':<{col_w[2]}}  {'desc':<{col_w[3]}}"
    print(header)
    print("-" * len(header))
    for item in items:
        print(
            f"{item.get('id', ''):<{col_w[0]}}  "
            f"{item.get('name', ''):<{col_w[1]}}  "
            f"{item.get('display_name', ''):<{col_w[2]}}  "
            f"{item.get('desc', ''):<{col_w[3]}}"
        )
        if item.get("server"):
            print(f"  server: {json.dumps(item['server'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
