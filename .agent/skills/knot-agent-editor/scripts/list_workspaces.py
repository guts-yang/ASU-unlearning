"""
列出当前用户可用的工作区列表
用于编辑 Agent 定义文件的 workspace 相关字段前，查出合法的工作区 ID
"""
import sys
import argparse
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import add_scene_argument, api_post, BASE_URL


def main():
    parser = argparse.ArgumentParser(description="列出可用工作区")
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

    data = api_post(scene, f"{BASE_URL}/openapi/v1/agents/list_workspaces", payload)
    items = data.get("data", [])

    if not items:
        print("（无可用工作区）")
        return

    col_w = [36, 24, 30, 20, 30, 8, 6]
    header = (
        f"{'ID':<{col_w[0]}}  "
        f"{'name':<{col_w[1]}}  "
        f"{'path':<{col_w[2]}}  "
        f"{'host':<{col_w[3]}}  "
        f"{'desc':<{col_w[4]}}  "
        f"{'os':<{col_w[5]}}  "
        f"{'enable':<{col_w[6]}}"
    )
    print(header)
    print("-" * len(header))
    for item in items:
        print(
            f"{item.get('id', ''):<{col_w[0]}}  "
            f"{item.get('name', ''):<{col_w[1]}}  "
            f"{item.get('path', ''):<{col_w[2]}}  "
            f"{item.get('host', ''):<{col_w[3]}}  "
            f"{item.get('desc', ''):<{col_w[4]}}  "
            f"{item.get('os', ''):<{col_w[5]}}  "
            f"{str(item.get('enable', '')):<{col_w[6]}}"
        )


if __name__ == "__main__":
    main()
