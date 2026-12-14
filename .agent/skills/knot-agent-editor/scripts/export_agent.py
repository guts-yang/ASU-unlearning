#!/usr/bin/env python3
"""导出智能体配置文件（Markdown）。详细参数与示例见 --help。"""
import sys
import os
import json
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from common import (
    BASE_URL,
    add_scene_argument,
    api_get,
    get_knot_env,
    parse_current_agent_id,
)

METADATA_HEADER = "X-Knot-Agent-Export-Metadata"


def export_agent(scene: str, agent_id: str, content: str, revision: int):
    """调用 export 接口，返回 (Markdown 字符串, MetaData dict) 元组。

    MetaData 结构（来自响应 Header X-Knot-Agent-Export-Metadata）：
        {
            "agent_latest_revision": <uint32>,  # Agent 最新正式版本号
            "agent_draft_revision":  <uint32>,  # 草稿基于的正式版本号（仅 DRAFT 时有意义）
        }
    """
    params = {"agent_id": agent_id, "content": content}
    if revision:
        params["revision"] = revision
    text, resp_headers = api_get(
        scene,
        f"{BASE_URL}/openapi/v1/agents/export",
        params,
        timeout=30,
    )

    metadata = {}
    raw_meta = resp_headers.get(METADATA_HEADER, "")
    if raw_meta:
        try:
            metadata = json.loads(raw_meta)
        except json.JSONDecodeError:
            print(f"警告：无法解析响应 Header {METADATA_HEADER}：{raw_meta!r}", file=sys.stderr)

    return text, metadata


def main():
    parser = argparse.ArgumentParser(
        description="导出 Knot 智能体配置文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
content 选项说明：
  LATEST     导出正式版本
  DRAFT      导出草稿
  SPECIFIED  导出指定版本，需配合 --revision 使用

示例：
  python export_agent.py --content DRAFT
  python export_agent.py --agent_id 877c45a6f2f542e0b3dadb089f6ef532 --content SPECIFIED --revision 5
  python export_agent.py --content DRAFT --output /path/to/workspace/<agent_id>_draft.md

退出码：
  0  成功
  1  参数错误 / API 失败
  2  草稿已过期（agent_draft_revision != agent_latest_revision），需由调用方决策后重新调用
        """,
    )
    parser.add_argument(
        "--agent_id",
        default="",
        help="目标 Agent ID（可选，不传则使用当前对话的 agent_id）",
    )
    parser.add_argument(
        "--content",
        choices=["LATEST", "DRAFT", "SPECIFIED"],
        required=True,
        help="导出内容类型（必填）：LATEST（正式版本）、DRAFT（草稿）、SPECIFIED（指定版本）",
    )
    parser.add_argument(
        "--revision",
        type=int,
        default=0,
        help="版本号，仅在 --content SPECIFIED 时有效",
    )
    parser.add_argument(
        "--output",
        default="",
        help="输出文件路径（可选），不指定则打印到标准输出",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="跳过过期草稿检查，强制导出（用于用户明确选择继续使用过期草稿的场景）",
    )
    add_scene_argument(parser)

    args = parser.parse_args()

    if args.content == "SPECIFIED" and not args.revision:
        print("错误：--content SPECIFIED 时必须指定 --revision <版本号>", file=sys.stderr)
        sys.exit(1)
    if args.content != "SPECIFIED" and args.revision:
        print("警告：--revision 仅在 --content SPECIFIED 时有效，当前将被忽略", file=sys.stderr)

    scene = args.scene
    agent_id = args.agent_id.strip()
    if not agent_id:
        if scene == "taihu-oauth":
            parser.error("太湖 OAuth 场景无法识别当前对话 Agent，必须显式指定 --agent_id")
        jwt_token, _ = get_knot_env()
        agent_id = parse_current_agent_id(jwt_token)

    content_str, metadata = export_agent(
        scene=scene,
        agent_id=agent_id,
        content=args.content,
        revision=args.revision,
    )

    # ── 版本元数据输出 ──────────────────────────────────────────────────────
    latest_rev = metadata.get("agent_latest_revision")
    draft_rev = metadata.get("agent_draft_revision")

    if latest_rev is not None:
        print(f"ℹ️  agent_latest_revision: {latest_rev}", file=sys.stderr)
    if args.content == "DRAFT" and draft_rev is not None:
        print(f"ℹ️  agent_draft_revision: {draft_rev}", file=sys.stderr)

    # ── 过期草稿检测 ────────────────────────────────────────────────────────
    if args.content == "DRAFT" and latest_rev is not None and draft_rev is not None:
        if int(draft_rev) != int(latest_rev):
            print(
                f"⚠️  草稿已过期：草稿基于 v{draft_rev}，当前最新正式版本为 v{latest_rev}",
                file=sys.stderr,
            )
            if not args.force:
                sys.exit(2)

    # ── 写出结果 ────────────────────────────────────────────────────────────
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(content_str)
        print(f"✅ 导出成功，已保存到：{args.output}", file=sys.stderr)
    else:
        print(content_str)


if __name__ == "__main__":
    main()
