#!/usr/bin/env python3
"""准备太湖 OAuth 认证 CLI，不执行登录或 Agent 业务操作。"""
import os
import stat
import sys

sys.path.insert(0, os.path.dirname(__file__))

from common import ensure_taihu_oauth_cli


def main() -> None:
    cli_path = ensure_taihu_oauth_cli()
    if not os.path.isfile(cli_path):
        print(f"错误：太湖 OAuth CLI 准备失败，文件不存在：{cli_path}", file=sys.stderr)
        sys.exit(1)
    if os.path.getsize(cli_path) == 0:
        print(f"错误：太湖 OAuth CLI 文件为空：{cli_path}", file=sys.stderr)
        sys.exit(1)
    if os.name != "nt" and not os.access(cli_path, os.X_OK):
        mode = os.stat(cli_path).st_mode
        os.chmod(cli_path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    if os.name != "nt" and not os.access(cli_path, os.X_OK):
        print(f"错误：太湖 OAuth CLI 不可执行：{cli_path}", file=sys.stderr)
        sys.exit(1)
    print(f"✅ 太湖 OAuth CLI 已准备：{cli_path}")


if __name__ == "__main__":
    main()
