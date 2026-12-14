"""Knot Agent 认证、HTTP 与太湖 OAuth CLI 共用函数。"""
import argparse
import base64
import json
import os
import platform
import stat
import subprocess
import sys
from typing import Any

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_ORIGIN = "https://knot.woa.com"
BASE_URL = f"{BASE_ORIGIN}/apigw"
SKILL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TAIHU_OAUTH_WORKFLOW = os.path.join(SKILL_DIR, "references", "taihu-oauth-guide.md")
CLI_DIR = os.path.join(SKILL_DIR, "cli")
CLI_NAME = "knot-agent-editor.exe" if os.name == "nt" else "knot-agent-editor"
CLI_PATH = os.path.join(CLI_DIR, CLI_NAME)
SCENES = ("knot-token", "taihu-oauth")
CLI_DOWNLOAD_PREFIX = "https://mirrors.tencent.com/repository/generic/tai/knot/knot-agent-editor/1650970825035/knot-agent-editor-"
CLI_DOWNLOAD_SUFFIXES = {
    ("linux", "amd64"): "linux-amd64",
    ("windows", "amd64"): "windows-amd64.exe",
    ("darwin", "amd64"): "darwin-amd64",
    ("darwin", "arm64"): "darwin-arm64",
}
_CACHED_KNOT_USER_TOKEN = ""


class KnotAuthError(RuntimeError):
    """Knot Token 环境或换取用户 Token 失败。"""


def get_knot_env() -> tuple[str, str]:
    """读取 Knot 对话环境变量；缺失时抛出可由场景判断捕获的异常。"""
    jwt_token = os.environ.get("KNOT_JWT_TOKEN", "").strip()
    username = os.environ.get("KNOT_USERNAME", "").strip()
    missing = []
    if not jwt_token:
        missing.append("KNOT_JWT_TOKEN")
    if not username:
        missing.append("KNOT_USERNAME")
    if missing:
        raise KnotAuthError(f"环境变量 {', '.join(missing)} 未设置")
    return jwt_token, username


def get_knot_user_token() -> str:
    """调用 get_knot_env()，再通过 JWT 换取 Knot 用户 Token。"""
    global _CACHED_KNOT_USER_TOKEN
    if _CACHED_KNOT_USER_TOKEN:
        return _CACHED_KNOT_USER_TOKEN
    jwt_token, username = get_knot_env()
    try:
        resp = requests.post(
            f"{BASE_URL}/api/v1/mcpport/get_config",
            headers={"X-Username": username, "Content-Type": "application/json"},
            json={"jwt_token": jwt_token, "for_knot_api_token": True},
            verify=False,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError) as exc:
        raise KnotAuthError(f"获取 Knot 用户 Token 失败：{exc}") from exc
    if not isinstance(data, dict):
        raise KnotAuthError(f"获取 Knot 用户 Token 失败：响应格式无效（{type(data).__name__}）")
    if "code" in data and data.get("code") != 0:
        raise KnotAuthError(f"获取 Knot 用户 Token 失败：{data.get('msg')}")
    try:
        token = data["data"]["knot_api_token"]
    except (KeyError, TypeError) as exc:
        raise KnotAuthError(f"获取 Knot 用户 Token 失败：响应缺少 knot_api_token（{exc}）") from exc
    if not token:
        raise KnotAuthError("获取 Knot 用户 Token 失败：knot_api_token 为空")
    _CACHED_KNOT_USER_TOKEN = token
    return token


def get_auth_headers() -> dict[str, str]:
    """获取 Knot Token 场景请求头。"""
    return {"x-knot-api-token": get_knot_user_token(), "Content-Type": "application/json"}


def add_scene_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scene",
        choices=SCENES,
        default="knot-token",
        help="认证场景：knot-token（默认）/ taihu-oauth",
    )


def _platform_key() -> tuple[str, str]:
    system = platform.system().lower()
    machine = platform.machine().lower()
    arch = "amd64" if machine in ("x86_64", "amd64") else "arm64" if machine in ("arm64", "aarch64") else machine
    return system, arch


def ensure_taihu_oauth_cli() -> str:
    """确保当前平台对应的太湖 OAuth CLI 文件存在。"""
    if os.path.isfile(CLI_PATH):
        return CLI_PATH
    key = _platform_key()
    download_suffix = CLI_DOWNLOAD_SUFFIXES.get(key)
    if not download_suffix:
        print(f"错误：太湖 OAuth CLI 暂不支持当前环境：{key[0]}/{key[1]}", file=sys.stderr)
        print(f"请阅读：{TAIHU_OAUTH_WORKFLOW}", file=sys.stderr)
        sys.exit(1)
    download_url = f"{CLI_DOWNLOAD_PREFIX}{download_suffix}"
    os.makedirs(CLI_DIR, exist_ok=True)
    temp_path = f"{CLI_PATH}.download"
    try:
        with requests.get(download_url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(temp_path, "wb") as output:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        os.replace(temp_path, CLI_PATH)
        if os.name != "nt":
            os.chmod(CLI_PATH, os.stat(CLI_PATH).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except (OSError, requests.RequestException) as exc:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        print(f"错误：下载太湖 OAuth CLI 失败：{exc}", file=sys.stderr)
        print(f"请阅读：{TAIHU_OAUTH_WORKFLOW}", file=sys.stderr)
        sys.exit(1)
    return CLI_PATH


def run_cli(
    command: str,
    cli_args: list[str],
    expect_json: bool = True,
    check_code: bool = True,
) -> Any:
    """执行太湖 OAuth CLI；JSON 命令可选择是否立即校验业务 code。"""
    cli_path = ensure_taihu_oauth_cli()
    proc = subprocess.run(
        [cli_path, command, *cli_args], capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "无错误详情"
        print(f"错误：CLI {command} 执行失败（退出码 {proc.returncode}）：{detail}", file=sys.stderr)
        sys.exit(1)
    raw = proc.stdout
    if not expect_json:
        return raw
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        detail = raw.strip() or proc.stderr.strip() or "无原始输出"
        print(f"错误：CLI {command} 返回的不是合法 JSON：{exc}；原始输出：{detail}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(result, dict):
        print(f"错误：CLI {command} 返回格式无效：预期 JSON 对象", file=sys.stderr)
        sys.exit(1)
    if check_code and "code" in result and result.get("code") != 0:
        print(f"错误：CLI {command} 请求失败：{result.get('msg')}", file=sys.stderr)
        sys.exit(1)
    return result


def _extract_cli_list(result: dict) -> tuple[list[dict], dict]:
    data = result.get("data", {})
    if isinstance(data, list):
        return data, {}
    if not isinstance(data, dict):
        return [], {}
    if isinstance(data.get("list"), list):
        return data["list"], data
    if isinstance(data.get("models"), list):
        return data["models"], data
    if isinstance(data.get("versions"), list):
        return data["versions"], data
    return [], data


def _run_cli_list_all(command: str, request: dict) -> tuple[list[dict], dict]:
    """使用 --args JSON 分页拉取 CLI 列表，避免不同命令的参数类型差异。"""
    page = 1
    page_size = 100
    all_items: list[dict] = []
    first_container: dict = {}
    seen_pages: set[str] = set()
    while True:
        cli_request = dict(request)
        cli_request.update({"page": page, "page_size": page_size})
        result = run_cli(command, ["--args", json.dumps(cli_request, ensure_ascii=False)])
        items, container = _extract_cli_list(result)
        signature = json.dumps(items, ensure_ascii=False, sort_keys=True)
        if signature in seen_pages:
            print(f"警告：CLI {command} 未正确应用分页，结果可能不完整", file=sys.stderr)
            break
        seen_pages.add(signature)
        if page == 1:
            first_container = dict(container)
        all_items.extend(items)
        total = container.get("total")
        if not isinstance(total, int) or len(all_items) >= total or not items:
            break
        page += 1
    first_container.update({"page": 1, "page_size": page_size, "total": len(all_items)})
    return all_items, first_container


def _matches(item: dict, payload: dict) -> bool:
    ids = {str(value) for value in payload.get("ids", [])}
    agent_id = str(payload.get("agent_id", "")).strip()
    item_id = str(item.get("id", item.get("workspace_id", "")))
    if ids and item_id not in ids:
        return False
    if agent_id and item_id != agent_id:
        return False
    keyword = str(payload.get("keyword", "")).strip().lower()
    if keyword:
        text = " ".join(str(value) for value in item.values()).lower()
        if keyword not in text:
            return False
    return True


def _parse_json_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _normalize_cli_item(command: str, item: dict) -> dict:
    if command == "list-rules":
        return {"id": item.get("id", ""), "name": item.get("rule_name", item.get("name", "")), "display_name": item.get("name", ""), "desc": item.get("description", "")}
    if command == "list-skills":
        return {"id": item.get("id", ""), "name": item.get("skill_name", item.get("name", "")), "display_name": item.get("name", ""), "desc": item.get("description", "")}
    if command == "list-mcps":
        return {"id": item.get("id", ""), "name": item.get("server_name", item.get("name", "")), "display_name": item.get("name", ""), "desc": item.get("description", ""), "server": _parse_json_value(item.get("config", ""))}
    if command == "list-plugins":
        return {"id": item.get("id", ""), "name": item.get("plugin_name", item.get("name", "")), "display_name": item.get("name", ""), "desc": item.get("description", "")}
    if command == "list-knowledge-bases":
        return {"id": item.get("id", ""), "name": item.get("name", ""), "display_name": item.get("name", ""), "desc": item.get("description", "")}
    if command == "list-workspaces":
        return {"id": item.get("workspace_id", ""), "name": item.get("name", ""), "path": item.get("workspace", ""), "host": item.get("host", ""), "desc": item.get("description", ""), "os": item.get("os", ""), "enable": item.get("enabled", "")}
    return item


CLI_ENDPOINTS = {
    "/agents/list": "list-agents",
    "/agents/list_available_llm_model": "list-models",
    "/agents/list_tags": "list-tags",
    "/agents/list_knowledge_bases": "list-knowledge-bases",
    "/agents/list_rules": "list-rules",
    "/agents/list_skills": "list-skills",
    "/agents/list_mcps": "list-mcps",
    "/agents/list_plugins": "list-plugins",
    "/agents/list_workspaces": "list-workspaces",
}


def api_post(scene: str, url: str, payload: dict) -> dict:
    """按场景执行 POST 或对应 CLI，并统一为现有脚本期望的响应。"""
    if scene == "knot-token":
        resp = requests.post(url, headers=get_auth_headers(), json=payload, verify=False, timeout=15)
        if not resp.ok:
            try:
                msg = resp.json().get("msg") or resp.text
            except Exception:
                msg = resp.text
            print(f"错误：API 请求失败（HTTP {resp.status_code}）：{msg}", file=sys.stderr)
            sys.exit(1)
        data = resp.json()
        if "code" in data and data.get("code") != 0:
            print(f"错误：API 请求失败（{url}）：{data.get('msg')}", file=sys.stderr)
            sys.exit(1)
        return data
    command = next((value for suffix, value in CLI_ENDPOINTS.items() if url.endswith(suffix)), "")
    if not command:
        print(f"错误：太湖 OAuth 场景没有对应 CLI 命令：{url}", file=sys.stderr)
        sys.exit(1)
    if command == "list-models":
        cli_args = []
        if payload.get("agent_id"):
            cli_args.extend(["--agent_id", str(payload["agent_id"])])
        result = run_cli(command, cli_args)
        items, container = _extract_cli_list(result)
    else:
        cli_request = {}
        if command == "list-agents" and payload.get("scope") == "MANAGE":
            cli_request["scope"] = "managed"
        if command != "list-agents" and payload.get("keyword"):
            cli_request["keyword"] = str(payload["keyword"])
        items, container = _run_cli_list_all(command, cli_request)
    filter_payload = payload if command == "list-agents" else {
        "ids": payload.get("ids", []),
        "keyword": payload.get("keyword", ""),
    }
    filtered = [
        _normalize_cli_item(command, item)
        for item in items
        if _matches(item, filter_payload)
    ]
    if command == "list-agents":
        data = dict(container)
        data.update({"scope": payload.get("scope"), "list": filtered, "total": len(filtered)})
        return {"code": 0, "msg": "ok", "data": data}
    if command == "list-models":
        data = dict(container)
        data["models"] = filtered
        return {"code": 0, "msg": "ok", "data": data}
    return {"code": 0, "msg": "ok", "data": filtered}


def api_get(scene: str, url: str, params: dict, timeout: int = 15):
    """按场景导出 Agent；OAuth 组合 export-agent 与 list-versions 元数据。"""
    if scene == "knot-token":
        resp = requests.get(url, headers=get_auth_headers(), params=params, verify=False, timeout=timeout)
        resp.raise_for_status()
        return resp.text, resp.headers
    cli_args = ["--agent_id", str(params["agent_id"]), "--content", str(params["content"]).lower()]
    if params.get("revision"):
        cli_args.extend(["--revision", str(params["revision"])])
    text = run_cli("export-agent", cli_args, expect_json=False)
    version_items, _ = _run_cli_list_all(
        "list-versions",
        {"server_id": str(params["agent_id"])},
    )
    latest = max((int(item["revision"]) for item in version_items if item.get("revision") is not None), default=0)
    metadata = {"agent_latest_revision": latest}
    if str(params["content"]).upper() == "DRAFT":
        print("警告：太湖 OAuth CLI 不提供 agent_draft_revision，已跳过草稿过期检查", file=sys.stderr)
    return text, {"X-Knot-Agent-Export-Metadata": json.dumps(metadata)}


def parse_current_agent_id(jwt_token: str) -> str:
    parts = jwt_token.split(".")
    if len(parts) < 2:
        print("错误：JWT token 格式无效", file=sys.stderr)
        sys.exit(1)
    padded = parts[1] + ("=" * ((4 - len(parts[1]) % 4) % 4))
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded))
    except Exception as exc:
        print(f"错误：解析 JWT payload 失败：{exc}", file=sys.stderr)
        sys.exit(1)
    agent_id = payload.get("agent_id")
    if not agent_id:
        print("错误：JWT payload 中未找到 agent_id 字段", file=sys.stderr)
        sys.exit(1)
    return agent_id
