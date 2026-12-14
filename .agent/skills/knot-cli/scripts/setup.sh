#!/usr/bin/env bash
# Knot CLI 安装助手（Linux / macOS）。
#
# 用法：
#   setup.sh start [--env test]   发起网页授权并打印授权链接，随后立即退出
#   setup.sh wait                 等待用户在网页确认后自动安装，可重复执行
#
# 环境：默认连接正式环境（knot.woa.com）。仅当用户明确要求使用测试环境时，才加 --env test
# （连接 test.knot.woa.com）。wait 会自动沿用 start 时的环境，无需再指定。
#
# 退出码：
#   0   knot-cli 已安装可用
#   10  用户尚未确认，稍后可再次执行 wait
#   11  授权已过期或被拒绝，需要重新执行 start
#   1   其他失败（网络、安装失败等）
#   2   参数错误
#
# 环境变量（一般无需设置）：
#   KNOT_ENV                 prod（默认）或 test，等价于 --env，命令行参数优先
#   KNOT_SETUP_BASE_URL      直接指定授权服务地址，优先级高于 KNOT_ENV 和 --env
#   KNOT_SETUP_WAIT_SECONDS  单次 wait 最长等待秒数，默认 100

set -u

PROD_BASE_URL="https://knot.woa.com/apigw/api/v1/knot-cli/setup"
TEST_BASE_URL="https://test.knot.woa.com/apigw/api/v1/knot-cli/setup"
ENV_NAME="${KNOT_ENV:-prod}"
BASE_URL=""
WAIT_SECONDS="${KNOT_SETUP_WAIT_SECONDS:-100}"
POLL_SLEEP=3

STATE_DIR="${HOME}/.knot-cli-setup"
PENDING_FILE="${STATE_DIR}/pending.json"
LOCK_DIR="${STATE_DIR}/lock"

EXIT_FAIL=1
EXIT_RETRY=10
EXIT_RESTART=11

HTTP_CODE=0
BIZ_CODE=-1
BODY=""
P_DEVICE=""
P_REQUEST=""
P_URL=""
P_EXPIRES=0
P_BASE=""

die() {
  echo "$1" >&2
  exit "${EXIT_FAIL}"
}

# 根据环境确定授权服务地址：KNOT_SETUP_BASE_URL > test > prod（默认）。
resolve_base_url() {
  ENV_NAME=$(printf '%s' "${ENV_NAME}" | tr 'A-Z' 'a-z')
  if [ -n "${KNOT_SETUP_BASE_URL:-}" ]; then
    BASE_URL="${KNOT_SETUP_BASE_URL}"
    return 0
  fi
  case "${ENV_NAME}" in
    prod | "") BASE_URL="${PROD_BASE_URL}" ;;
    test) BASE_URL="${TEST_BASE_URL}" ;;
    *)
      echo "不支持的环境：${ENV_NAME}（可选 prod 或 test）" >&2
      return 1
      ;;
  esac
}

# 从 JSON 文本里取字符串 / 数字字段（字段值不含引号，满足本接口返回）；服务端会把 & 转义成 \u0026，这里还原。
json_str() {
  printf '%s' "$2" | sed -n 's/.*"'"$1"'"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n1 | sed 's/\\u0026/\&/g'
}

json_num() {
  printf '%s' "$2" | sed -n 's/.*"'"$1"'"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' | head -n1
}

fmt_clock() {
  date -d "@$1" +%H:%M 2>/dev/null || date -r "$1" +%H:%M 2>/dev/null
}

# POST JSON 到授权服务，请求体走标准输入，避免 device_code 出现在进程列表中。
# 服务端的业务结果放在响应体的 code 字段（0 成功，429 过于频繁，400 参数无效），HTTP 非 200 表示服务异常。
api_post() {
  local out
  BIZ_CODE=-1
  if ! out=$(printf '%s' "$2" | curl -sS --max-time 15 -X POST \
    -H 'Content-Type: application/json' --data-binary @- \
    -w '\n%{http_code}' "${BASE_URL}$1" 2>/dev/null); then
    HTTP_CODE=0
    BODY=""
    return 1
  fi
  HTTP_CODE="${out##*$'\n'}"
  BODY="${out%$'\n'*}"
  BIZ_CODE=$(json_num code "${BODY}")
  BIZ_CODE="${BIZ_CODE:--1}"
}

find_knot_cli() {
  local p
  if p=$(command -v knot-cli 2>/dev/null) && [ -n "${p}" ]; then
    echo "${p}"
    return 0
  fi
  for p in "${HOME}/background_agent_cli/bin/knot-cli" "${HOME}/.local/bin/knot-cli"; do
    if [ -x "${p}" ]; then
      echo "${p}"
      return 0
    fi
  done
  return 1
}

# 已安装且能正常运行时打印信息并返回 0。
report_installed() {
  local bin ver
  bin=$(find_knot_cli) || return 1
  ver=$("${bin}" --version 2>/dev/null | head -n1) || return 1
  [ -n "${ver}" ] || return 1
  echo "knot-cli 已安装：${bin}（${ver}）"
  if ! command -v knot-cli >/dev/null 2>&1; then
    echo "提示：当前终端暂时找不到 knot-cli，请先执行 export PATH=\"$(dirname "${bin}"):\${PATH}\"，或直接使用完整路径 ${bin}"
  fi
}

detect_os() {
  case "$(uname -s)" in
    Linux) echo linux ;;
    Darwin) echo darwin ;;
    *) return 1 ;;
  esac
}

prepare_state_dir() {
  mkdir -p "${STATE_DIR}" && chmod 700 "${STATE_DIR}" || die "无法创建目录 ${STATE_DIR}"
}

# 目录锁（macOS 没有 flock）：锁持有进程已退出则视为过期锁。
acquire_lock() {
  local tries=0 pid
  while ! mkdir "${LOCK_DIR}" 2>/dev/null; do
    pid=$(cat "${LOCK_DIR}/pid" 2>/dev/null)
    if [ -n "${pid}" ] && ! kill -0 "${pid}" 2>/dev/null; then
      rm -rf "${LOCK_DIR}"
      continue
    fi
    tries=$((tries + 1))
    [ "${tries}" -ge 10 ] && die "另一个安装任务正在进行，请稍后再试"
    sleep 1
  done
  echo $$ >"${LOCK_DIR}/pid"
  trap 'rm -rf "${LOCK_DIR}"' EXIT
}

# 读取本地缓存的授权请求，存在且未过期返回 0；过期或损坏则清理并返回 1。
load_pending() {
  local raw
  [ -f "${PENDING_FILE}" ] || return 1
  raw=$(cat "${PENDING_FILE}" 2>/dev/null)
  P_DEVICE=$(json_str device_code "${raw}")
  P_REQUEST=$(json_str request_id "${raw}")
  P_URL=$(json_str verify_url "${raw}")
  P_EXPIRES=$(json_num expires_at "${raw}")
  P_BASE=$(json_str base_url "${raw}")
  if [ -z "${P_DEVICE}" ] || [ -z "${P_URL}" ] || [ -z "${P_EXPIRES}" ] || [ "${P_EXPIRES}" -le "$(date +%s)" ]; then
    rm -f "${PENDING_FILE}"
    return 1
  fi
}

save_pending() {
  (
    umask 077
    printf '{"device_code":"%s","request_id":"%s","verify_url":"%s","base_url":"%s","os":"%s","expires_at":%s}\n' \
      "${P_DEVICE}" "${P_REQUEST}" "${P_URL}" "${BASE_URL}" "$1" "${P_EXPIRES}" >"${PENDING_FILE}"
  )
  chmod 600 "${PENDING_FILE}"
}

print_auth_link() {
  local remain=$((P_EXPIRES - $(date +%s)))
  echo "【授权链接】${P_URL}"
  echo "【有效期】仅 5 分钟内有效，有效期至 $(fmt_clock "${P_EXPIRES}")（剩余约 ${remain} 秒）"
  echo "请让用户立即在浏览器打开链接并点击「确认安装」，确认后回复「已确认」。"
}

register() {
  local name expires_in
  name=$(hostname 2>/dev/null | tr -cd 'A-Za-z0-9._-' | cut -c1-60)
  if ! api_post /register "{\"os\":\"$1\",\"device_name\":\"${name}\"}"; then
    echo "无法连接 Knot 服务，请检查网络后重试" >&2
    return 1
  fi
  case "${HTTP_CODE}:${BIZ_CODE}" in
    200:0) ;;
    200:429)
      echo "请求过于频繁，请 1 分钟后再试" >&2
      return 1
      ;;
    *)
      echo "发起授权失败（HTTP ${HTTP_CODE}，code ${BIZ_CODE}）" >&2
      return 1
      ;;
  esac
  P_DEVICE=$(json_str device_code "${BODY}")
  P_REQUEST=$(json_str request_id "${BODY}")
  P_URL=$(json_str verify_url "${BODY}")
  expires_in=$(json_num expires_in "${BODY}")
  if [ -z "${P_DEVICE}" ] || [ -z "${P_URL}" ] || [ -z "${expires_in}" ]; then
    echo "授权服务返回内容异常，请稍后重试" >&2
    return 1
  fi
  P_EXPIRES=$(($(date +%s) + expires_in))
  save_pending "$1"
}

cmd_start() {
  local os
  report_installed && return 0
  os=$(detect_os) || die "当前系统不支持本脚本（Windows 请使用 setup.ps1）"
  prepare_state_dir
  acquire_lock
  if load_pending && [ "${P_BASE}" = "${BASE_URL}" ]; then
    echo "检测到尚未完成的授权请求，沿用同一个链接。"
  else
    register "${os}" || return "${EXIT_FAIL}"
  fi
  [ "${BASE_URL}" = "${TEST_BASE_URL}" ] && echo "【环境】测试环境（test.knot.woa.com）"
  print_auth_link
}

# 一次性命令只能取一次，无论安装成败都清理缓存；失败需要重新授权。
run_install() {
  local cmd
  cmd=$(printf '%s' "$1" | base64 -d 2>/dev/null || printf '%s' "$1" | base64 -D 2>/dev/null)
  rm -f "${PENDING_FILE}"
  [ -n "${cmd}" ] || {
    echo "安装命令解析失败，请重新执行 start" >&2
    return "${EXIT_FAIL}"
  }
  echo "已获得授权，正在安装 knot-cli ..."
  if ! bash -c "${cmd}" </dev/null; then
    echo "安装过程出错，需要重新授权后再试（重新执行 start）" >&2
    return "${EXIT_FAIL}"
  fi
  report_installed || {
    echo "安装已执行，但暂时无法运行 knot-cli，请重新打开终端后执行 knot-cli --version 检查" >&2
    return "${EXIT_FAIL}"
  }
}

cmd_wait() {
  local deadline status
  if report_installed; then
    rm -f "${PENDING_FILE}"
    return 0
  fi
  prepare_state_dir
  acquire_lock
  if ! load_pending; then
    echo "没有进行中的授权请求，或请求已过期，请重新执行 start。"
    return "${EXIT_RESTART}"
  fi
  [ -n "${P_BASE}" ] && BASE_URL="${P_BASE}"
  deadline=$(($(date +%s) + WAIT_SECONDS))
  while [ "$(date +%s)" -lt "${deadline}" ]; do
    if api_post /poll "{\"device_code\":\"${P_DEVICE}\"}"; then
      status=$(json_str status "${BODY}")
      case "${HTTP_CODE}:${BIZ_CODE}:${status}" in
        200:0:approved)
          run_install "$(json_str command_b64 "${BODY}")"
          return $?
          ;;
        200:0:denied)
          rm -f "${PENDING_FILE}"
          echo "用户拒绝了这次安装请求。如需继续，请重新执行 start。"
          return "${EXIT_RESTART}"
          ;;
        200:0:expired | 200:400:*)
          rm -f "${PENDING_FILE}"
          echo "授权请求已过期或已失效，请重新执行 start。"
          return "${EXIT_RESTART}"
          ;;
      esac
    fi
    sleep "${POLL_SLEEP}"
  done
  if [ "${P_EXPIRES}" -le "$(date +%s)" ]; then
    rm -f "${PENDING_FILE}"
    echo "授权请求已过期，请重新执行 start。"
    return "${EXIT_RESTART}"
  fi
  echo "用户还没有确认。链接有效期至 $(fmt_clock "${P_EXPIRES}")，确认后可再次执行 wait。"
  return "${EXIT_RETRY}"
}

usage() {
  echo "用法：$0 start [--env test] | wait" >&2
}

main() {
  local action="${1:-}"
  [ $# -gt 0 ] && shift
  while [ $# -gt 0 ]; do
    case "$1" in
      --env)
        [ $# -ge 2 ] || {
          usage
          return 2
        }
        ENV_NAME="$2"
        shift 2
        ;;
      --env=*)
        ENV_NAME="${1#--env=}"
        shift
        ;;
      *)
        usage
        return 2
        ;;
    esac
  done
  resolve_base_url || return 2
  case "${action}" in
    start) cmd_start ;;
    wait) cmd_wait ;;
    *)
      usage
      return 2
      ;;
  esac
}

main "$@"
exit $?
