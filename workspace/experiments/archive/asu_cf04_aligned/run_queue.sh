#!/usr/bin/env bash
# ASU/CF-04 aligned experiment queue runner.
#
# Purpose:
#   Wait for the currently running run_all.sh to exit, then take over the
#   remaining queue in order. Already completed tasks (verified by result.json /
#   evaluation.json / paired_analysis.json) are skipped, so this script never
#   duplicates work done by run_all.sh.
#
# Usage:
#   bash run_queue.sh                 # wait for current runner, then run queue
#   bash run_queue.sh --no-wait       # run queue immediately (no live runner)
#   bash run_queue.sh status          # print queue and persisted state
#   bash run_queue.sh --stop-on-failure
#
# Queue file: queue.tsv (tab-separated):
#   order<TAB>name<TAB>done_file<TAB>retries<TAB>timeout_sec<TAB>command
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

QUEUE="${QUEUE_FILE:-$HERE/queue.tsv}"
STATE_DIR="${STATE_DIR:-$HERE/results/queue}"
LOG="$STATE_DIR/queue.log"
STATE="$STATE_DIR/state.tsv"
LOCK="$STATE_DIR/queue.lock"

PY="${PYTHON_BIN:-/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python}"
export PYTHON_BIN="$PY"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1

WAIT_CURRENT=1
WAIT_TIMEOUT="${WAIT_TIMEOUT:-21600}"
POLL_INTERVAL="${POLL_INTERVAL:-15}"
STOP_ON_FAILURE=0
ACTION=run

usage() {
  sed -n '2,18p' "$0"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-wait) WAIT_CURRENT=0; shift ;;
    --wait-timeout) WAIT_TIMEOUT="${2:?missing value}"; shift 2 ;;
    --poll-interval) POLL_INTERVAL="${2:?missing value}"; shift 2 ;;
    --stop-on-failure) STOP_ON_FAILURE=1; shift ;;
    status) ACTION=status; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

mkdir -p "$STATE_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"
}

declare -A STATUS ATTEMPTS START END DONE_FILE
declare -a ROWS

load_queue() {
  if [[ ! -f "$QUEUE" ]]; then
    echo "FATAL: queue file not found: $QUEUE" >&2
    exit 2
  fi
  mapfile -t ROWS < <(awk -F '\t' 'NF >= 6 && $1 !~ /^#/ {print}' "$QUEUE" | sort -n -k1,1)
  if [[ ${#ROWS[@]} -eq 0 ]]; then
    echo "FATAL: queue is empty: $QUEUE" >&2
    exit 2
  fi
  for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r order name done retries timeout cmd <<< "$row"
    STATUS["$name"]="${STATUS[$name]:-PENDING}"
    ATTEMPTS["$name"]="${ATTEMPTS[$name]:-0}"
    START["$name"]="${START[$name]:--}"
    END["$name"]="${END[$name]:--}"
    DONE_FILE["$name"]="$done"
  done
}

format_state() {
  local row order name done retries timeout cmd
  printf 'ORDER\tNAME\tSTATUS\tATTEMPTS\tSTART\tEND\tDONE_FILE\n'
  for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r order name done retries timeout cmd <<< "$row"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$order" "$name" "${STATUS[$name]}" "${ATTEMPTS[$name]}" \
      "${START[$name]}" "${END[$name]}" "$done"
  done
}

write_state() {
  format_state > "$STATE"
}

print_state() {
  if [[ -s "$STATE" ]]; then
    column -t -s $'\t' "$STATE"
  else
    format_state | column -t -s $'\t'
  fi
}

queue_running() {
  pgrep -af '[r]un_all.sh|[t]rain_aligned.py|[e]valuate_aligned.py|[a]nalyze.py' >/dev/null 2>&1
}

gpu_busy() {
  local apps
  apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | grep -v '^[[:space:]]*$' || true)
  [[ -n "$apps" ]]
}

wait_for_current() {
  log "WAIT current runner: run_all.sh / train_aligned.py / evaluate_aligned.py / analyze.py"
  local deadline=$((SECONDS + WAIT_TIMEOUT))
  local last_log=0
  while queue_running || gpu_busy; do
    if (( SECONDS >= deadline )); then
      log "FATAL wait timeout after ${WAIT_TIMEOUT}s; aborting"
      exit 3
    fi
    if (( SECONDS - last_log >= 60 )); then
      log "WAIT still running (${SECONDS}s elapsed)"
      last_log=$SECONDS
    fi
    sleep "$POLL_INTERVAL"
  done
  log "CLEAR current runner finished; GPU0 available"
}

is_done() {
  local done="$1"
  [[ -n "$done" && "$done" != "-" ]] || return 1
  [[ -f "$done" ]] || return 1
  case "$done" in
    */result.json)
      python3 - "$done" <<'PY'
import json, sys
try:
    sys.exit(0 if json.load(open(sys.argv[1])).get("status") == "COMPLETED" else 1)
except Exception:
    sys.exit(1)
PY
      ;;
    */evaluation.json)
      python3 - "$done" <<'PY'
import json, sys
try:
    sys.exit(0 if isinstance(json.load(open(sys.argv[1])).get("models"), dict) else 1)
except Exception:
    sys.exit(1)
PY
      ;;
    */paired_analysis.json)
      python3 - "$done" <<'PY'
import json, sys
try:
    sys.exit(0 if json.load(open(sys.argv[1])).get("verdict") else 1)
except Exception:
    sys.exit(1)
PY
      ;;
    *) return 0 ;;
  esac
}

run_task() {
  local order="$1" name="$2" done="$3" retries="$4" timeout="$5" cmd="$6"
  local tasklog="$STATE_DIR/task_${order}_${name}.log"
  local attempt=0 rc=1

  if is_done "$done"; then
    STATUS["$name"]="SKIP"
    ATTEMPTS["$name"]=0
    START["$name"]="done"
    END["$name"]="done"
    write_state
    log "SKIP $name: done marker verified ($done)"
    return 0
  fi

  while (( attempt <= retries )); do
    attempt=$((attempt + 1))
    STATUS["$name"]="RUNNING"
    ATTEMPTS["$name"]=$attempt
    START["$name"]="$(date '+%F %T')"
    END["$name"]="-"
    write_state
    log "START $name attempt=$attempt/$((retries + 1)) timeout=${timeout}s"
    log "CMD   $cmd"

    timeout --signal=TERM --kill-after=60 "${timeout}s" bash -c "$cmd" >> "$tasklog" 2>&1
    rc=$?
    END["$name"]="$(date '+%F %T')"

    if (( rc == 0 )) && is_done "$done"; then
      STATUS["$name"]="PASS"
      write_state
      log "PASS $name attempt=$attempt elapsed_until=${END[$name]} log=$tasklog"
      return 0
    fi

    STATUS["$name"]="RETRY"
    write_state
    log "FAIL $name attempt=$attempt rc=$rc done_verified=$(is_done "$done" && echo yes || echo no) log=$tasklog"
    if (( attempt <= retries )); then
      log "RETRY $name in $((5 * attempt))s"
      sleep $((5 * attempt))
    fi
  done

  STATUS["$name"]="FAILED"
  write_state
  log "FAILED $name after $((retries + 1)) attempts"
  return 1
}

main() {
  load_queue

  if [[ "$ACTION" == "status" ]]; then
    echo "QUEUE_FILE=$QUEUE"
    echo "STATE_DIR=$STATE_DIR"
    for row in "${ROWS[@]}"; do
      IFS=$'\t' read -r order name done retries timeout cmd <<< "$row"
      if is_done "$done"; then
        STATUS["$name"]="SKIP"
        START["$name"]="done"
        END["$name"]="done"
      fi
    done
    format_state | column -t -s $'\t'
    return 0
  fi

  exec 9>"$LOCK"
  if ! flock -n 9; then
    echo "FATAL: another queue runner holds $LOCK" >&2
    exit 4
  fi

  log "QUEUE START entries=${#ROWS[@]} wait_current=$WAIT_CURRENT stop_on_failure=$STOP_ON_FAILURE"
  write_state
  print_state

  if (( WAIT_CURRENT == 1 )); then
    wait_for_current
  else
    log "NOWAIT skipping current-runner check"
  fi

  local prev="-" any_failed=0
  for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r order name done retries timeout cmd <<< "$row"
    log "SWITCH $prev -> $name (order=$order)"
    prev="$name"
    if ! run_task "$order" "$name" "$done" "$retries" "$timeout" "$cmd"; then
      any_failed=1
      if (( STOP_ON_FAILURE == 1 )); then
        log "STOP_ON_FAILURE triggered at $name"
        break
      fi
    fi
  done

  write_state
  print_state
  log "QUEUE FINISHED any_failed=$any_failed"
  return "$any_failed"
}

main
