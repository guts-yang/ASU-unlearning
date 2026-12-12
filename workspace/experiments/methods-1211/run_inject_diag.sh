#!/usr/bin/env bash
# Queued injection-effect diagnostic for batch 1211 (pure forward, no training).
#
# Never preempts a running GPU job: it waits for a GPU with no compute process and
# near-zero memory before starting, and runs seeds sequentially. Existing outputs are
# skipped, never overwritten.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-$(cat /tmp/methods1211-venv.txt 2>/dev/null || echo python3)}"
RUNROOT="${RUNROOT:-$(cat /tmp/methods1211-runroot.txt 2>/dev/null)}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-K01,K02,K03,K04,K05,K06,K08,K09,K10,K11,K12}"
OUTNAME="${OUTNAME:-inject_diag}"
WAIT_SECONDS="${WAIT_SECONDS:-3600}"
MAX_RETRIES="${MAX_RETRIES:-1}"

if [[ -z "${RUNROOT}" || ! -d "${RUNROOT}/prepared" ]]; then
  echo "RUNROOT with prepared/ configs is required" >&2
  exit 2
fi
PY="${VENV}/bin/python"
[[ -x "${PY}" ]] || PY="${VENV}"

mkdir -p "${RUNROOT}/${OUTNAME}" "${RUNROOT}/logs"

pick_free_gpu() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | while IFS=, read -r idx mem; do
    idx="${idx// /}"; mem="${mem// /}"
    if [[ "${mem}" -lt 1024 ]]; then echo "${idx}"; break; fi
  done | head -1
}

waited=0
while :; do
  GPU="$(pick_free_gpu)"
  [[ -n "${GPU}" ]] && break
  if (( waited >= WAIT_SECONDS )); then
    echo "no free GPU after ${WAIT_SECONDS}s; leaving the queue without running" >&2
    exit 75
  fi
  sleep 60; waited=$((waited + 60))
done
echo "using GPU ${GPU} (waited ${waited}s)"

export CUDA_VISIBLE_DEVICES="${GPU}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

: > "${RUNROOT}/logs/${OUTNAME}_exit_codes.txt"
for S in ${SEEDS}; do
  OUT="${RUNROOT}/${OUTNAME}/seed${S}"
  if [[ -f "${OUT}/result.json" ]]; then
    echo "${S} SKIP" >> "${RUNROOT}/logs/${OUTNAME}_exit_codes.txt"
    continue
  fi
  CFG="${RUNROOT}/prepared/K01_seed${S}.json"
  CACHE="${RUNROOT}/runs/K01_pilot_seed${S}/teacher_cache.pt"
  [[ -f "${CACHE}" ]] || CACHE=""
  [[ -d "${OUT}" ]] && rm -rf "${OUT}"   # partial output from an interrupted attempt
  attempt=0
  while :; do
    args=(--config "${CFG}" --profile pilot --output "${OUT}" --methods "${METHODS}")
    [[ -n "${CACHE}" ]] && args+=(--cache "${CACHE}")
    "${PY}" -B "${HERE}/inject_diag.py" "${args[@]}" > "${RUNROOT}/logs/${OUTNAME}_seed${S}.log" 2>&1
    RC=$?
    if [[ ${RC} -eq 0 || ${attempt} -ge ${MAX_RETRIES} ]]; then break; fi
    attempt=$((attempt + 1))
    rm -rf "${OUT}"
  done
  echo "${S} ${RC}" >> "${RUNROOT}/logs/${OUTNAME}_exit_codes.txt"
done

cat "${RUNROOT}/logs/${OUTNAME}_exit_codes.txt"
echo "INJECT_DIAG_QUEUE_DONE"
