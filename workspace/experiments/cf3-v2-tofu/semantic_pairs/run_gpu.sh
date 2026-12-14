#!/usr/bin/env bash
# Run on an allocated BF16 GPU. No dependency installation, network or training.
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON_BIN:-python3}"
phase="${1:-all}"
dest="${OUT_ROOT:-runs/phase2}"
case "$phase" in
  check|smoke|full|analyze|all) ;;
  *) echo 'Usage: bash run_gpu.sh [check|smoke|full|analyze|all]' >&2; exit 2 ;;
esac
"$py" build.py --check
"$py" decompose.py
if [[ "$phase" == check ]]; then exit 0; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$dest"
run_one() {
    local stage="$1"
    shift
    local -a opts=()
    if [[ -n "${MODEL_DIR:-}" ]]; then opts=(--model "$MODEL_DIR"); fi
    "$py" -u collect.py --out "$dest/$stage" "${opts[@]}" "$@" 2>&1 | tee -a "$dest/${stage}_collect.log"
    "$py" analyze.py --out "$dest/$stage" 2>&1 | tee -a "$dest/${stage}_analyze.log"
}
if [[ "$phase" == smoke || "$phase" == all ]]; then run_one smoke --smoke; fi
if [[ "$phase" == full || "$phase" == all ]]; then run_one full; fi
if [[ "$phase" == analyze ]]; then "$py" analyze.py --out "$dest/full"; fi
if [[ -f "$dest/full/SUMMARY.md" && "$phase" != smoke ]]; then cat "$dest/full/SUMMARY.md"; fi
