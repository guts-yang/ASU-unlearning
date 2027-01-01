#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
TARGET=$(date -d '2027-01-01 19:30:00' +%s)
NOW=$(date +%s)
WAIT=$((TARGET - NOW))
if [ "$WAIT" -gt 0 ]; then sleep "$WAIT"; fi
python3 scripts/make_master_status.py
echo "DEADLINE_1930_REACHED $(date -Is)" > traces/master/DEADLINE_MARKER.txt
