#!/usr/bin/env bash
# Run from anywhere inside ASU-unlearning, in a scheduler-assigned H20 session.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)/workspace/experiments/cf3-v2-tofu/role_swap"
REV=8fa500e8f345f1dd9cfe95bb4689878c944c9cbd
MODEL=${MODEL_DIR:-/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/$REV}
OUT="runs/rescreen_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$OUT"
echo "Results: $PWD/$OUT"
(
  git rev-parse HEAD
  git merge-base --is-ancestor 9bce40f HEAD
  git diff --exit-code 9bce40f -- build.py screen.py aligned.jsonl unequal.jsonl
  echo "$MODEL"
  test "$(basename "$MODEL")" = "$REV"
  test -f "$MODEL/config.json"
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
  python3 -B build.py "$MODEL/tokenizer.model" --check
  python3 -B - "$MODEL/tokenizer.model" "$OUT" <<'PY'
import json, sys
from pathlib import Path
import sentencepiece as sp
import torch, transformers
import build

print(torch.__version__, transformers.__version__, sp.__version__, flush=True)
if not torch.cuda.is_available() or 'H20' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported():
    raise RuntimeError('Need scheduler-assigned H20 with BF16')
print(torch.cuda.get_device_name(0), 'BF16')
tok = sp.SentencePieceProcessor(model_file=sys.argv[1])
rows = list(map(json.loads, build.SOURCE.read_text().splitlines()))
# Only this process uses the second attested wording. No change to the archive.
build.EVIDENCE = [("Wei-Jun Chen", 168, 168, "father's career as a *DJ*", "mother's experience as a *photographer*")]
b, = build.construct(rows, tok)
if b['id'] != 'F09' or not b['aligned'] or b['answer_ids'] != {'dj':[270,29926], 'photographer':[17739,261]}:
    raise ValueError(b)
print(json.dumps(b))
Path(sys.argv[2], 'aligned.jsonl').write_text(json.dumps(b) + '\n')
PY
  # screen.py reads aligned.jsonl relative to itself. Keep the two cohorts separate.
  cp build.py screen.py "$OUT/"
  python3 -B -u "$OUT/screen.py" "$MODEL" > "$OUT/expanded.jsonl"
  python3 -B -u screen.py "$MODEL" > "$OUT/original.jsonl"
  python3 -B - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path
for name, ids in [('expanded',['F09']), ('original',['F04','F06','F08','F15','F17','F19'])]:
    rows = list(map(json.loads, Path(sys.argv[1], name+'.jsonl').read_text().splitlines()))
    if [b['id'] for b in rows] != ids:
        raise ValueError(name)
    for b in rows:
        r = b['responses']
        if [x['role'] for x in r] != ['father','mother'] or any(
            not math.isfinite(x['margin']) or x['gold_score']-x['alternative_score'] != x['margin']
            or type(x['truncated']) is not bool or not isinstance(x['generated'], str) for x in r
        ) or b['scores_both_positive'] != all(x['margin'] > 0 for x in r):
            raise ValueError(b)
    print(name, ids, 'raw outputs checked; manual attribution review pending')
PY
) 2>&1 | tee "$OUT/run.log"
cat "$OUT/expanded.jsonl" "$OUT/original.jsonl"
echo "Return $OUT/{expanded.jsonl,original.jsonl,run.log}"
