#!/bin/bash
# Run past versions of our entry on our own question families, the way the leaderboard runs them,
# so that their per-family scores can be set against their leaderboard scores (research/proxy/fit.py).
#
#     research/proxy/run_versions.sh NAME=COMMIT [NAME=COMMIT ...]
#
# Each version's submission/ is unpacked from its commit into research/data/proxy/code/NAME and run
# on every question directory in research/data/proxy/questions/*; readouts go to
# research/data/proxy/out/NAME/<dir>/readouts.jsonl. A finished directory is skipped on a rerun.
# Analysis only: nothing here is submitted, so versions that are now against the rules can be measured.
set -eu -o pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
PY="$ROOT/.venv/bin/python"
# A run can exit cleanly after writing only a subset of its questions.
complete_part() {
  "$PY" - "$1/questions.jsonl" "$2/readouts.jsonl" <<'PYTHON'
import sys
from research.proxy.fit import checked_readouts, read_jsonl

try:
    checked_readouts(read_jsonl(sys.argv[1]), sys.argv[2])
except (OSError, KeyError, TypeError, ValueError) as error:
    sys.exit(str(error))
PYTHON
}

for pair in "$@"; do
  name="${pair%%=*}"; commit="${pair#*=}"
  if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ || "$pair" != *=* ]]; then
    echo "Expected NAME=COMMIT" >&2
    exit 1
  fi
  revision=$(git rev-parse --verify --end-of-options "$commit^{commit}")
  code="research/data/proxy/code/$name"
  if [ ! -d "$code" ]; then
    mkdir -p "$code"
    git archive "$revision" submission | tar -x -C "$code" --strip-components=1
    echo "$revision" > "$code/.revision"
  elif [ -f "$code/.revision" ] && [ "$(cat "$code/.revision")" != "$revision" ]; then
    echo "$name already refers to another commit. Choose a different name." >&2
    exit 1
  elif [ ! -f "$code/.revision" ]; then
    echo "$name uses a legacy cache with no revision record. Check the archived code." >&2
  fi
  for qdir in research/data/proxy/questions/*/; do
    part="$(basename "$qdir")"; out="research/data/proxy/out/$name/$part"
    if [ -s "$out/readouts.jsonl" ] && complete_part "$qdir" "$out"; then continue; fi
    mkdir -p "$out"
    started=$(date +%s)
    (cd "$code" && DATASET_NAME="proxy-$part" DATASET_PATH="$ROOT/$qdir" OUTPUT_DIR="$ROOT/$out" \
       MODEL_ID=thinkingmachines/Inkling-2-Mini NDIF_HOST=https://api.ndif.us \
       caffeinate -i -s "$PY" main.py) > "$out/run.log" 2>&1
    complete_part "$qdir" "$out"
    echo "$name $part: complete in $(( $(date +%s) - started ))s"
  done
done
