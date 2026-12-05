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
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
PY="$ROOT/.venv/bin/python"
for pair in "$@"; do
  name="${pair%%=*}"; commit="${pair#*=}"
  code="research/data/proxy/code/$name"
  if [ ! -d "$code" ]; then
    mkdir -p "$code"; git archive "$commit" submission | tar -x -C "$code" --strip-components=1
  fi
  for qdir in research/data/proxy/questions/*/; do
    part="$(basename "$qdir")"; out="research/data/proxy/out/$name/$part"
    if [ -s "$out/readouts.jsonl" ]; then continue; fi
    mkdir -p "$out"
    started=$(date +%s)
    (cd "$code" && DATASET_NAME="proxy-$part" DATASET_PATH="$ROOT/$qdir" OUTPUT_DIR="$ROOT/$out" \
       MODEL_ID=thinkingmachines/Inkling-2-Mini NDIF_HOST=https://api.ndif.us \
       caffeinate -i -s "$PY" main.py) > "$out/run.log" 2>&1
    status=$?
    echo "$name $part: exit $status, $(( $(date +%s) - started ))s, $(wc -l < "$out/readouts.jsonl" 2>/dev/null || echo 0) lines"
  done
done
