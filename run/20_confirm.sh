#!/bin/sh
# The registered runs: R3 on 240 tracks, then R1 and R2 on the 16 pieces left in each list.
# See experiments/18-r1-r3-holdout.md and experiments/20-r3-confirmation.md.
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
export CONFIRM=1
$PY src/r3_confirm.py check
$PY src/r3_confirm.py embed holdout
$PY src/r3_confirm.py score holdout > results/summary_r3_confirm_holdout.txt
$PY src/r1_direct_render.py
$PY src/analyze_stage1.py r1 results/r1_direct_confirm.jsonl > results/summary_r1_confirm.txt
$PY src/r2_independent_timing.py
$PY src/analyze_stage1.py r2 results/r2_timing_confirm.jsonl > results/summary_r2_confirm.txt
