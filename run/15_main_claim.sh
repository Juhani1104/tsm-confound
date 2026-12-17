#!/bin/sh
# Main-claim experiments, about 5 hours on one 8 GB GPU:
#   1. train-tool x test-tool matrix for the FMA genre probe                (~1 h)
#   2. pre-registered held-out check, Kong vs Edwards, 24 new MAESTRO pieces (~0.5 h)
#   3. Edwards on the 60 recordings, +-1 cent and +-|c|, all six tools      (~2.3 h)
#   4. Kong on the same 60 recordings at +-1 cent (its +-|c| run exists)    (~1.2 h)
# Before the first run:
#   python -I src/holdout_piano.py --select     # draws the held-out pieces once
#   git add index/maestro_holdout.json src/*.py && git commit   # fix them before any result
# Then: SMOKE=1 sh run/15_main_claim.sh  (a few minutes), and sh run/15_main_claim.sh
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
S=${SMOKE:+_smoke}
if [ ! -f index/maestro_holdout.json ]; then
    echo "first run: $PY src/holdout_piano.py --select, commit index/maestro_holdout.json, then rerun"
    exit 1
fi
F="^Segment|FutureWarning|stft_stretch|warnings.warn"
$PY src/train_tool_matrix_fma.py 2>&1 | grep -v -E "$F" | tee results/train_tool_matrix_fma$S.log
$PY src/holdout_piano.py 2>&1 | grep -v -E "$F" | tee results/holdout_piano$S.log
PIANO_MODEL=edwards SHIFTS=one,mag $PY src/zero_control_piano.py 30 2>&1 | grep -v -E "$F" | tee results/zero_control_piano_edwards_one_mag$S.log
SHIFTS=one $PY src/zero_control_piano.py 30 2>&1 | grep -v -E "$F" | tee results/zero_control_piano_kong_one$S.log
$PY src/analyze_models_piano.py ${SMOKE:+--smoke} | tee results/summary_models_piano$S.txt
