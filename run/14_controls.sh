#!/bin/sh
# Identity (0-cent) and paired-direction controls for the piano replication and the FMA
# genre probe, then a summary. Run SMOKE=1 first: one piece and three tracks, a few minutes.
#   SMOKE=1 sh run/14_controls.sh
#   sh run/14_controls.sh
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
$PY src/audit_existing.py > results/audit_existing.txt
$PY src/zero_control_piano.py 30 2>&1 | grep -v -E "^Segment|FutureWarning|stft_stretch" | tee results/zero_control_piano${SMOKE:+_smoke}.log
$PY src/zero_control_fma.py 2>&1 | grep -v -E "FutureWarning|stft_stretch" | tee results/zero_control_fma${SMOKE:+_smoke}.log
$PY src/analyze_controls.py | tee results/summary_controls${SMOKE:+_smoke}.txt
