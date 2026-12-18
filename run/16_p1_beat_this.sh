#!/bin/sh
# P1: retrain small Beat This! under four tempo-augmentation conditions (11 datasets,
# 25 epochs, 3 seeds = 12 runs, about an hour each on one 8 GB GPU), then test every model on
# GTZAN audio shifted by each tool. Pre-registration: src/bt_tool_matrix.py.
#   sh run/16_p1_beat_this.sh select   fix the GTZAN tracks and shift sizes (before training)
#   sh run/16_p1_beat_this.sh smoke    1 epoch, seed 0, asis and notempo, 8 tracks
#   sh run/16_p1_beat_this.sh          the full run; resumes (finished checkpoints are kept)
set -e
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python} -I"
case "$1" in
select)
  $PY src/bt_tool_matrix.py --select ;;
smoke)
  export BT_TAG=p1_smoke SMOKE=1
  for c in asis notempo; do
    [ -f ckpt/bt_p1_smoke/${c}_s0_e1.ckpt ] || $PY src/bt_train.py $c 0 1
  done
  rm -f results/bt_tool_matrix_smoke.jsonl
  $PY src/bt_tool_matrix.py
  $PY src/analyze_bt_tool_matrix.py ;;
*)
  export BT_TAG=p1
  for s in 0 1 2; do for c in asis fixed notempo spectempo; do
    [ -f ckpt/bt_p1/${c}_s${s}_e25.ckpt ] || $PY src/bt_train.py $c $s 25
  done; done
  $PY src/bt_tool_matrix.py
  $PY src/analyze_bt_tool_matrix.py > results/summary_bt_tool_matrix.txt ;;
esac
