#!/bin/sh
# P3 Phase 2, work A: CIFAR-10-C Gaussian noise and uint8 truncation. CPU only, no training.
#   sh run/cn.sh setup     create .venv from requirements-lock.txt
#   sh run/cn.sh fetch     download (resumable), check md5, extract; official code at its commit
#   sh run/cn.sh inspect   shapes, dtypes and labels only (allowed before the push)
#   sh run/cn.sh smoke     synthetic validation (only after the pre-registration is pushed):
#                          T1-T12, TOST boundary tests TB1-TB9, mechanism table
#   sh run/cn.sh calibrate post-SMOKE diagnostic, SE calibration on 200 synthetic seeds
#                          (Revision 4; not confirmatory; see SE_CALIBRATION.md)
#   sh run/cn.sh report    EXPERIMENT_REPORT.md from results/ (no computation on data)
#   sh run/cn.sh           environment, gate + primary analysis, figure, key numbers, report
set -e
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python} -I"
case "$1" in
setup)
  python3 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt ;;
fetch)
  $PY src/cn_fetch.py ;;
inspect)
  $PY src/cn_inspect.py ;;
smoke)
  $PY src/cn_smoke.py ;;
calibrate)
  $PY src/cn_se_calibration.py ;;
report)
  $PY src/cn_report.py ;;
*)
  $PY src/cn_env.py > /dev/null
  $PY src/cn_analyze.py
  $PY src/cn_figures.py
  $PY src/cn_key_numbers.py > results/key_numbers.json
  $PY src/cn_report.py ;;
esac
