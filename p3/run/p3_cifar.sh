#!/bin/sh
# P3: do Pillow, OpenCV and scikit-image make the same Gaussian blur, JPEG compression and
# Gaussian noise when given the same nominal strength? Pixel level only, on CIFAR-10
# training images; no model is trained and the test batch is never unpacked.
#   sh p3/run/p3_cifar.sh fetch    download CIFAR-10, check md5, unpack the 5 training batches
#   sh p3/run/p3_cifar.sh select   fix the sample (already done: p3/index/cifar10_p3.json)
#   sh p3/run/p3_cifar.sh smoke    20 images, every variant; writes *_smoke files
#   sh p3/run/p3_cifar.sh          1000 images (about a minute), summary and figures
#   sh p3/run/p3_cifar.sh audit    independent checks of a finished run: results/audit.txt
set -e
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python} -I"
case "$1" in
fetch)
  $PY src/p3_fetch.py ;;
select)
  $PY src/p3_fetch.py --select ;;
smoke)
  $PY src/p3_run.py --smoke
  $PY src/p3_analyze.py --smoke > results/summary_p3_smoke.txt ;;
audit)
  $PY src/p3_audit.py > results/audit.txt ;;
*)
  $PY src/p3_env.py > /dev/null
  $PY src/p3_run.py
  $PY src/p3_analyze.py > results/summary_p3.txt
  $PY src/p3_figures.py ;;
esac
