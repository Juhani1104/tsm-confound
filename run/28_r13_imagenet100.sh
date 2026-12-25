#!/bin/sh
# The registered TrivialAugmentWide run on ImageNet-100, on Modal. See experiments/28-r13-imagenet100.md.
# Needs the Modal CLI (MODAL, default ext/modaltool/bin/modal), a Modal token, the secret
# "huggingface-secret", and the stored images of `modal run src/r13_modal.py --step prepare`
# in the Modal volume tsm-r13. The code that runs remotely is uploaded from this checkout,
# so it is checked against the public main first.
set -e
cd "$(dirname "$0")/.."
MODAL="${MODAL:-ext/modaltool/bin/modal}"
RULES="experiments/28-r13-imagenet100.md src/r13_train.py src/r13_imagenet100.py src/r13_modal.py src/r11_headroom.py src/r9_train.py src/r9_headroom.py src/r8_train.py src/r8_headroom.py src/r7_train.py src/r7_headroom.py src/paths.py index/imagenet100.txt index/imagenet1k_parquet.json run/28_r13_imagenet100.sh"
echo "9974508e5d4cc0098b70e8b6a0fe6067  index/imagenet100.txt" | md5sum -c -
git fetch -q origin main
for f in $RULES; do
    git cat-file -e "FETCH_HEAD:$f" || { echo "not on the public main: $f"; exit 1; }
done
git diff --quiet FETCH_HEAD -- $RULES || { echo "rules differ from the public main"; exit 1; }
[ -z "$(git status --porcelain -- src index)" ] || { echo "uncommitted files in src/ or index/ would be uploaded"; exit 1; }
echo "rules match main at $(git rev-parse FETCH_HEAD), $(date -Is)"
$MODAL run src/r13_modal.py --step check
$MODAL run src/r13_modal.py --step train
$MODAL run src/r13_modal.py --step test
$MODAL run src/r13_modal.py --step report    # writes results/r13_test.npz and summary_r13_test.txt
