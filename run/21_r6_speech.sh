#!/bin/sh
# The registered speech run. See experiments/21-r6-speech.md.
# Needs data/speech_commands/v2.tar.gz and the arrays of `src/r6_headroom.py prepare`.
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
RULES="experiments/21-r6-speech.md src/r6_train.py src/r6_headroom.py src/transforms.py run/21_r6_speech.sh"
git fetch -q origin main
for f in $RULES; do
    git cat-file -e "FETCH_HEAD:$f" || { echo "not on the public main: $f"; exit 1; }
done
git diff --quiet FETCH_HEAD -- $RULES || { echo "rules differ from the public main"; exit 1; }
echo "rules match main at $(git rev-parse FETCH_HEAD), $(date -Is)"
$PY src/r6_train.py copies
$PY src/r6_train.py train
$PY src/r6_train.py test
$PY src/r6_train.py report > results/summary_r6_test.txt
