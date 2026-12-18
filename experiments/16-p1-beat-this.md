# 16. Does Rubber Band tempo augmentation buy robustness to Rubber Band only? (pre-registered)

**Question:** Beat This! made its tempo augmentation with Rubber Band. Is the robustness this augmentation buys larger when the test shift is also made with Rubber Band than when the same shift is made by resampling, which adds no time-stretching artifacts?

## What it does

1. `src/bt_train.py` trains a small Beat This! on the 11 training datasets under four conditions that differ only in tempo augmentation: `asis` (the released Rubber Band spectrograms, labels with the drift), `fixed` (the same audio, labels corrected), `notempo` (none) and `spectempo` (the same tempo factors made on the spectrogram, so no audio artifacts). Each condition is trained with 3 seeds, for 12 runs.
2. `src/bt_tool_matrix.py` runs every model on GTZAN, which none of them saw in training. Each track is shifted by 1–3% in tempo and 1–10 cents in pitch, in both directions, with every tool. The models are scored with beat F-measure at 70 ms.
3. `src/analyze_bt_tool_matrix.py` computes the pre-registered primary contrast, the two secondary contrasts (Holm-corrected) and the exploratory tables.

The predictions, primary endpoint and pass threshold are written at the top of `src/bt_tool_matrix.py`. They were fixed and committed before any model was trained.

## Run it

```
sh run/16_p1_beat_this.sh select   # already done: index/gtzan_p1.json
sh run/16_p1_beat_this.sh smoke    # pipeline check, no contrasts printed
sh run/16_p1_beat_this.sh          # 12 training runs, then the test
```

Data: `tools/zget.sh` for the 11 spectrogram bundles, `gtzan` and `beat_this_annotations`; GTZAN audio from Hugging Face `marsyas/gtzan` (`data/genres.tar.gz`, sha256 `b28cc067…`), unpacked to `data/gtzan_audio/genres/`.

## Output

- `ckpt/bt_p1/`: the 12 models (not in git)
- `results/bt_train_p1.jsonl`: clean GTZAN scores from training
- `results/bt_tool_matrix.jsonl`: F for every track, version and model
- `results/summary_bt_tool_matrix.txt`: the pre-registered analysis
