# Data artifacts

Small JSONs committed for reproducibility of the eval/comparison numbers.

| File | Size | Description |
|---|---|---|
| `train.json` | 4.5 MB | Flattened DriveLM v1.1 records — 3200 stratified samples used for LoRA training |
| `val.json` | 707 KB | Held-out val split — 500 stratified samples |
| `val_small.json` | 284 KB | 200-sample stratified subset used for baseline/FT comparison eval |
| `baseline_preds.json` | 114 KB | Baseline (Qwen2-VL-2B no FT) predictions on `val_small` with latency + token counts + per-sample metrics |
| `ft_preds.json` | 78 KB | Fine-tuned (LoRA adapter) predictions on the same `val_small` |
| `train_log.json` | 29 KB | Per-step training loss + LR (400 entries) — input for `docs/train_curve.png` |

### Not committed (too large; produced by `src/data.py`)

- DriveLM v1.1 raw annotations: `v1_1_train_nus.json` (185 MB) — fetch from [OpenDriveLab/DriveLM](https://huggingface.co/datasets/OpenDriveLab/DriveLM) (gated; request access)
- DriveLM image bundle: `drivelm_nus_imgs_train.zip` (3.3 GB) — same source

To rebuild the train/val splits from raw:
```bash
python src/data.py --v11 path/to/v1_1_train_nus.json --img-root path/to/drivelm_imgs
```

### Not committed (model weights on HF Hub)

The trained LoRA adapter (~17 MB) lives at:
[**Kopanathi-Sonali/qwen2vl-2b-drivelm-lora**](https://huggingface.co/Kopanathi-Sonali/qwen2vl-2b-drivelm-lora)

Loaded automatically by `src/serve.py` when `ADAPTER_REPO` env var is set.
