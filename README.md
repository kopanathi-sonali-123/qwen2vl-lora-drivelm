# DriveLM VLM Fine-Tuning & Deployment

End-to-end submission for the Generative AI Systems Engineering Assignment: benchmark a Vision-Language Model on the DriveLM driving QA dataset, improve it via parameter-efficient fine-tuning, analyze tradeoffs, and design a production-ready inference system.

## TL;DR

| Stage | Choice | Why |
|---|---|---|
| **Model** | Qwen2-VL-2B-Instruct | Native grounding tokens align with DriveLM's `<c1, CAM, x, y>` format; multi-image input; mature LoRA stack; fits T4 in bf16 |
| **Dataset** | DriveLM-nuScenes v1.1 (subset: 3200 train / 200 val, stratified by qtype) | Assignment recommends ≤10k samples; stratification keeps under-represented `behavior` category visible |
| **Fine-tuning** | LoRA (text attention only), bf16, 1 epoch | Vision tower frozen to preserve generic features; small data → conservative `r=16` |
| **Eval metric** | Substring/keyword match + ROUGE-L + per-qtype breakdown | Open-ended VQA has no clean accuracy; multiple metrics + manual failure analysis |
| **Serving** | FastAPI + image-embedding LRU cache | Same image gets multiple questions in DriveLM — cache vision tower output keyed by image hash |

See:
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — model choice, alternatives considered, defense
- [docs/DATASET.md](docs/DATASET.md) — DriveLM/NuScenes stats, splits, biases
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — system diagram, serving design, cost math
- [docs/RESULTS.md](docs/RESULTS.md) — baseline vs fine-tuned numbers, failure analysis

## Repository structure

```
.
├── README.md
├── Dockerfile
├── requirements.txt
├── src/
│   ├── data.py         # DriveLM v1.1 ↔ nuScenes image linker, stratified splits
│   ├── eval.py         # baseline + FT eval, latency, cost
│   ├── train.py        # LoRA fine-tune (exported Kaggle training)
│   └── serve.py        # FastAPI inference w/ image-embedding cache
├── notebooks/
│   └── kaggle_train.ipynb
├── docs/
│   ├── MODEL_CARD.md
│   ├── DATASET.md
│   ├── ARCHITECTURE.md
│   └── RESULTS.md
└── checkpoints/
    └── README.md       # adapter is hosted on HF Hub
```

## Setup

```bash
git clone <repo-url>
cd bos-assg
pip install -r requirements.txt
```

For training (GPU required):
- T4 (16 GB) or better
- ~6 GB VRAM for inference (bf16), ~10 GB for LoRA fine-tuning

## Run

### Inference (single image, free-form question)
```bash
python src/serve.py &        # FastAPI on :8000
curl -X POST localhost:8000/predict \
  -F "image=@samples/test.jpg" \
  -F "question=What is the status of the vehicle in front of the ego car?"
```

### Reproduce eval
```bash
python src/data.py    # build train.json / val.json from DriveLM + nuScenes
python src/eval.py    # run baseline + FT predictions, save JSON
```

### Docker
```bash
docker build -t drivelm-vlm .
docker run --gpus all -p 8000:8000 drivelm-vlm
```

## Results summary

See [docs/RESULTS.md](docs/RESULTS.md) for full breakdown. Headline numbers:

| Metric | Baseline (Qwen2-VL-2B) | Fine-tuned (LoRA, 400 steps) | Δ |
|---|---:|---:|---:|
| **Substring-match accuracy (overall)** | 0.090 | **0.485** | **+5.4×** |
| **Keyword-score (overall)** | 0.180 | **0.474** | **+2.6×** |
| Substring-match (planning) | 0.000 | **0.500** | **+0.500** |
| Substring-match (prediction) | 0.083 | **0.717** | **+8.6×** |
| Avg latency (T4, 600×500 px) | 4.28 s | **2.42 s** | **−43 %** |
| Avg output tokens | 43.9 | 9.5 | **−78 %** |
| Cost / 1k queries (T4 @ $0.35/hr) | $0.42 | **$0.24** | **−43 %** |

Headline: fine-tuning lifts answer accuracy ~5×, cuts verbosity 5×, and cuts latency 2× at **zero extra inference cost** (LoRA adapter is 17 MB and merges into the same forward pass).

Full per-qtype breakdown, failure analysis, and loss curve: see [docs/RESULTS.md](docs/RESULTS.md).

## Honest limitations

- **Single CAM_FRONT input** — questions referencing back/side cameras fail by construction. Multi-cam (stitched or sequential) is documented improvement (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).
- **2B model** — chosen for T4 budget; 7B would likely show larger fine-tune gains.
- **No 4-bit QLoRA** — bitsandbytes/cu128 ABI conflict on Kaggle's torch 2.10 build; reverted to bf16 LoRA. Documented in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).
- **Substring match metric is approximate** — DriveLM answers are free-form; future work: GPT-4o-mini judge for semantic equivalence.

## What I'd do with more time

1. Multi-camera input (6-cam stitched or vision-encoder per cam with cross-attention)
2. Multi-epoch LoRA + LR sweep
3. GPT-judge eval for free-form answer equivalence
4. Triton/vLLM serving for ~3× throughput vs raw HF generate
5. Static quantization (AWQ/GPTQ) for half-VRAM inference
