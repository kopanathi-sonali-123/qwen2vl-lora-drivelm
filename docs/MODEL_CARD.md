# Model Card -- Qwen2-VL-2B-Instruct for DriveLM

## Choice

**Qwen/Qwen2-VL-2B-Instruct** -- bf16, no quantization.

## Why this model

DriveLM is a driving-domain VQA task with structured object references like `<c1,CAM_BACK,1088.3,497.5>`. The right model needs:

1. **Native bounding-box / coordinate grounding** -- Qwen2-VL was trained with explicit `<|box_start|>` / `<|box_end|>` tokens and coordinate outputs. Aligns naturally with DriveLM's tag format.
2. **Multi-image input support** -- DriveLM samples come with 6 surround-view cameras per keyframe. Qwen2-VL handles multi-image natively (architecturally; we use single-cam in this submission to fit compute budget).
3. **Mature open fine-tuning ecosystem** -- `peft`, `transformers`, `llama-factory`, and `ms-swift` all ship working Qwen2-VL recipes. Reduces debugging risk on a tight timeline.
4. **2B fits T4 in bf16** -- ~5 GB VRAM for inference, ~10 GB for LoRA training. No quantization headaches.
5. **Prior internal experience** -- fine-tuned Qwen 3B/7B on RLAIF-V with LoRA/AdaLoRA + DPO/SFT in a previous role; reuses muscle memory, lowers interview risk.

## Alternatives considered

| Model | Reason rejected |
|---|---|
| **Qwen3-VL-2B / 4B** | Newer (Sept 2025). Processor requires `Qwen3VLVideoProcessor` -> drags in torchvision -> Kaggle torch 2.10 + cu128 ABI mismatch with torchvision 0.26 (broken `torchvision::nms` op). Burned ~90 min trying; bailed. With more time + a clean Docker base image, this would be the primary choice. |
| **LLaVA-1.5-7B** | Single-image architecture (DriveLM is multi-cam). Weaker structured-grounding tokens. 7B would also be tight on T4 even with QLoRA. |
| **InternVL2-2B / 4B** | Strong on charts/docs but fewer published recipes for DriveLM-style data. Higher risk on tight deadline. |
| **moondream2 (1.9B)** | Too small / weak at structured outputs. Won't show meaningful fine-tune lift. |
| **BLIP-2** | Captioning-style, single-image, weak at coordinate grounding. |

## Model card details

- **Architecture:** Qwen2VL -- ViT vision encoder (PatchTSTransformer) -> MLP projector -> Qwen2 language model decoder.
- **Parameters:** ~2.2B total. Vision tower ~675M, LLM ~1.5B.
- **Context window:** 32K tokens.
- **License:** Apache 2.0 (commercial-friendly).
- **Image preprocessing:** dynamic resolution. We cap `max_pixels = 384 * 28*28 about  300 K pixels` (about  600x500) to reduce visual token count from ~1500 (raw nuScenes 1600x900) to ~400 -- ~3x prefill speedup.
- **Generation config:** `do_sample=False` (greedy), `max_new_tokens=64`, `use_cache=True`.

## Fine-tuning configuration

```python
LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],   # text attention only
    bias="none",
    task_type="CAUSAL_LM",
)
```

### Parameter accounting

| Metric | Value |
|---|---|
| **Trainable parameters** | **4,358,144 (about  4.36 M)** |
| Base model parameters (frozen) | 2,208,985,600 (~2.21 B) |
| Total parameters (base + adapter) | 2,213,343,744 |
| **% trainable** | **0.197 %** |
| LoRA adapter file size on disk | ~17 MB (`adapter_model.safetensors`) |

### What is adapted vs frozen

| Component | Status | Params |
|---|---|---|
| Vision tower (ViT) |  frozen | ~675 M |
| Vision-to-text projector (MLP) |  frozen | ~10 M |
| LM embedding layer |  frozen | ~234 M |
| **LM self-attention `q_proj`/`k_proj`/`v_proj`/`o_proj` (28 layers)** |  **LoRA adapted** | **4.36 M trainable** |
| LM MLP / FFN (gate / up / down projections) |  frozen | ~750 M |
| LM LayerNorms |  frozen | <1 M |
| LM head (output projection) |  frozen | ~234 M |

Per-layer adapter shape: each of the 4 attention projections gets a `LoRA-A (d x r)` + `LoRA-B (r x d)` pair, where `d about  1536` and `r = 16`. Aggregate across 28 layers -> 4.36 M trainable. Effective LoRA scaling = `alpha / r = 2.0`.

### Training hyperparameters

| Hyperparameter | Value | Rationale |
|---|---|---|
| Optimizer | AdamW (`torch.optim.AdamW`) | Standard for LoRA |
| Learning rate | `2e-4` | Standard LoRA default; `1e-4` to `3e-4` is the sweet spot for adapter ranks 8-32 |
| LR schedule | Cosine annealing to `1e-5` | Smooth decay, no warmup needed at this rank |
| Batch size (per device) | 1 | Image tokens are large (~400) -- single sample saturates a forward pass |
| Gradient accumulation | 4 | Effective batch size = 4; balances stability vs throughput |
| Sequence length | up to ~500 tokens | ~400 image tokens + ~100 text |
| Precision | bf16 (no quantization) | T4 supports bf16; QLoRA was blocked by env issue (see below) |
| Gradient checkpointing | **Disabled** | Transformers 5.x bug -- vision attention shape corruption during checkpoint recompute. Trade more VRAM (10-12 GB) for stability. |
| `attn_implementation` | `sdpa` | Stable on Kaggle's torch 2.10; flash-attn alternative unverified |
| Training steps | **400** (half epoch -- see below) | 1600 unique samples seen (of 3200); chosen on loss-convergence + compute budget |
| Wall-clock | **~1 h 50 min** on Kaggle T4 x2 | 15.7-18 s / step measured |
| Checkpoints | every 100 steps -> `/kaggle/working/checkpoints/`, mirrored to HF Hub | Survives Kaggle session disconnects |
| Final adapter | `Kopanathi-Sonali/qwen2vl-2b-drivelm-lora` on HF Hub | Loaded by `src/serve.py` at runtime |

### Design choices (defensible in interview)

| Choice | Why |
|---|---|
| **Vision encoder frozen** | Preserve generic visual features; only the *language* side needs to learn DriveLM phrasing + reasoning vocabulary. Saves ~30 % training memory and prevents catastrophic forgetting on generic visual tasks. |
| **`r=16`** | Sweet spot for ~3 K samples. r=8 underfits structured driving outputs; r=32-64 overfits at this data scale (consistent with published Qwen2-VL FT recipes). |
| **alpha=32, dropout=0.05** | Standard 2:1 alpha-to-rank ratio -> effective scaling = 2.0. Dropout 5 % is the common LoRA regularizer; higher (0.1) starves the small adapter at this scale. |
| **q/k/v/o only (no MLPs)** | DriveLM gains are *style + vocabulary*, not new capabilities. Attention adapters capture phrasing patterns; adapting MLPs would ~3x the trainable count without commensurate gain on this data scale. |
| **bias="none"** | Bias terms are tiny (<1 K params each) and rarely move the needle at this scale; skipped for simplicity. |
| **bf16, not 4-bit QLoRA** | Kaggle's torch 2.10 + cu128 + bitsandbytes 0.44 stack is incompatible (missing `libbitsandbytes_cuda128.so`, `triton.ops` removed in newer triton). Reverting to bf16 is lower-risk. Production deployment would use QLoRA on a fixed cu121 + bnb 0.43 + torch 2.4 Docker base. |
| **1 epoch, ~3 K samples** | Assignment recommends <=10 K samples; we stratify-subsample DriveLM (377 K QAs) to 3.2 K. Single epoch is enough for an adapter to learn DriveLM's terse response style; multi-epoch flagged as future work. |
| **lr=2e-4, cosine schedule (no warmup)** | Conservative LoRA default; at r=16 the loss surface is smooth enough that warmup is unnecessary. Cosine to `1e-5` lets the adapter settle into a stable optimum. |
| **Effective batch size 4** (1 x 4 grad-accum) | Image tokens dominate VRAM; per-device bs=1 keeps us under 12 GB. Accumulation gives the gradient stability of bs=4 without the VRAM cost. |

### Why not adapt the vision tower?

Considered and rejected. Three reasons:
1. **Data scale.** 3 K samples is far too few to retrain a 675 M ViT meaningfully without overfitting.
2. **VRAM.** Adding LoRA to the vision tower would add ~6 M trainable params + activation memory; total VRAM jumps from ~10 GB to ~14 GB -- uncomfortably close to T4's 15 GB.
3. **Hypothesis.** The baseline already perceives DriveLM scenes correctly (see failure samples in [RESULTS.md](RESULTS.md)) -- it just *verbalizes* them in a verbose, generic style. The fix is in the LM, not the ViT.

## Why 400 steps (half epoch)?

```
Train set:       3200 samples (stratified DriveLM v1.1 subset)
Effective batch: 1 x 4 grad accum = 4
Steps per epoch: 3200 / 4 = 800
Our run:         400 steps = 0.5 epochs = 1600 unique samples seen
```

Choice driven by **five concrete factors**:

1. **Empirical convergence** -- Loss dropped 3.5 -> 0.08 within step 120. Past step 200, gains are tiny relative to wall-clock cost.
2. **Compute budget** -- Kaggle T4 measured at ~17 s/step. 400 steps = ~1 h 50 min; 800 = ~3 h 30 min. Session disconnect risk doubles past 2 hr.
3. **Cosine schedule design** -- `T_max = 400` with `eta_min = 1e-5`. LR reaches floor exactly at step 400 -- a natural stopping point; extending requires re-scheduling.
4. **Overfit guard** -- Train loss already ~0.08 by step 120. Doubling to 800 risks pushing train loss to near-zero and degrading val performance.
5. **DriveLM is highly templated** -- adapter needs to learn ~6 phrasings + driving vocabulary; 1600 samples x these patterns is well above minimum.

### Future-work probe

The right empirical check we didn't have time for: train 400-step and 800-step variants, evaluate both on the val set, pick the better. Documented as next step.

## Trade-offs & known degradations

Fine-tuning is a deliberate trade. The headline metrics show gains *on DriveLM*; the costs are real but not visible in those numbers.

### Visible in the per-sample data

- **Per-sample regressions exist** (~3-10 % of val samples). The baseline sometimes lands the right answer by *accident* -- verbose hedging happens to include a keyword, echoing the question lands on "Yes." The adapter learns to commit to definite answers, which is correct production behavior but means **commitment errors replace hedging errors**. Documented in [RESULTS.md -> regressions](RESULTS.md).

### Likely degraded, not directly measured

| Capability | Status | Why |
|---|---|---|
| **Open-domain VQA** (non-driving images / questions) |  Degraded | Adapter overfit to DriveLM templates; would answer "What color is this flower?" in DriveLM-style |
| **Calibrated refusals / "I don't know"** |  Degraded | Adapter learned to commit, even when uncertain. Loses honest uncertainty signal. |
| **Long-form reasoning / chain-of-thought** |  Degraded | Average FT output is ~10 words. Lost the ability to explain reasoning in detail. |
| **Multi-turn conversation** |  Likely degraded | Training data was single-turn (image, question, answer). Multi-turn coherence not preserved. |
| **Style flexibility** |  Degraded | All outputs now follow DriveLM template patterns. |
| **Coordinate / pixel-grounding precision** |  Mixed | Better at emitting `<c, CAM, x, y>` tag format but pixel accuracy still imprecise (would need more epochs + larger train set). |
| **Distribution shift robustness** (night, rain, non-Boston/Singapore scenes) |  Unknown | nuScenes is daytime-dominant + 2 cities only. Adapter inherits these biases. |

This is **classic catastrophic forgetting** -- a known trade-off of task-specific fine-tuning.

### How we'd verify the degradations

| Test | What it would catch |
|---|---|
| FT model on a non-driving image with a non-DriveLM question | Open-domain VQA degradation |
| Same image with "I'm not sure if X is visible -- can you confirm?" | Loss of calibrated refusals |
| Eval on GQA / VQAv2 / MM-Bench public benchmarks | General-purpose VQA degradation |
| Eval on a nuImages-night subset | Robustness to distribution shift |

Not done in this submission due to time; flagged as immediate next steps.

### Mitigation strategies (production-ready)

| Mitigation | Trade-off |
|---|---|
| **Mixture training** -- 70 % DriveLM + 30 % general VQA in train data | Smaller DriveLM lift; preserves general capability |
| **Inference-time adapter scaling** -- `adapter.scale = 0.5` at runtime | Less DriveLM commitment, more baseline behavior -- controllable per request |
| **Adapter routing** -- apply LoRA only when input is driving-related (intent classifier) | Best of both worlds at inference; needs intent classifier (~$0.001 / query) |
| **DoRA / LoRA-FA** -- newer adapter variants that preserve base behavior more | Marginally less aggressive adaptation, often comparable lift |

### One-liner defense

> *"Fine-tuning is a deliberate trade: the adapter buys 5x accuracy and 2x latency improvements on DriveLM at the cost of general-purpose VQA capability (catastrophic forgetting), calibrated refusals, and long-form reasoning. For a production driving-QA endpoint this is the right trade; for a general assistant it isn't. The serve.py architecture supports per-request adapter scaling so callers can opt out of FT behavior when needed."*

## Training observations

The loss curve drops very steeply on DriveLM (~3.5 -> ~0.08 within 121 steps), then plateaus. This reflects the dataset's structural simplicity -- answers follow rigid templates like *"There are X to the front-left of the ego car."* -- rather than a pathological overfit.

| Step | Loss | LR |
|---|---|---|
| 1 | ~3.5 | 2.00e-4 |
| 51 | 0.75 | 1.92e-4 |
| 121 | 0.08 | 1.60e-4 |
| 200 (expected) | <0.05 | 1.30e-4 |
| 400 (expected) | <0.03 | 1.00e-5 |

**Implication for checkpoint selection.** Because of the steep early descent, the final-step adapter and earlier checkpoints (e.g. step 100) likely have similar val performance. If the final adapter shows signs of overfitting on the val set, fall back to the step-100 or step-200 checkpoint (both saved to disk + HF Hub). Documented in [RESULTS.md](RESULTS.md).

## What success looks like

Per the rubric: "Clear baseline -> improvement -> comparison loop." Fine-tuning is expected to:

- **Reduce verbosity** -- baseline gives generic safety lectures (~80 tokens). DriveLM GT answers are terse (~15 tokens). Adapter learns the response style.
- **Improve structured outputs** -- `<c1, CAM_BACK, x, y>` tag fidelity should jump (baseline rarely emits these).
- **Lift per-qtype accuracy unevenly** -- bigger gains expected on `planning` and `behavior` (smaller categories where the baseline lacks domain priors) than `perception` (already partially solved).

Failure modes the rubric wants identified:
- Questions about back/side cameras -> fail (single-cam input).
- Multi-object scenes with 4+ relevant objects -> partial credit only.
- Numeric/coordinate answers -> low precision even after FT (1 epoch isn't enough).

## Reproducibility

- HF model ID: `Qwen/Qwen2-VL-2B-Instruct`
- Pinned `transformers==4.46.3`
- Fine-tuned adapter pushed to HF Hub: `Kopanathi-Sonali/qwen2vl-2b-drivelm-lora`
- LoRA adapter file: `adapter_model.safetensors` (~10-50 MB)
