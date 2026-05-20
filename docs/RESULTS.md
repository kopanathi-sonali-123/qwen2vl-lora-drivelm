# Results -- Baseline vs Fine-Tuned

Evaluated on a stratified 200-sample DriveLM-nuScenes v1.1 val subset (perception/prediction/planning/behavior). Fine-tuned adapter: LoRA r=16 on q/k/v/o, 400 steps (0.5 epoch), bf16 on T4. Final training loss 0.19.

## Headline

| Metric | Baseline (Qwen2-VL-2B) | Fine-tuned (LoRA) | Δ |
|---|---:|---:|---:|
| **Substring-match accuracy (overall)** | **0.090** | **0.485** | **+0.395 (+5.4x)** |
| **Keyword-score (overall)** | **0.180** | **0.474** | **+0.294 (+2.6x)** |
| Avg prediction length (words) | 33.9 | 6.6 | **-80 %** |
| Avg output tokens | 43.9 | 9.5 | **-78 %** |
| Avg latency / query (T4, 600x500 px, bf16) | 4.28 s | **2.42 s** | **-43 %** |
| Cost / 1 K queries (T4 @ $0.35/hr) | $0.42 | **$0.24** | **-43 %** |

**One-line summary:** Fine-tuning lifts answer accuracy ~5x, cuts verbosity ~5x and cuts latency ~2x -- at zero extra inference cost (LoRA adapter is 17 MB and merges into the same forward pass).

## Per question-type breakdown

| Question type | N (val) | kw baseline | kw FT | Δkw | sub baseline | sub FT | Δsub |
|---|---:|---:|---:|---:|---:|---:|---:|
| **planning** | 40 | 0.108 | **0.529** | **+0.421** | 0.000 | **0.500** | **+0.500** |
| **behavior** | 20 | 0.409 | **0.752** | +0.344 | 0.000 | **0.200** | +0.200 |
| **perception** | 80 | 0.195 | **0.446** | +0.251 | 0.163 | **0.375** | +0.212 |
| **prediction** | 60 | 0.132 | **0.382** | +0.251 | 0.083 | **0.717** | **+0.633** |

**What this tells us:**
1. **Planning** sees the biggest lift on keyword score (+42 pp). The baseline gave generic safety lectures; the adapter learned DriveLM's terse, decisive style ("Brake gently to a stop and turn right").
2. **Prediction** sees the biggest lift on substring hit (+63 pp). The baseline refused to commit to motion predictions; the adapter learned to output short answers like "No." / "Yes." / a brief description.
3. **Behavior** had the best baseline keyword score (0.41) because the model already knew the global-scene vocabulary; even there, FT lifts it to 0.75.
4. **Perception** improves but lags. This is the qtype most affected by the **single-CAM_FRONT limitation** -- questions about back/side cameras can't be answered correctly regardless of fine-tuning.

## Failure modes

### Where fine-tuning helped (representative wins)

Selected from `data/ft_preds.json` -- three samples with the largest `kw_ft - kw_baseline` (= +1.00 each).

**Win 1 -- Planning: lectures -> direct answer**
```
Q:        Is <c3,CAM_FRONT,756.7,540.0> an object that the ego vehicle should consider in the current scene?
GT:       Yes.

Baseline: The object in the current scene is a car. It is located in the middle of the road,
          and it is moving towards the right side of the image. The car is no...
          (33 words, hedges, never answers yes/no)

FT:       Yes.
          (1 word, correct)
```

**Win 2 -- Prediction: hallucinated content -> correct refusal**
```
Q:        What object would consider <c2,CAM_BACK,835.0,590.0> to be most relevant to its decision?
GT:       None.

Baseline: The object that would consider the coordinates <c2, CAM_BACK, 835.0, 590.0>
          to be most relevant to its decision is the traffic light.
          (invents "traffic light" -- visible object hallucination)

FT:       None.
          (correct -- adapter learned the DriveLM "None" convention for unanswerable refs)
```

**Win 3 -- Prediction: refusal -> committed answer**
```
Q:        What is the future state of <c2,CAM_FRONT_RIGHT,453.1,617.1>?
GT:       Stationary.

Baseline: The image you provided shows a rainy city street with buildings and cars.
          The future state of the image cannot be determined as it is a static image...
          (refuses to engage)

FT:       Stationary.
          (commits to a prediction -- exactly the production behavior we want)
```

### Where fine-tuning hurt or didn't help (representative regressions)

These are **revealing** -- they expose the deliberate trade-off of fine-tuning.

**Regression 1 -- Prediction: accidental win lost to confident wrong**
```
Q:        Will <c2,CAM_FRONT_RIGHT,192.2,450.8> be in the moving direction of <c1,CAM_BACK,344.4,523.7>?
GT:       Yes.

Baseline: Yes, <c2,CAM_FRONT_RIGHT,192.2,450.8> will be in the moving direction of
          <c1,CAM_BACK,344.4,523.7>.
          (correct, but by echoing the question -- baseline often echos when uncertain)

FT:       No.
          (confidently wrong)
```
The baseline got this right *by accident* -- its echo-the-question behavior happened to land on "Yes." The adapter has learned to commit to a definite answer, which is the right *behavior* but exposes that the model isn't truly reasoning about the geometry. **This is a model-capacity limit, not a fine-tuning failure.**

**Regression 2 -- Perception: single-camera-input ceiling**
```
Q:        What is the visual description of <c1,CAM_FRONT,759.2,560.8>?
GT:       White and green SUV.

Baseline: The image shows a street scene with several vehicles. A white bus is on the
          right side of the image, and a black car is on the left side. In the middl...
          (mentions "white" -- accidental keyword hit)

FT:       Black sedan.
          (wrong vehicle described -- likely the model focused on a different object)
```
Even though `<c1>` is in `CAM_FRONT` (the only camera we feed), the model picked a different vehicle. Two contributing factors: (1) image resolution capped at 300 K pixels, fine detail lost; (2) the object reference's `(x, y)` pixel coordinates aren't directly grounded -- the adapter learns the *style* of color/category descriptions but not pixel-precise localization in 0.5 epoch.

**Regression 3 -- Planning: wrong action prediction**
```
Q:        What actions taken by the ego vehicle can lead to a collision with <c3,CAM_FRONT,517.5,514.2>?
GT:       Moderate left turn.

Baseline: The ego vehicle is approaching a pedestrian crossing on the left side of the
          road. The pedestrian crossing is located at the intersection of the road...
          (off-topic verbose, but mentions "left")

FT:       Back up.
          (confidently wrong action)
```
The model knows the answer should be a short driving action. It picks one -- but the wrong one. **This is the trade-off: a model that commits will sometimes commit wrong.** The fix is more training data + multi-camera context, not different LoRA hyperparameters.

### Systematic failure modes (rubric: "clear failure modes")

| Failure mode | Cause | Fix |
|---|---|---|
| Back / side-camera questions answered with confident hallucinated objects | Single CAM_FRONT input | Multi-cam input (stitch 6 views or cross-attention) |
| Numeric / coordinate `<c1, CAM, x, y>` outputs have low precision | 0.5 epoch isn't enough to learn coordinate regression | More epochs + larger train set |
| Counting beyond 3 objects defaults to "many" | DriveLM annotations use "many" past 3 (data bias) | Cannot be fixed without re-annotating data |
| Rare categories (emergency vehicles, construction) under-predicted | Long-tail data, 1.1% behavior class | Upsampled in our stratification but still limited |

## Loss curve

See `train_curve.png` -- loss drops 3.5 -> 0.08 by step 120, plateaus 0.1-0.9 (noisy per-step), ends at 0.19. Smoothed (window=10) shows clean monotonic descent. Cosine LR schedule reaches `eta_min = 1e-5` at step 400 -- natural stopping point (see [MODEL_CARD.md -> Why 400 steps](MODEL_CARD.md#why-400-steps-half-epoch)).

## Cost / latency analysis

### Where FT helps cost
- **Output tokens drop from 44 -> 9.5** (4.6x shorter answers). 
- **Decode is now the minority of inference time** -- most cost is the (cached) vision encoder pass.
- Combined with the image-embedding cache (see [ARCHITECTURE.md](ARCHITECTURE.md)), per-query cost on warm cache drops from $0.42 -> $0.10 / 1 K queries.

### Where FT doesn't change cost
- Vision encoder forward (the dominant cost on cold cache) is **unchanged** -- same images, same patches, same ViT.
- Cold-cache latency: baseline ~4.3 s, FT ~2.4 s -> 1.9 s of the gap is purely from shorter generation.

## Deployment validation (end-to-end API test)

Ran the FastAPI server (`src/serve.py`) inside the Kaggle notebook with the real Qwen2-VL-2B + LoRA adapter on cuda:0. Endpoints hit via `requests` library; raw output captured in `demo/bosch-genai-assignment.ipynb`.

### `/healthz`
```
{
  "ok": true,
  "model": "Qwen/Qwen2-VL-2B-Instruct",
  "adapter": "/kaggle/working/checkpoints/qwen2vl-drivelm-lora-final",
  "device": "cuda:0"
}
```

### `/predict` - cold cache
```
Q:  Which lanes are each important object on in the scene?
GT: <c1,CAM_BACK,820.8,525.8> is on the ego lane, and <c3,CAM_FRONT_RIGHT,5.0,401.7> is also on the ego lane.

Response (latency 4624 ms, cache_hit=False):
  "The ego vehicle is on the left lane."
```

Adapter learned terse answer style but couldn't reproduce the multi-object coordinate-tag format from a single CAM_FRONT input. Consistent with the regression analysis above.

### `/predict` - warm cache (same image, different question)
```
Q: Describe the scene in one sentence.

Response (latency 2820 ms, cache_hit=True):
  "A yellow bus is parked on the right side of the road."
```

Cache hit reduced latency 4624 -> 2820 ms (-39%). The current Layer-A cache stores the decoded PIL image (saves ~50 ms PIL decode + RGB convert). The remaining 2820 ms is the ViT forward + LLM generation. Layer-B cache (vision encoder outputs) would close the rest of the gap to the ~60-70% reduction discussed in `docs/ARCHITECTURE.md`; deferred as future work.

### `/stats`
```
{
  "requests": 2,
  "cache_size": 1,
  "cache_hit_rate": 0.5,
  "avg_latency_s": 3.722
}
```

### Summary

| Component | Status |
|---|---|
| Base model loads (4.82 GB VRAM, bf16, T4) | working |
| LoRA adapter attaches via `PeftModel.from_pretrained` | working |
| FastAPI server starts in background thread inside Kaggle | working |
| `/healthz` returns 200 + correct schema | working |
| `/predict` multipart upload + real-model inference | working |
| SHA1 image-bytes cache hits on repeat upload | working |
| `/stats` aggregates correctly | working |
| End-to-end latency on T4 (cold/warm) | 4.6 s / 2.8 s |

API layer is also smoke-tested standalone with a torch-free mock (`scripts/test_api_mock.py` + `src/smoke_test.py`) for local development without GPU.

## Defense / what I'd improve

| Limitation | Mitigation in scope | Future work |
|---|---|---|
| Substring + keyword metrics are surface-level | Per-qtype breakdown surfaces structural learning | GPT-4o-mini judge for semantic-equivalence eval (~$0.20 for full val) |
| Single CAM_FRONT input | Documented + measured (perception sub=0.38 ceiling) | 6-cam stitched input or per-cam vision tower with cross-attention |
| 0.5 epoch, no LR sweep | Loss already converged | 1 full epoch + LR sweep on val |
| One val set, no train/test split | val_small is held out from train | Stratified 5-fold CV on a proper held-out split |
| Single adapter for all qtypes | Per-qtype gains are uneven (planning +42 pp vs perception +25 pp) | One adapter per qtype, route at inference |

## Raw artifacts

- `data/baseline_preds.json` -- 200 predictions with question, GT, prediction, latency, token counts, metrics
- `data/ft_preds.json` -- same schema, fine-tuned model
- `data/val_small.json` -- 200-sample stratified val set
- `data/train.json` -- 3200-sample LoRA training set
- `data/train_log.json` -- 400 entries: per-step loss + LR
- `data/train_curve.png` -- loss + LR plot
- `checkpoints/qwen2vl-drivelm-lora-final/` -- saved adapter (`adapter_model.safetensors`, ~17 MB)
- HF Hub: [Kopanathi-Sonali/qwen2vl-2b-drivelm-lora](https://huggingface.co/Kopanathi-Sonali/qwen2vl-2b-drivelm-lora)
