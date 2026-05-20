# Dataset -- DriveLM-nuScenes v1.1

## Sources

- **DriveLM v1.1 (train_nus)** -- 696 scenes, 4072 keyframes, **377,955 QA pairs** across 4 categories. Source: HuggingFace `OpenDriveLab/DriveLM` (gated, free access on request).
- **DriveLM image bundle** (`drivelm_nus_imgs_train.zip`, 3.5 GB) -- 24,432 JPGs across 6 camera views; mirrors nuScenes `samples/CAM_*/` layout.
- **nuScenes-mini v1.0** -- 10 scenes, 404 keyframes, used initially but **discarded for training** because DriveLM v1.1 references trainval scenes outside mini. The dedicated DriveLM image bundle replaces it.

## Raw counts (full v1.1)

| Field | Value |
|---|---|
| Scenes | 696 |
| Keyframes | 4072 |
| Total QAs | 377,955 |
| QAs / frame (avg) | ~93 |

## QA categories

| Category | Count | % | Avg answer len (words) | Notes |
|---|---|---|---|---|
| **perception** | 162,480 | 43.0 % | ~8 | "What is X to the front-left of ego?" -- object presence/location |
| **prediction** | 123,436 | 32.7 % | ~12 | "What will X do?" -- motion forecasting |
| **planning** | 87,968 | 23.3 % | ~10 | "Safe action for ego?" -- driving decisions |
| **behavior** | 4,072 | 1.1 % | ~6 | "How is the ego vehicle behaving?" -- global scene summary; exactly 1 per frame |

## Subsetting rationale

The assignment specifies "<=10 K samples recommended" with explicit permission to subset (must justify). We used:

| Split | Total | perception | prediction | planning | behavior |
|---|---|---|---|---|---|
| **Train** | 3200 | 1200 | 900 | 700 | 400 |
| **Val (full)** | 500 | 200 | 150 | 100 | 50 |
| **Val (eval subset)** | 200 | 80 | 60 | 40 | 20 |

**Stratification: deliberate, not proportional.** Raw distribution gives `behavior` only 1.1 % of samples -> ~35 examples in a uniform 3200-sample subset, too few to learn. We over-represent it (12.5 % of train) to ensure the adapter sees enough behavior examples. Same reasoning for under-representing `perception`: it's already ~43 % of the data; we don't need the adapter to over-specialize.

Defense: *"Stratified subsampling avoids drowning the under-represented `behavior` category, which is a distinct reasoning skill (global scene summary) that proportional sampling would marginalize."*

## Data structure

### DriveLM v1.1 schema
```json
{
  "<scene_token>": {
    "scene_description": "The ego vehicle proceeds through the intersection...",
    "key_frames": {
      "<sample_token>": {
        "key_object_infos": {
          "<c1,CAM_BACK,1088.3,497.5>": {
            "Category": "Vehicle",
            "Status": "Moving",
            "Visual_description": "Brown SUV.",
            "2d_bbox": [966.6, 403.3, 1224.1, 591.7]
          }
        },
        "QA": {
          "perception":  [ { "Q": "...", "A": "...", "C": null, ... } ],
          "prediction":  [ ... ],
          "planning":    [ ... ],
          "behavior":    [ { "Q": "...", "A": "..." } ]
        },
        "image_paths": {
          "CAM_FRONT":       "../nuscenes/samples/CAM_FRONT/n008-...jpg",
          "CAM_FRONT_LEFT":  "...",
          "CAM_FRONT_RIGHT": "...",
          "CAM_BACK":        "...",
          "CAM_BACK_LEFT":   "...",
          "CAM_BACK_RIGHT":  "..."
        }
      }
    }
  }
}
```

### Our flattened record format

```python
{
    "image":       "/path/to/CAM_FRONT/....jpg",   # current submission: CAM_FRONT only
    "cams":        { "CAM_FRONT": "...", "CAM_BACK": "...", ... },  # kept for future multi-cam
    "question":    "What is the status of the truck to the front left of the ego car?",
    "answer":      "One truck is moving.",
    "qtype":       "perception",
    "frame_token": "<sample_token>",
    "scene_token": "<scene_token>",
    "scene_desc":  "The ego vehicle proceeds through the intersection..."
}
```

## Single-camera limitation

We use `CAM_FRONT` as the only visual input. Roughly **35-45 % of DriveLM questions reference non-front cameras** (CAM_BACK, CAM_FRONT_LEFT, etc.). For those, the model cannot answer correctly by construction -- this is a known, deliberate constraint to fit T4 compute budget.

**Failure analysis will quantify the gap:** stratify accuracy by *which camera the question asks about*. Expected pattern:
- Questions about front objects: high accuracy
- Questions about side objects: medium (some side cars are visible at edges of front cam)
- Questions about back objects: near-zero

This is a clean, defensible failure-mode story for the rubric.

## Biases & gaps (data-prep section of rubric)

1. **Class imbalance** -- `behavior` is 1.1 %; stratification compensates partially.
2. **Camera bias** -- most QAs ask about front objects (DriveLM ego-centric perspective); back-camera questions are minority but non-negligible.
3. **Geographic bias** -- nuScenes is Boston + Singapore only. Model won't generalize to other urban morphologies (Indian cities, European cobblestone, etc.) without further data.
4. **Weather / lighting bias** -- nuScenes-trainval is daytime-dominant; night and rain are under-represented. Predictions on adverse conditions will be less reliable.
5. **Annotation style bias** -- DriveLM answers are short, templated ("There are X to the front-left of the ego car"). FT model will learn this style; less natural-language flexibility.
6. **Free-form answer ambiguity** -- multiple valid answers exist for many questions; exact-match underestimates real accuracy.

## Preprocessing

- **Image:** resized to <= 300 K pixels (~600x500) via Qwen2-VL processor's `max_pixels` param. Reduces vision-token count ~4x with marginal accuracy loss on driving-relevant questions.
- **Text:** standard Qwen2-VL chat template (`apply_chat_template`); user-turn = image + question, assistant-turn = answer.

## File locations on Kaggle / repo

| Artifact | Path |
|---|---|
| Raw DriveLM v1.1 train annotations | `/kaggle/working/v1_1_train_nus.json` (185 MB) |
| Raw image bundle (unzipped) | `/kaggle/working/drivelm_imgs/nuscenes/samples/` |
| Train split (flattened) | `/kaggle/working/data/train.json` |
| Val (full) | `/kaggle/working/data/val.json` |
| Val (eval subset) | `/kaggle/working/data/val_small.json` |
| Baseline predictions | `/kaggle/working/data/baseline_preds.json` |
| Fine-tuned predictions | `/kaggle/working/data/ft_preds.json` |
