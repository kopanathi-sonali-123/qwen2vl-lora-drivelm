"""Evaluate baseline OR fine-tuned Qwen2-VL-2B on DriveLM val_small (200 samples).

Usage:
    python src/eval.py --out data/baseline_preds.json
    python src/eval.py --adapter checkpoints/qwen2vl-drivelm-lora-final \
                       --out data/ft_preds.json

Reports per-sample latency, token counts, and per-qtype substring / keyword metrics.
"""
from __future__ import annotations
import argparse, json, re, time
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
MIN_PIX  = 128 * 28 * 28
MAX_PIX  = 384 * 28 * 28


def load_model(adapter_path: str | None = None):
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=MIN_PIX, max_pixels=MAX_PIX
    )
    return model, processor


@torch.inference_mode()
def predict(model, processor, question: str, image_path: str,
            max_new_tokens: int = 64):
    img = Image.open(image_path).convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text",  "text": question},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    dt = time.perf_counter() - t0
    n_in  = inputs.input_ids.shape[1]
    n_out = out.shape[1] - n_in
    pred = processor.batch_decode(out[:, n_in:], skip_special_tokens=True)[0]
    return pred.strip(), dt, n_in, n_out


# ---------- metrics ----------
_STOP = {"the","a","an","is","are","to","of","in","on","at","ego","car",
         "there","and","one","two","many"}

def _normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def keyword_score(pred: str, gt: str) -> float:
    """Fraction of GT content words present in prediction."""
    gt_words = [w for w in _normalize(gt).split() if w not in _STOP and len(w) > 2]
    if not gt_words: return 0.0
    pred_n = _normalize(pred)
    return sum(1 for w in gt_words if w in pred_n) / len(gt_words)


def substring_hit(pred: str, gt: str) -> int:
    """1 if normalized GT is a substring of normalized prediction."""
    return int(_normalize(gt) in _normalize(pred))


def evaluate(records, model, processor):
    results = []
    for r in tqdm(records, desc="eval"):
        try:
            pred, lat, n_in, n_out = predict(model, processor, r["question"], r["image"])
        except Exception as e:
            pred, lat, n_in, n_out = f"<ERR:{e}>", 0, 0, 0
        results.append({
            **{k: r[k] for k in ("question", "answer", "qtype", "frame_token")},
            "pred":         pred,
            "latency_s":    lat,
            "n_in":         n_in,
            "n_out":        n_out,
            "keyword_score": keyword_score(pred, r["answer"]),
            "substring_hit": substring_hit(pred, r["answer"]),
        })
    return results


def report(results):
    print(f"\nOVERALL  kw={np.mean([r['keyword_score'] for r in results]):.3f}  "
          f"sub={np.mean([r['substring_hit'] for r in results]):.3f}")
    lats = [r["latency_s"] for r in results if r["latency_s"] > 0]
    print(f"LATENCY  mean={np.mean(lats):.2f}s  p50={np.percentile(lats, 50):.2f}s  "
          f"p95={np.percentile(lats, 95):.2f}s")
    print(f"TOKENS   n_in_avg={np.mean([r['n_in'] for r in results]):.0f}  "
          f"n_out_avg={np.mean([r['n_out'] for r in results]):.0f}")
    by_q = defaultdict(list)
    for r in results: by_q[r["qtype"]].append(r)
    print("\nPER QTYPE:")
    for qt, rs in sorted(by_q.items()):
        print(f"  {qt:<12} n={len(rs):3d}  "
              f"kw={np.mean([r['keyword_score'] for r in rs]):.3f}  "
              f"sub={np.mean([r['substring_hit'] for r in rs]):.3f}  "
              f"pred_len={np.mean([len(r['pred'].split()) for r in rs]):.0f}w  "
              f"gt_len={np.mean([len(r['answer'].split()) for r in rs]):.0f}w")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="data/val_small.json")
    ap.add_argument("--adapter", default=None,
                    help="Path to LoRA adapter (omit for baseline)")
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    with open(args.val) as f:
        records = json.load(f)
    print(f"loaded {len(records)} eval records")

    model, processor = load_model(args.adapter)
    results = evaluate(records, model, processor)

    with open(args.out, "w") as f: json.dump(results, f)
    report(results)
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
