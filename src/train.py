"""LoRA fine-tune Qwen2-VL-2B on DriveLM-nuScenes v1.1.

Usage:
    python src/train.py \\
        --train data/train.json \\
        --out checkpoints/qwen2vl-drivelm-lora \\
        --steps 400 --grad-accum 4 --lr 2e-4

Design choices (see docs/MODEL_CARD.md for full defense):
- bf16, no quantization (Kaggle torch 2.10 + bnb 0.44 cu128 incompatible)
- LoRA on text attention only (q/k/v/o); vision encoder frozen
- r=16, alpha=32, dropout=0.05 (sweet spot for ~3k samples)
- gradient checkpointing + bs1 + grad_accum=4 → ~10 GB peak on T4
"""
from __future__ import annotations
import argparse, json
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
MIN_PIX  = 128 * 28 * 28
MAX_PIX  = 384 * 28 * 28
IGNORE   = -100


class DriveLMDataset(Dataset):
    def __init__(self, records, processor):
        self.records = records
        self.processor = processor

    def __len__(self): return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["image"]).convert("RGB")
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text",  "text": r["question"]},
            ]},
            {"role": "assistant", "content": r["answer"]},
        ]
        full_text   = self.processor.apply_chat_template(messages, tokenize=False)
        prompt_text = self.processor.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)

        full_enc   = self.processor(text=[full_text],   images=[img], return_tensors="pt")
        prompt_enc = self.processor(text=[prompt_text], images=[img], return_tensors="pt")

        input_ids      = full_enc.input_ids[0]
        attention_mask = full_enc.attention_mask[0]
        labels         = input_ids.clone()
        labels[:prompt_enc.input_ids.shape[1]] = IGNORE

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
            "pixel_values":   full_enc.pixel_values,
            "image_grid_thw": full_enc.image_grid_thw,
        }


def make_collate(processor):
    pad_id = processor.tokenizer.pad_token_id or 0
    def collate(batch):
        L = max(b["input_ids"].shape[0] for b in batch)
        def pad(t, val):
            if t.shape[0] < L:
                return torch.cat([t, torch.full((L - t.shape[0],), val, dtype=t.dtype)])
            return t
        return {
            "input_ids":      torch.stack([pad(b["input_ids"], pad_id)      for b in batch]),
            "attention_mask": torch.stack([pad(b["attention_mask"], 0)      for b in batch]),
            "labels":         torch.stack([pad(b["labels"], IGNORE)         for b in batch]),
            "pixel_values":   torch.cat  ([b["pixel_values"]   for b in batch], dim=0),
            "image_grid_thw": torch.cat  ([b["image_grid_thw"] for b in batch], dim=0),
        }
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train",      default="data/train.json")
    ap.add_argument("--out",        default="checkpoints/qwen2vl-drivelm-lora")
    ap.add_argument("--steps",      type=int,   default=400)
    ap.add_argument("--grad-accum", type=int,   default=4)
    ap.add_argument("--lr",         type=float, default=2e-4)
    ap.add_argument("--r",          type=int,   default=16)
    ap.add_argument("--alpha",      type=int,   default=32)
    args = ap.parse_args()

    print("loading model...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16,
        device_map="auto", attn_implementation="sdpa",
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=MIN_PIX, max_pixels=MAX_PIX
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    with open(args.train) as f:
        records = json.load(f)
    print(f"train records: {len(records)}")

    ds = DriveLMDataset(records, processor)
    loader = DataLoader(ds, batch_size=1, collate_fn=make_collate(processor),
                        num_workers=0, shuffle=True)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    model.train()
    pbar = tqdm(total=args.steps, desc="train")
    step, acc_loss = 0, 0.0
    optim.zero_grad()
    for micro_step, batch in enumerate(loader):
        batch = {k: v.to(model.device) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss / args.grad_accum
        loss.backward()
        acc_loss += loss.item()
        if (micro_step + 1) % args.grad_accum == 0:
            optim.step(); optim.zero_grad()
            step += 1; pbar.update(1)
            if step % 20 == 0:
                pbar.set_postfix(loss=f"{acc_loss:.4f}")
                acc_loss = 0.0
            if step >= args.steps:
                break
    pbar.close()

    model.save_pretrained(args.out)
    print(f"saved adapter to {args.out}")


if __name__ == "__main__":
    main()
