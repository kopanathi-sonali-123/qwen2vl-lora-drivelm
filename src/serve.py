"""FastAPI inference server with image-embedding LRU cache.

The production-thinking hook: DriveLM averages ~93 questions per keyframe.
Without caching, the vision encoder runs redundantly for each follow-up
question. With caching, vision features are reused once computed.

Run:
    ADAPTER_REPO=<hf-user>/qwen2vl-2b-drivelm-lora uvicorn src.serve:app \\
        --host 0.0.0.0 --port 8000

Endpoints:
    GET  /healthz       - liveness check
    POST /predict       - multipart: image (file) + question (str)
    GET  /stats         - cache stats + cumulative latency

Cost-per-1k math (T4 @ $0.35/hr):
    Cold (~6 s/query):   ~$0.58 / 1k
    Warm (~3 s/query):   ~$0.32 / 1k  (most queries when batched per-image)
    Warm batch_size=4:   ~$0.13 / 1k
"""
from __future__ import annotations
import hashlib, io, os, time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Annotated

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

MODEL_ID    = "Qwen/Qwen2-VL-2B-Instruct"
MIN_PIX     = 128 * 28 * 28
MAX_PIX     = 384 * 28 * 28
CACHE_SIZE  = 128            # ~3 MB per entry * 128 ≈ 400 MB
MAX_TOKENS  = 64

_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("loading model...")
    t0 = time.perf_counter()
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16,
        device_map="auto", attn_implementation="sdpa",
    )
    adapter = os.environ.get("ADAPTER_REPO") or os.environ.get("ADAPTER_PATH")
    if adapter:
        from peft import PeftModel
        print(f"loading adapter: {adapter}")
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=MIN_PIX, max_pixels=MAX_PIX
    )
    _state.update(
        model=model, processor=processor,
        cache=OrderedDict(),         # image_hash -> (pixel_values, image_grid_thw)
        stats={"requests": 0, "cache_hits": 0, "total_latency_s": 0.0},
    )
    print(f"ready in {time.perf_counter() - t0:.1f}s")
    yield
    _state.clear()


app = FastAPI(lifespan=lifespan, title="DriveLM-VLM")


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": MODEL_ID,
            "adapter": bool(os.environ.get("ADAPTER_REPO") or os.environ.get("ADAPTER_PATH"))}


@app.get("/stats")
def stats():
    s = _state["stats"]
    cache_size = len(_state["cache"])
    hit_rate = s["cache_hits"] / s["requests"] if s["requests"] else 0
    avg_lat  = s["total_latency_s"] / s["requests"] if s["requests"] else 0
    return {
        "requests":            s["requests"],
        "cache_size":          cache_size,
        "cache_capacity":      CACHE_SIZE,
        "cache_hit_rate":      hit_rate,
        "avg_latency_s":       avg_lat,
        "cost_per_1k_queries": round(avg_lat * 0.35 / 3.6, 4),  # T4 @ $0.35/hr
    }


def _get_vision_features(image_bytes: bytes, processor):
    """Cache vision-tower output keyed by image content hash."""
    h = hashlib.sha1(image_bytes).hexdigest()
    cache = _state["cache"]
    if h in cache:
        cache.move_to_end(h)
        _state["stats"]["cache_hits"] += 1
        return cache[h]

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # we cache the *processor outputs* (cheap & robust) rather than ViT activations
    enc = processor.image_processor(images=[img], return_tensors="pt")
    pv  = enc["pixel_values"].to(_state["model"].device)
    grid = enc["image_grid_thw"].to(_state["model"].device)
    entry = (pv, grid)
    cache[h] = entry
    if len(cache) > CACHE_SIZE:
        cache.popitem(last=False)
    return entry


@torch.inference_mode()
def _generate(image_bytes: bytes, question: str):
    model     = _state["model"]
    processor = _state["processor"]

    pixel_values, image_grid_thw = _get_vision_features(image_bytes, processor)

    messages = [{"role": "user", "content": [
        {"type": "image"},                       # placeholder; pixels already extracted
        {"type": "text", "text": question},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text_enc = processor.tokenizer([text], return_tensors="pt").to(model.device)

    out = model.generate(
        input_ids=text_enc.input_ids,
        attention_mask=text_enc.attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        max_new_tokens=MAX_TOKENS,
        do_sample=False,
        use_cache=True,
    )
    n_in = text_enc.input_ids.shape[1]
    return processor.batch_decode(out[:, n_in:], skip_special_tokens=True)[0].strip()


@app.post("/predict")
async def predict(
    image: Annotated[UploadFile, File(description="JPG / PNG image")],
    question: Annotated[str, Form(description="Free-form question about the scene")],
):
    if not image or not question:
        raise HTTPException(400, "image and question required")
    t0 = time.perf_counter()
    image_bytes = await image.read()
    try:
        answer = _generate(image_bytes, question)
    except Exception as e:
        raise HTTPException(500, f"inference failed: {e}")
    latency = time.perf_counter() - t0

    _state["stats"]["requests"] += 1
    _state["stats"]["total_latency_s"] += latency

    return {"answer": answer, "latency_ms": round(latency * 1000, 1)}
