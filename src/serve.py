"""FastAPI inference server for DriveLM VLM (Qwen2-VL-2B + LoRA adapter).

Endpoints:
    GET  /healthz   - liveness + adapter status
    POST /predict   - multipart: image (file) + question (str) -> {answer, latency_ms}
    GET  /stats     - request count + avg latency + cache hit rate
    GET  /docs      - FastAPI auto-generated OpenAPI docs

Run locally:
    pip install -r requirements.txt
    ADAPTER_REPO=Kopanathi-Sonali/qwen2vl-2b-drivelm-lora \\
        uvicorn src.serve:app --host 0.0.0.0 --port 8000

Test:
    curl -X POST localhost:8000/predict \\
        -F "image=@samples/test.jpg" \\
        -F "question=What is the status of the vehicle in front of the ego car?"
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
MIN_PIX     = 128 * 28 * 28      # ≈ 100 K pixels
MAX_PIX     = 384 * 28 * 28      # ≈ 300 K pixels (~600×500)
CACHE_SIZE  = 128                # bytes-keyed cache; ~16 MB total
MAX_TOKENS  = 64

_state: dict = {}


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
        model=model, processor=processor, adapter=adapter,
        cache=OrderedDict(),   # sha1(image_bytes) -> PIL.Image (small, ~16 MB total at 600x500)
        stats={"requests": 0, "cache_hits": 0, "total_latency_s": 0.0},
    )
    print(f"ready in {time.perf_counter() - t0:.1f}s; adapter={adapter or 'baseline'}")
    yield
    _state.clear()


app = FastAPI(lifespan=lifespan, title="DriveLM-VLM",
              description="Vision-Language QA for driving scenes (Qwen2-VL-2B + LoRA)")


# ---------- endpoints ----------

@app.get("/healthz")
def healthz():
    """Liveness probe — returns ok + model + adapter status."""
    return {
        "ok": True,
        "model": MODEL_ID,
        "adapter": _state.get("adapter") or None,
        "device": str(next(_state["model"].parameters()).device) if _state else "loading",
    }


@app.get("/stats")
def stats():
    """Runtime stats: requests, cache hit rate, avg latency, estimated cost."""
    s = _state["stats"]
    n = s["requests"]
    hit_rate = s["cache_hits"] / n if n else 0
    avg_lat  = s["total_latency_s"] / n if n else 0
    return {
        "requests":            n,
        "cache_size":          len(_state["cache"]),
        "cache_capacity":      CACHE_SIZE,
        "cache_hit_rate":      round(hit_rate, 3),
        "avg_latency_s":       round(avg_lat, 3),
        "cost_per_1k_queries": round(avg_lat * 0.35 / 3.6, 4),   # T4 @ $0.35/hr
    }


# ---------- image cache ----------

def _get_or_cache_image(image_bytes: bytes) -> tuple[Image.Image, bool]:
    """Return (PIL Image, hit). Caches *decoded* PIL images keyed by bytes hash."""
    h = hashlib.sha1(image_bytes).hexdigest()
    cache = _state["cache"]
    if h in cache:
        cache.move_to_end(h)
        _state["stats"]["cache_hits"] += 1
        return cache[h], True
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    cache[h] = img
    if len(cache) > CACHE_SIZE:
        cache.popitem(last=False)
    return img, False


# ---------- inference ----------

@torch.inference_mode()
def _generate(img: Image.Image, question: str) -> str:
    model     = _state["model"]
    processor = _state["processor"]

    messages = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text",  "text": question},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)

    out = model.generate(
        **inputs,
        max_new_tokens=MAX_TOKENS,
        do_sample=False,
        use_cache=True,
    )
    n_in = inputs.input_ids.shape[1]
    return processor.batch_decode(out[:, n_in:], skip_special_tokens=True)[0].strip()


@app.post("/predict")
async def predict(
    image: Annotated[UploadFile, File(description="JPG / PNG image (driving scene)")],
    question: Annotated[str, Form(description="Free-form question about the scene")],
):
    """Single-image VQA. Returns short answer + measured latency."""
    if not image or not question.strip():
        raise HTTPException(400, "image file and non-empty question are required")

    t0 = time.perf_counter()
    image_bytes = await image.read()
    if len(image_bytes) == 0:
        raise HTTPException(400, "empty image file")

    try:
        img, cache_hit = _get_or_cache_image(image_bytes)
        answer = _generate(img, question)
    except Exception as e:
        raise HTTPException(500, f"inference failed: {type(e).__name__}: {e}")

    latency = time.perf_counter() - t0
    _state["stats"]["requests"] += 1
    _state["stats"]["total_latency_s"] += latency

    return {
        "answer":     answer,
        "latency_ms": round(latency * 1000, 1),
        "cache_hit":  cache_hit,
    }
