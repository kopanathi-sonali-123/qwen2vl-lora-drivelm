"""Run the FastAPI app with a fully mocked model - tests routing only, no torch needed.

Setup (~30 sec):
    pip install fastapi "uvicorn[standard]" python-multipart pillow requests

Usage:
    python scripts/test_api_mock.py            # starts server in foreground
    # In another terminal:
    python src/smoke_test.py
"""
import sys, os, time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
import io, hashlib

CACHE_SIZE = 128


# ---- mock state ----
_state = {
    "cache": OrderedDict(),
    "stats": {"requests": 0, "cache_hits": 0, "total_latency_s": 0.0},
    "adapter": "MOCK_ADAPTER",
}


@asynccontextmanager
async def lifespan(app):
    print("MOCK server ready (no model loaded)")
    yield


app = FastAPI(lifespan=lifespan, title="DriveLM-VLM (MOCK)")


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": "MOCK", "adapter": _state["adapter"], "device": "cpu (mock)"}


@app.get("/stats")
def stats():
    s = _state["stats"]
    n = s["requests"]
    return {
        "requests": n,
        "cache_size": len(_state["cache"]),
        "cache_capacity": CACHE_SIZE,
        "cache_hit_rate": round(s["cache_hits"] / n if n else 0, 3),
        "avg_latency_s": round(s["total_latency_s"] / n if n else 0, 3),
        "cost_per_1k_queries": 0.0,
    }


def _get_or_cache_image(image_bytes):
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


@app.post("/predict")
async def predict(
    image: Annotated[UploadFile, File(...)],
    question: Annotated[str, Form(...)],
):
    if not image or not question.strip():
        raise HTTPException(400, "image and question required")
    t0 = time.perf_counter()
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(400, "empty image file")
    img, cache_hit = _get_or_cache_image(image_bytes)
    # mock inference - deterministic answer
    answer = f"MOCK answer for '{question[:50]}' (image {img.size})"
    latency = time.perf_counter() - t0
    _state["stats"]["requests"] += 1
    _state["stats"]["total_latency_s"] += latency
    return {"answer": answer, "latency_ms": round(latency * 1000, 1), "cache_hit": cache_hit}


if __name__ == "__main__":
    import uvicorn
    print("starting MOCK server on http://127.0.0.1:8000")
    print("test with: python src/smoke_test.py")
    uvicorn.run(app, host="127.0.0.1", port=8000)
