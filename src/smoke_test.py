"""End-to-end smoke test for the serve.py API.

Run the server first:
    ADAPTER_REPO=Kopanathi-Sonali/qwen2vl-2b-drivelm-lora \\
        uvicorn src.serve:app --host 0.0.0.0 --port 8000 &

Then run this:
    python src/smoke_test.py
"""
from __future__ import annotations
import argparse, json, sys, time, urllib.request, io
import requests
from PIL import Image


def make_sample_image(path: str = "/tmp/smoke_sample.jpg"):
    """Download a public sample image to test with."""
    url = ("https://huggingface.co/datasets/huggingface/"
           "documentation-images/resolve/main/diffusers/cat.png")
    urllib.request.urlretrieve(url, path)
    return path


def test_health(host: str):
    r = requests.get(f"{host}/healthz", timeout=5)
    r.raise_for_status()
    print("/healthz:", json.dumps(r.json(), indent=2))


def test_predict(host: str, image_path: str, question: str):
    with open(image_path, "rb") as f:
        files = {"image": ("test.jpg", f, "image/jpeg")}
        data  = {"question": question}
        t0 = time.perf_counter()
        r = requests.post(f"{host}/predict", files=files, data=data, timeout=120)
    r.raise_for_status()
    dt = time.perf_counter() - t0
    out = r.json()
    print(f"/predict (round-trip {dt*1000:.0f} ms, server reports {out['latency_ms']} ms):")
    print(json.dumps(out, indent=2))


def test_cache_hit(host: str, image_path: str, question: str):
    """Send same image twice — second should be cache_hit=True."""
    print("\n--- cache test ---")
    for i in (1, 2):
        with open(image_path, "rb") as f:
            files = {"image": ("test.jpg", f, "image/jpeg")}
            data  = {"question": f"{question} (call {i})"}
            r = requests.post(f"{host}/predict", files=files, data=data, timeout=120)
        out = r.json()
        print(f"  call {i}: cache_hit={out['cache_hit']}  latency_ms={out['latency_ms']}  answer={out['answer'][:60]!r}")


def test_stats(host: str):
    r = requests.get(f"{host}/stats", timeout=5)
    r.raise_for_status()
    print("\n/stats:", json.dumps(r.json(), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:8000")
    ap.add_argument("--image", default=None,
                    help="Path to test image (defaults to a downloaded sample)")
    ap.add_argument("--question", default="Describe the scene in one sentence.")
    args = ap.parse_args()

    img = args.image or make_sample_image()
    print(f"Using image: {img}")
    print(f"Server: {args.host}")
    print()

    try:
        test_health(args.host)
        test_predict(args.host, img, args.question)
        test_cache_hit(args.host, img, args.question)
        test_stats(args.host)
        print("\n✅ all smoke tests passed")
    except requests.exceptions.ConnectionError:
        print(f"\n❌ could not connect to {args.host} — is the server running?")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ test failed: {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
