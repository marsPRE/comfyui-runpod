"""
client.py — Python client for the comfyui-runpod RunPod Serverless endpoint.

Takes a text prompt and returns / saves the generated image.

Usage:
  python client.py "a dragon flying over a futuristic city"
  python client.py --save output.png "a portrait of a samurai"
  python client.py --lora my_lora.safetensors --lora-strength 0.8 "concept art"
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_KEY     = os.environ.get("RUNPOD_API_KEY", "")
ENDPOINT_ID = os.environ.get("RUNPOD_ENDPOINT_ID", "")
BASE_URL    = f"https://api.runpod.ai/v2/{ENDPOINT_ID}"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type":  "application/json",
}

# ---------------------------------------------------------------------------
# Submit & poll
# ---------------------------------------------------------------------------

def generate_image(
    prompt:         str,
    negative_prompt: str  = "blurry, low quality",
    seed:           int   = -1,
    width:          int   = 1024,
    height:         int   = 1024,
    steps:          int   = 20,
    cfg:            float = 3.5,
    lora_name:      str | None = None,
    lora_strength:  float = 1.0,
    workflow_name:  str   = "flux_txt2img.json",
    timeout:        float = 600.0,
    poll_interval:  float = 3.0,
) -> list[bytes]:
    """Submit an image generation job and return list of raw PNG bytes."""
    import random
    if seed < 0:
        seed = random.randint(0, 2**32 - 1)

    payload: dict = {
        "input": {
            "prompt":          prompt,
            "negative_prompt": negative_prompt,
            "seed":            seed,
            "width":           width,
            "height":          height,
            "steps":           steps,
            "cfg":             cfg,
            "workflow_name":   workflow_name,
        }
    }
    if lora_name:
        payload["input"]["lora_name"]     = lora_name
        payload["input"]["lora_strength"] = lora_strength

    # Submit
    resp = requests.post(f"{BASE_URL}/run", headers=HEADERS, json=payload, timeout=60)
    resp.raise_for_status()
    job_id = resp.json()["id"]
    print(f"[comfyui-client] Job submitted: {job_id}", file=sys.stderr)
    print(f"[comfyui-client] Seed: {seed}", file=sys.stderr)

    # Poll
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(poll_interval)
        sr = requests.get(f"{BASE_URL}/status/{job_id}", headers=HEADERS, timeout=30)
        sr.raise_for_status()
        data   = sr.json()
        status = data.get("status", "")
        print(f"[comfyui-client] Status: {status}", file=sys.stderr)

        if status == "COMPLETED":
            output = data.get("output", {})
            if "error" in output:
                raise RuntimeError(f"Worker error: {output['error']}")
            images_b64 = output.get("images", [])
            return [_decode_image(b64) for b64 in images_b64]

        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError(f"Job {job_id} ended with status: {status}")

    raise TimeoutError(f"Job {job_id} did not complete within {timeout}s")


def _decode_image(data_url: str) -> bytes:
    """Strip data-URL prefix and decode base64 → raw bytes."""
    if data_url.startswith("data:"):
        _, encoded = data_url.split(",", 1)
        return base64.b64decode(encoded)
    return base64.b64decode(data_url)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="comfyui-runpod client — generate images with Flux via RunPod"
    )
    parser.add_argument("prompt", help="Text prompt for image generation")
    parser.add_argument("--negative-prompt", default="blurry, low quality",
                        dest="negative_prompt")
    parser.add_argument("--seed",     type=int,   default=-1)
    parser.add_argument("--width",    type=int,   default=1024)
    parser.add_argument("--height",   type=int,   default=1024)
    parser.add_argument("--steps",    type=int,   default=20)
    parser.add_argument("--cfg",      type=float, default=3.5)
    parser.add_argument("--lora",     default=None, dest="lora_name",
                        help="LoRA filename (must exist on Network Volume)")
    parser.add_argument("--lora-strength", type=float, default=1.0, dest="lora_strength")
    parser.add_argument("--save",     default=None,
                        help="Save first image to this file path (e.g. output.png)")
    parser.add_argument("--workflow", default="flux_txt2img.json", dest="workflow_name")
    return parser.parse_args()


def main() -> None:
    if not API_KEY:
        sys.exit("Error: RUNPOD_API_KEY environment variable is not set.")
    if not ENDPOINT_ID:
        sys.exit("Error: RUNPOD_ENDPOINT_ID environment variable is not set.")

    args = _parse_args()

    images = generate_image(
        prompt=          args.prompt,
        negative_prompt= args.negative_prompt,
        seed=            args.seed,
        width=           args.width,
        height=          args.height,
        steps=           args.steps,
        cfg=             args.cfg,
        lora_name=       args.lora_name,
        lora_strength=   args.lora_strength,
        workflow_name=   args.workflow_name,
    )

    print(f"\n[comfyui-client] Received {len(images)} image(s).", file=sys.stderr)

    if args.save and images:
        out_path = Path(args.save)
        out_path.write_bytes(images[0])
        print(f"[comfyui-client] Saved to: {out_path}")
    else:
        for i, img_bytes in enumerate(images):
            fname = f"output_{i}.png"
            Path(fname).write_bytes(img_bytes)
            print(f"[comfyui-client] Saved: {fname}")


if __name__ == "__main__":
    main()
