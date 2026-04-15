"""
handler.py — RunPod Serverless handler for ComfyUI with Flux and LoRA support.

Flow:
  1. Start ComfyUI server as a subprocess.
  2. Wait until ComfyUI is healthy.
  3. For each job:
     a. Load workflow JSON (from job input or example file).
     b. Inject prompt / seed / LoRA overrides.
     c. Submit to ComfyUI /prompt API.
     d. Poll /history until generation is complete.
     e. Fetch output images, base64-encode them, return to RunPod.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import requests
import runpod

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("comfyui-handler")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
COMFYUI_PATH = os.environ.get("COMFYUI_PATH", "/app/ComfyUI")
COMFYUI_PORT = int(os.environ.get("COMFYUI_PORT", "8188"))
MODEL_DIR    = os.environ.get("MODEL_DIR", "/runpod-volume/models")

COMFYUI_BASE = f"http://127.0.0.1:{COMFYUI_PORT}"
OUTPUT_DIR   = Path(COMFYUI_PATH) / "output"
WORKFLOW_DIR = Path("/app/workflows")

_comfyui_proc: subprocess.Popen | None = None

# ---------------------------------------------------------------------------
# Step 1 – Start ComfyUI
# ---------------------------------------------------------------------------

def start_comfyui() -> None:
    """Launch ComfyUI server and wait until it responds."""
    global _comfyui_proc

    cmd = [
        sys.executable, "-u",
        f"{COMFYUI_PATH}/main.py",
        "--listen", "127.0.0.1",
        "--port",   str(COMFYUI_PORT),
        "--output-directory", str(OUTPUT_DIR),
    ]

    log.info("Starting ComfyUI: %s", " ".join(cmd))
    _comfyui_proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr,
                                     cwd=COMFYUI_PATH)

    # Poll until healthy
    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            r = requests.get(f"{COMFYUI_BASE}/system_stats", timeout=5)
            if r.status_code == 200:
                log.info("ComfyUI is ready.")
                return
        except Exception:
            pass
        time.sleep(3)

    raise RuntimeError("ComfyUI did not become ready within 300 s")


# ---------------------------------------------------------------------------
# Step 2 – Workflow injection helpers
# ---------------------------------------------------------------------------

def _load_workflow(job_input: dict) -> dict:
    """
    Return workflow dict from:
      • job_input["workflow"]  — full ComfyUI API workflow JSON
      • job_input["workflow_name"] — filename in /app/workflows/
      • default: flux_txt2img.json
    """
    if "workflow" in job_input:
        wf = job_input["workflow"]
        if isinstance(wf, str):
            return json.loads(wf)
        return wf

    name = job_input.get("workflow_name", "flux_txt2img.json")
    path = WORKFLOW_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Workflow not found: {path}")
    return json.loads(path.read_text())


def _inject_params(workflow: dict, job_input: dict) -> dict:
    """
    Inject prompt, seed, and LoRA into the workflow nodes.

    Supported job_input keys:
      prompt            — positive text prompt
      negative_prompt
      seed              — integer seed (random if omitted)
      width, height
      steps
      cfg
      lora_name         — filename in /runpod-volume/models/loras/
      lora_strength
      unet_name         — override diffusion model filename
    """
    import random

    prompt    = job_input.get("prompt", "a beautiful landscape, photorealistic")
    neg       = job_input.get("negative_prompt", "")
    seed      = job_input.get("seed",   random.randint(0, 2**32 - 1))
    width     = job_input.get("width",  1024)
    height    = job_input.get("height", 1024)
    steps     = job_input.get("steps",  20)
    cfg       = job_input.get("cfg",    5.0)
    lora_name = job_input.get("lora_name")
    lora_str  = job_input.get("lora_strength", 1.0)
    unet_name = job_input.get("unet_name")

    for node_id, node in workflow.items():
        cls   = node.get("class_type", "")
        title = str(node.get("_meta", {}).get("title", "")).lower()

        # Prompts
        if cls == "CLIPTextEncode":
            if "negative" in title:
                node["inputs"]["text"] = neg
            else:
                node["inputs"]["text"] = prompt

        # Flux.1 classic sampler
        if cls in ("KSampler", "KSamplerAdvanced"):
            node["inputs"]["seed"]  = seed
            node["inputs"]["steps"] = steps
            node["inputs"]["cfg"]   = cfg

        # Flux.2 Klein advanced sampler nodes
        if cls == "RandomNoise":
            node["inputs"]["noise_seed"] = seed

        if cls == "CFGGuider":
            node["inputs"]["cfg"] = cfg

        if cls == "Flux2Scheduler":
            node["inputs"]["steps"]  = steps
            node["inputs"]["width"]  = width
            node["inputs"]["height"] = height

        # Latent image sizes
        if cls in ("EmptyLatentImage", "EmptySD3LatentImage", "EmptyFlux2LatentImage"):
            node["inputs"]["width"]  = width
            node["inputs"]["height"] = height

        # Model override
        if cls == "UNETLoader" and unet_name:
            node["inputs"]["unet_name"] = unet_name

        # LoRA
        if cls == "LoraLoader" and lora_name:
            node["inputs"]["lora_name"]      = lora_name
            node["inputs"]["strength_model"] = lora_str
            node["inputs"]["strength_clip"]  = lora_str

    return workflow


# ---------------------------------------------------------------------------
# Step 3 – Submit & poll
# ---------------------------------------------------------------------------

def _submit_prompt(workflow: dict) -> str:
    """Submit workflow to ComfyUI, return prompt_id."""
    client_id = str(uuid.uuid4())
    payload   = {"prompt": workflow, "client_id": client_id}
    resp = requests.post(f"{COMFYUI_BASE}/prompt", json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()["prompt_id"]


def _wait_for_completion(prompt_id: str, timeout: float = 600.0) -> dict:
    """Poll ComfyUI /history until the prompt is complete."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(2)
        resp = requests.get(f"{COMFYUI_BASE}/history/{prompt_id}", timeout=15)
        if resp.status_code == 200:
            history = resp.json()
            if prompt_id in history:
                result = history[prompt_id]
                if result.get("status", {}).get("completed", False):
                    return result
    raise TimeoutError(f"ComfyUI prompt {prompt_id} did not complete within {timeout}s")


def _collect_images(history_entry: dict) -> list[str]:
    """
    Extract output images from history entry and return as base64 strings.
    """
    images_b64 = []
    outputs = history_entry.get("outputs", {})
    for node_output in outputs.values():
        for img_info in node_output.get("images", []):
            fname    = img_info["filename"]
            sub_dir  = img_info.get("subfolder", "")
            img_type = img_info.get("type", "output")

            # Fetch image via ComfyUI view endpoint
            params = {"filename": fname, "subfolder": sub_dir, "type": img_type}
            r = requests.get(f"{COMFYUI_BASE}/view", params=params, timeout=30)
            r.raise_for_status()
            b64 = base64.b64encode(r.content).decode()
            images_b64.append(f"data:image/png;base64,{b64}")

    return images_b64


# ---------------------------------------------------------------------------
# RunPod handler
# ---------------------------------------------------------------------------

def handler(job: dict) -> dict:
    """RunPod job handler for ComfyUI image generation."""
    job_input = job.get("input", {})

    try:
        workflow  = _load_workflow(job_input)
        workflow  = _inject_params(workflow, job_input)
        prompt_id = _submit_prompt(workflow)
        log.info("Prompt submitted: %s", prompt_id)

        history   = _wait_for_completion(prompt_id)
        images    = _collect_images(history)
        log.info("Generation complete — %d image(s) returned.", len(images))

        return {
            "images":    images,
            "prompt_id": prompt_id,
            "count":     len(images),
        }

    except Exception as exc:
        log.exception("Handler error: %s", exc)
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    start_comfyui()
    log.info("Registering RunPod handler...")
    runpod.serverless.start({"handler": handler})
