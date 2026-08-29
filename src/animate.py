"""PoC: animate ONE grounded still into a real video clip (image-to-video, local on the 4090).

Proves the unproven capability — local motion generation. Conditioning image is a v2 grounded
frame; motion kept subtle/cinematic to avoid the warping that makes AI video look cheap.
Output: out/clip/<name>.mp4 + a tiny viewer page.
"""
from __future__ import annotations
import os, pathlib, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from diffusers import CogVideoXImageToVideoPipeline
from diffusers.utils import load_image, export_to_video

ROOT = pathlib.Path("/mnt/projects/dev/broll-poc")
MODEL = ROOT / "models" / "CogVideoX-5b-I2V"
IMG = ROOT / "out" / "gallery_v2" / "img" / "00_cold_open.png"
OUTDIR = ROOT / "out" / "clip"; OUTDIR.mkdir(parents=True, exist_ok=True)
OUT = OUTDIR / "cold_open.mp4"

PROMPT = ("A quiet medical clinic waiting room at dusk. Subtle, realistic ambient motion: seated "
          "patients shift slightly and breathe, an overhead light flickers gently, faint dust drifts "
          "in the cool light, and the camera makes a slow, steady cinematic push-in. Calm, somber, "
          "photographic, natural color, no sudden movement.")

def log(m): print(m, flush=True)

def main():
    log(f"[animate] loading CogVideoX-5b-I2V (bf16, offload)…")
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_slicing(); pipe.vae.enable_tiling()
    image = load_image(str(IMG))
    log(f"[animate] conditioning on {IMG.name} — generating 49 frames…")
    t0 = time.time()
    try:
        frames = pipe(image=image, prompt=PROMPT, num_inference_steps=50, num_frames=49,
                      guidance_scale=6.0, generator=torch.Generator().manual_seed(42)).frames[0]
    except torch.cuda.OutOfMemoryError:
        log("[animate] OOM with model offload; retrying with sequential offload (slower)…")
        torch.cuda.empty_cache()
        pipe.enable_sequential_cpu_offload()
        frames = pipe(image=image, prompt=PROMPT, num_inference_steps=50, num_frames=49,
                      guidance_scale=6.0, generator=torch.Generator().manual_seed(42)).frames[0]
    export_to_video(frames, str(OUT), fps=8)
    log(f"[animate] DONE in {(time.time()-t0)/60:.1f} min → {OUT}")
    # tiny viewer page
    (OUTDIR / "index.html").write_text(
        "<!doctype html><html><head><meta charset=utf-8><title>PoC clip — animated grounded b-roll</title>"
        "<style>body{background:#0c0f12;color:#e8edf2;font:15px system-ui;text-align:center;padding:40px}"
        "video{max-width:90vw;border-radius:12px;box-shadow:0 10px 40px #000}</style></head><body>"
        "<h2>PoC: grounded still → animated clip (CogVideoX-5b-I2V, local 4090)</h2>"
        "<p>Cold-open waiting room — transcript-grounded, then animated.</p>"
        f"<video src='{OUT.name}' autoplay loop controls muted></video></body></html>")

if __name__ == "__main__":
    main()
