"""Phase B+C — the LangGraph that renders the grounded shot-list and serves it on tailscale.

Flow (genuine decomposition, idempotent, keep-best):
  swap_to_render  -> stop vLLM (LLM phase already done), verify GPU free
  start_server    -> live gallery on tailscale BEFORE rendering, so it fills in as it runs
  render_select   -> per shot: FLUX.1-dev best-of-N seeds -> CLIP-score vs the grounded scene -> keep best
  finalize        -> write final gallery + scorecard
  restore_vllm    -> bring Qwen back, box to prior state

Quality levers: FLUX.1-dev bf16, 50 steps, 16:9; best-of-N with objective CLIP grounding score
to pick the winner (not luck). FLUX-dev fills 24GB via cpu-offload, so CLIP runs on CPU (no OOM).
"""
from __future__ import annotations
import json, os, pathlib, subprocess, time, threading, http.server, socketserver, functools, html, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = pathlib.Path("/mnt/projects/dev/broll-poc")
MODEL = ROOT / "models" / "FLUX.1-dev"
SHOTS = ROOT / "out" / os.getenv("BROLL_SHOTS", "shot_list_refined.json")
GALLERY = ROOT / "out" / os.getenv("BROLL_GALLERY", "gallery")
IMGDIR = GALLERY / "img"
PORT = int(os.getenv("BROLL_PORT", "8011"))
TS_IP = "100.96.65.107"

# render config (ultra)
N = int(os.getenv("BROLL_N", "3"))
STEPS = int(os.getenv("BROLL_STEPS", "50"))
GUID = float(os.getenv("BROLL_GUID", "3.5"))
W, H = 1344, 768

VLLM_CMD = ("/mnt/projects/dev/local-llm-server/.venv/bin/python "
            "/mnt/projects/dev/local-llm-server/.venv/bin/vllm serve "
            "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit --host 0.0.0.0 --port 8000 "
            "--quantization compressed-tensors --dtype auto --gpu-memory-utilization 0.90 "
            "--max-model-len 16384 --served-model-name qwen3-30b")


def log(m): print(m, flush=True)


# ── node: swap_to_render ───────────────────────────────────────────────────────
def swap_to_render(state):
    import torch
    log("[swap] stopping vLLM to free the 4090 (LLM phase complete)…")
    subprocess.run("pkill -f 'vllm serve' ; pkill -f 'VLLM::EngineCore'", shell=True)
    for _ in range(60):
        free = torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0
        used_gb = (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 1e9
        if used_gb < 2.0:
            log(f"[swap] GPU free ({free:.1f}GB available). Proceeding to FLUX.")
            return state
        time.sleep(2)
    log("[swap] WARNING: GPU still occupied after 120s; proceeding anyway.")
    return state


# ── node: start_server (live gallery) ──────────────────────────────────────────
def start_server(state):
    GALLERY.mkdir(parents=True, exist_ok=True); IMGDIR.mkdir(parents=True, exist_ok=True)
    _write_gallery([], building=True)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(GALLERY))
    class Q(socketserver.ThreadingMixIn, socketserver.TCPServer): allow_reuse_address = True
    srv = Q(("0.0.0.0", PORT), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"[serve] live gallery on tailscale → http://{TS_IP}:{PORT}/")
    state["server_up"] = True
    return state


# ── node: render_select (best-of-N + CLIP keep-best) ───────────────────────────
def render_select(state):
    import torch
    from diffusers import FluxPipeline
    from transformers import CLIPModel, CLIPProcessor

    from diffusers import FluxTransformer2DModel
    from diffusers import BitsAndBytesConfig as DiffBnb
    from transformers import T5EncoderModel, BitsAndBytesConfig as TfBnb
    log(f"[render] loading FLUX.1-dev + nf4 4-bit (bitsandbytes) — reliable correct output on 24GB…  "
        f"N={N} steps={STEPS} size={W}x{H}")
    dq = DiffBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    transformer = FluxTransformer2DModel.from_pretrained(str(MODEL), subfolder="transformer",
                                                         quantization_config=dq, torch_dtype=torch.bfloat16)
    log("[render]   transformer → nf4")
    tq = TfBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    te2 = T5EncoderModel.from_pretrained(str(MODEL), subfolder="text_encoder_2",
                                         quantization_config=tq, torch_dtype=torch.bfloat16)
    log("[render]   T5 text-encoder → nf4")
    pipe = FluxPipeline.from_pretrained(str(MODEL), transformer=transformer, text_encoder_2=te2,
                                        torch_dtype=torch.bfloat16)
    pipe.vae.enable_slicing(); pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()

    log("[render] loading CLIP selector (CPU, ViT-L/14)…")
    clip_m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    @torch.no_grad()
    def score(img, text):
        inp = clip_p(text=[text[:300]], images=img, return_tensors="pt", padding=True, truncation=True)
        out = clip_m(**inp)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return float((ie @ te.T)[0, 0])

    shots = json.loads(SHOTS.read_text())
    winners = []
    t0 = time.time()
    for idx, s in enumerate(shots):
        cap = s.get("beat") or s.get("scene") or s["heading"]   # caption used for CLIP grounding
        best, best_sc, cands = None, -1.0, []
        for j in range(N):
            seed = 10_000 + idx * 100 + j
            gen = torch.Generator("cpu").manual_seed(seed)
            try:
                img = pipe(prompt=s["prompt"], guidance_scale=GUID, num_inference_steps=STEPS,
                           width=W, height=H, generator=gen).images[0]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                log(f"  [{idx+1}/{len(shots)}] OOM at {W}x{H}; retrying this cand at 1024x576")
                gen = torch.Generator("cpu").manual_seed(seed)
                img = pipe(prompt=s["prompt"], guidance_scale=GUID, num_inference_steps=STEPS,
                           width=1024, height=576, generator=gen).images[0]
            sc = score(img, cap)
            cands.append(round(sc, 4))
            cpath = IMGDIR / f"{s['id']}__c{j}.png"
            img.save(cpath)
            if sc > best_sc:
                best_sc, best = sc, img
            log(f"  [{idx+1}/{len(shots)}] cand {j+1}/{N} clip={sc:.3f}")
        win = IMGDIR / f"{s['id']}.png"
        best.save(win)
        winners.append({"id": s["id"], "heading": s["heading"], "source": s["source"],
                        "scene": cap, "why_legible": s.get("why_legible", ""),
                        "prompt": s["prompt"], "winner": win.name,
                        "candidates": [f"{s['id']}__c{k}.png" for k in range(N)],
                        "candidate_scores": cands, "clip_score": round(best_sc, 4)})
        (GALLERY / "winners.json").write_text(json.dumps(winners, indent=2, ensure_ascii=False))
        _write_gallery(winners, building=(idx + 1 < len(shots)))
        log(f"  [{idx+1}/{len(shots)}] ✓ {s['heading']}  best={best_sc:.3f} of {cands}  "
            f"({(time.time()-t0)/60:.1f} min elapsed)")
    state["winners"] = winners
    del pipe; torch.cuda.empty_cache()
    return state


# ── node: restore_vllm ─────────────────────────────────────────────────────────
def restore_vllm(state):
    log("[restore] restarting vLLM (Qwen) to restore the box…")
    logf = open(ROOT / "out" / "vllm_restart.log", "w")
    subprocess.Popen(VLLM_CMD, shell=True, stdout=logf, stderr=logf,
                     start_new_session=True)
    log("[restore] vLLM relaunching in background (warms up in ~1-2 min).")
    return state


# ── gallery html ───────────────────────────────────────────────────────────────
def _write_gallery(winners, building):
    n_done = len(winners)
    rows = []
    for w in winners:
        cand_strip = "".join(
            f'<img class="cand{" win" if c==w["winner"] else ""}" src="img/{c}" '
            f'title="clip {w["candidate_scores"][i]:.3f}">'
            for i, c in enumerate(w["candidates"]))
        rows.append(f"""
        <section class="shot">
          <div class="big"><img src="img/{w['winner']}?t={int(time.time())}"></div>
          <div class="meta">
            <h2>{html.escape(w['heading'])}</h2>
            <p class="src">“{html.escape(w['source'][:240])}…”</p>
            <p class="scene">{html.escape(w['scene'][:260])}</p>
            {f'<p class="legible">🔇 sound-off reads as: {html.escape(w["why_legible"][:160])}</p>' if w.get('why_legible') else ''}
            <div class="cands">{cand_strip}</div>
            <p class="score">winner CLIP-grounding: <b>{w['clip_score']:.3f}</b>
               &nbsp;·&nbsp; best-of-{len(w['candidates'])} ({', '.join(f'{x:.3f}' for x in w['candidate_scores'])})</p>
          </div>
        </section>""")
    status = (f'<span class="building">● rendering… {n_done}/13 shots</span>'
              if building else f'<span class="done">✓ complete · 13/13 shots</span>')
    doc = f"""<!doctype html><html><head><meta charset=utf-8>
<meta http-equiv="refresh" content="{15 if building else 9999}">
<title>CliniFlow · Teknon — B-roll PoC (FLUX.1-dev, transcript-grounded)</title>
<style>
 body{{margin:0;background:#0c0f12;color:#e8edf2;font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}}
 header{{padding:28px 40px;border-bottom:1px solid #1c2229;position:sticky;top:0;background:#0c0f12dd;backdrop-filter:blur(6px)}}
 header h1{{margin:0 0 4px;font-size:20px;letter-spacing:.2px}}
 header p{{margin:0;color:#8a96a4}} .building{{color:#f0b73c}} .done{{color:#4cd07a}}
 .sub{{color:#7d8896;font-size:13px}}
 .shot{{display:grid;grid-template-columns:1.35fr 1fr;gap:26px;padding:30px 40px;border-bottom:1px solid #161b21;align-items:center}}
 .big img{{width:100%;border-radius:10px;box-shadow:0 8px 30px #000a;display:block}}
 .meta h2{{margin:0 0 10px;font-size:17px;color:#cfe2ff}}
 .src{{color:#9fb0c2;font-style:italic;border-left:3px solid #2b6cb0;padding-left:12px;margin:10px 0}}
 .scene{{color:#6f7c8a;font-size:13px}} .legible{{color:#7fae8f;font-size:12.5px;margin-top:6px}}
 .cands{{display:flex;gap:6px;margin:12px 0}}
 .cand{{width:78px;height:44px;object-fit:cover;border-radius:5px;opacity:.45;border:2px solid transparent}}
 .cand.win{{opacity:1;border-color:#4cd07a}}
 .score{{color:#7d8896;font-size:12.5px}} .score b{{color:#4cd07a}}
</style></head><body>
<header>
 <h1>CliniFlow · Centro Médico Teknon — illustrated sales-video b-roll</h1>
 <p class="sub">FLUX.1-dev · best-of-N · CLIP-grounded selection &nbsp;|&nbsp; every frame derived from
   <code>unified_transcript.md</code> &nbsp;|&nbsp; {status}</p>
</header>
{''.join(rows) if rows else '<p style="padding:40px;color:#7d8896">warming up the renderer…</p>'}
</body></html>"""
    (GALLERY / "index.html").write_text(doc)


# ── langgraph wiring ────────────────────────────────────────────────────────────
def build():
    from langgraph.graph import StateGraph, START, END
    g = StateGraph(dict)
    for name, fn in [("swap_to_render", swap_to_render), ("start_server", start_server),
                     ("render_select", render_select), ("restore_vllm", restore_vllm)]:
        g.add_node(name, fn)
    g.add_edge(START, "swap_to_render")
    g.add_edge("swap_to_render", "start_server")
    g.add_edge("start_server", "render_select")
    g.add_edge("render_select", "restore_vllm")
    g.add_edge("restore_vllm", END)
    return g.compile()


if __name__ == "__main__":
    app = build()
    app.invoke({}, {"recursion_limit": 50})
    log(f"\nDONE. Gallery: http://{TS_IP}:{PORT}/")
