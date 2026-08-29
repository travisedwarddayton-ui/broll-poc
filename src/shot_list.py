"""Phase 1 — SHOT LIST (runs on the LLM, vLLM Qwen still resident on the 4090).

Reads the grounded factory transcript, and for each section asks Qwen for ONE concrete,
professional scene to illustrate it in a product-sales / demo video. The scene is grounded
in that section's actual content (the pain, the verbatim quote, the capability). A fixed brand
STYLE is appended deterministically in Python so all frames stay visually coherent — the LLM
only authors the scene, never the house style.

Output: out/shot_list.json  — [{id, heading, source, scene, prompt, negative}]
"""
from __future__ import annotations
import json, re, sys, pathlib
from openai import OpenAI

TRANSCRIPT = "/mnt/projects/dev/factory-graph/runs/validation/teknon_cache/unified_transcript.md"
OUT = pathlib.Path(__file__).resolve().parent.parent / "out" / "shot_list.json"

# Fixed house style — one coherent look across the whole sales film. Concrete, professional,
# no on-screen text (diffusion renders text badly; we keep frames text-free and caption in Descript).
STYLE = ("cinematic corporate healthcare-technology brand film still, photorealistic, modern "
         "Mediterranean clinic in Barcelona, clean and bright, soft natural window light, shallow "
         "depth of field, calm professional mood, teal-and-white clinical palette, 16:9, shot on "
         "35mm, high detail, no text, no on-screen UI text, no watermark")
NEGATIVE = ("text, words, letters, captions, watermark, logo, ui text, deformed hands, extra fingers, "
            "distorted faces, blurry, low quality, cartoon, cluttered, chaotic, grotesque")

SYS = (
    "You are an art director storyboarding a PROFESSIONAL product-sales demo video for a clinical "
    "operations software platform called CliniFlow (used by medical clinics). I give you one section "
    "of the narration. Reply with ONE vivid, CONCRETE, literal scene to film/illustrate for that "
    "section — something a healthcare-SaaS sales video would actually show: real clinic environments "
    "(triage desk, waiting room, nurse station, maternity room, reception), healthcare professionals "
    "at work, a clinician glancing at a tablet or wall display, etc. Keep it grounded in the section's "
    "actual content. RULES: literal and professional, never abstract or surreal; no metaphors, no "
    "floating symbols, no glowing holograms; do NOT depend on any readable text or numbers in the "
    "image; one or two people max, natural and dignified; describe subject, setting, action, framing, "
    "lighting in 2-3 sentences. Output ONLY the scene description, no preamble."
)

def parse_sections(md: str):
    secs = []
    for block in re.split(r"\n(?=## )", md.strip()):
        block = block.strip()
        if not block.startswith("## "):
            continue
        head, _, body = block.partition("\n")
        secs.append((head[3:].strip(), body.strip()))
    return secs

def slug(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", h.lower()).strip("_")[:40]

def main():
    md = pathlib.Path(TRANSCRIPT).read_text()
    sections = parse_sections(md)
    print(f"parsed {len(sections)} sections", flush=True)
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
    shots = []
    for i, (heading, body) in enumerate(sections):
        user = f"SECTION HEADING: {heading}\n\nNARRATION:\n{body}"
        r = client.chat.completions.create(
            model="qwen3-30b",
            messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user}],
            temperature=0.6, max_tokens=320,
        )
        scene = r.choices[0].message.content.strip().strip('"')
        prompt = f"{scene} {STYLE}"
        shots.append({"id": f"{i:02d}_{slug(heading)}", "heading": heading,
                      "source": body[:240], "scene": scene,
                      "prompt": prompt, "negative": NEGATIVE})
        print(f"[{i+1}/{len(sections)}] {heading} -> {scene[:90]}...", flush=True)
    OUT.write_text(json.dumps(shots, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT} ({len(shots)} shots)", flush=True)

if __name__ == "__main__":
    main()
