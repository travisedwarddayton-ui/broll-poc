"""Phase A node 2 — ART DIRECT (runs on Qwen, pre-swap).

Refines each grounded scene into a FLUX-optimised prompt. Key quality move: diffusion models
render legible text/numbers as garbage, which cheapens a professional frame. So every screen,
monitor, tablet, sign is forced soft / out-of-focus with abstract color-coded blocks and NO
legible text — while keeping the concrete clinical subject and brand look. Output: shot_list_refined.json
"""
from __future__ import annotations
import json, pathlib
from openai import OpenAI

ROOT = pathlib.Path(__file__).resolve().parent.parent
IN = ROOT / "out" / "shot_list.json"
OUT = ROOT / "out" / "shot_list_refined.json"

STYLE = ("cinematic corporate healthcare-technology brand film still, photorealistic, modern "
         "Mediterranean clinic in Barcelona, clean and bright, soft natural window light, shallow "
         "depth of field, calm professional mood, teal-and-white clinical palette, 16:9, shot on "
         "35mm, sharp on the people, premium commercial photography, high detail")
NEGATIVE = ("text, words, letters, numbers, captions, signage text, watermark, logo, ui text, "
            "garbled text, deformed hands, extra fingers, distorted faces, blurry faces, low quality, "
            "cartoon, illustration, render, cluttered, chaotic, grotesque, harsh lighting, oversaturated")

SYS = (
    "You are a senior art director finalising a prompt for the FLUX image model — a still for a "
    "PREMIUM, professional product-sales video for a clinical-operations software platform (CliniFlow). "
    "I give you a scene. Rewrite it as ONE polished FLUX prompt, ~60-90 words. HARD REQUIREMENTS:\n"
    "1. Keep the concrete, literal clinical subject and action — real people in a real clinic.\n"
    "2. CRITICAL: render every screen, monitor, tablet, display, wristband, and sign as SOFTLY OUT OF "
    "FOCUS showing only abstract color-coded blocks of light — NO legible text, letters, or numbers "
    "anywhere (the model cannot render text; legible text ruins the shot). Never describe words on a screen.\n"
    "3. The PEOPLE are sharp, dignified, natural, professional; one or two people max.\n"
    "4. Emphasise premium commercial cinematography: composition, focal length, natural light, mood.\n"
    "Output ONLY the final prompt text, no preamble, no quotes."
)

def main():
    shots = json.loads(IN.read_text())
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
    for i, s in enumerate(shots):
        r = client.chat.completions.create(
            model="qwen3-30b",
            messages=[{"role": "system", "content": SYS},
                      {"role": "user", "content": f"SCENE: {s['scene']}"}],
            temperature=0.5, max_tokens=260,
        )
        core = r.choices[0].message.content.strip().strip('"')
        s["prompt"] = f"{core} {STYLE}"
        s["negative"] = NEGATIVE
        print(f"[{i+1}/{len(shots)}] {s['heading']}", flush=True)
        print(f"     {core[:140]}...", flush=True)
    OUT.write_text(json.dumps(shots, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT}", flush=True)

if __name__ == "__main__":
    main()
