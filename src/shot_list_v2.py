"""SHOT LIST v2 — narrative specificity + the silent-film test.

v1 failed coherence: every frame became a calm clinician-with-tablet, illustrating the SETTING
not the STORY. v2 fixes direction, not the model:

  • ONE global storyboard pass sees all 13 sections at once, so it can make each beat visually
    DISTINCT and deliberately avoid repetition.
  • Each beat must pass the silent-film test: a viewer with the sound OFF should infer the topic
    from emotion / environment / time-of-day / props / body language — not text.
  • Problem beats dramatize the specific pain/quote. Solution beats show the human OUTCOME or a
    clear before→after — never a person staring at a dashboard (you can't draw invisible software).

Output: out/shot_list_v2.json  [{id, heading, source, beat, why_legible, prompt, negative}]
"""
from __future__ import annotations
import json, re, pathlib
from openai import OpenAI

TRANSCRIPT = "/mnt/projects/dev/factory-graph/runs/validation/teknon_cache/unified_transcript.md"
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "shot_list_v2.json"

# Naturalistic, emotionally-legible house look — NOT the v1 "clean bright calm" that homogenised
# everything. Lighting/mood vary per beat; only realism + clinic world stay constant.
STYLE = ("cinematic documentary realism, photographic, naturalistic lighting that fits the moment, "
         "shallow depth of field, 35mm, real Barcelona medical clinic, raw human emotion, "
         "strong visual storytelling, no text, no screens, no signage, no watermark")
NEGATIVE = ("text, words, letters, numbers, captions, signage, screen, monitor, tablet, smartphone, "
            "dashboard, ui, app, hud, interface, watermark, logo, garbled text, deformed hands, "
            "extra fingers, distorted faces, blurry faces, low quality, cartoon, illustration, "
            "3d render, stock-photo blandness, generic, identical compositions")

SYS = (
    "You are a senior storyboard director for a PROFESSIONAL sales film about CliniFlow, a clinical-"
    "operations software platform. I give you all 13 narration sections. Design ONE distinct shot per "
    "section. THE ONE TEST: with the sound OFF, a viewer must infer what the section is about from the "
    "image alone — purely through HUMAN emotion, body language, the physical environment, time of day, "
    "light, and action between people.\n\n"
    "ABSOLUTE BAN (this is the whole point): the software is INVISIBLE — you cannot show it. NEVER put "
    "a screen, monitor, tablet, phone, dashboard, UI, alert, badge, pop-up, app, or ANY text/number in "
    "the frame as the thing that carries meaning. If a device must exist it is switched off and out of "
    "focus, never the subject. Convey EVERYTHING through people and places.\n\n"
    "HOW TO CHOOSE EACH SHOT: for every section pick the single most legible HUMAN moment — either the "
    "concrete PAIN (problem sections) or the concrete human RELIEF / good outcome (capability sections). "
    "Software capabilities are shown by their human result, never their interface.\n\n"
    "WORKED EXAMPLES (bad → good):\n"
    "• Triage. BAD: 'a tablet flashes URGENT Risk 9/10.' GOOD: 'an elderly man clutches his chest in a "
    "crowded waiting room as two nurses rush to him, other patients turning, alarm on every face.'\n"
    "• Multilingual. BAD: 'screen shows Interpreter Available.' GOOD: 'a frightened foreign woman in a "
    "headscarf grips her young son's hand at reception; a warm interpreter crouches to her eye level, "
    "relief softening her face.'\n"
    "• Patient service. BAD: 'phone shows Message Received.' GOOD: 'a worn-out woman at her kitchen "
    "table lowers her phone after yet another unanswered call, head in hand, evening light.'\n"
    "• Staffing. BAD: 'badge shows Shift Assignment.' GOOD: 'a dim near-empty ward at 1am, four "
    "exhausted relatives slumped in chairs under a clock whose hands read very late.'\n\n"
    "ALSO: every shot visually DISTINCT — vary subject (patient, family, elderly, child, foreign "
    "visitor, nurse, doctor), setting, time of day, framing, emotion. Never repeat a composition.\n\n"
    "Return ONLY a JSON array of 13 objects, in order, each: {\"i\": <0-12>, \"beat\": \"<one vivid "
    "concrete sentence of exactly what we SEE — people, setting, time/light, action, emotion, framing; "
    "NO devices/screens/text>\", \"why_legible\": \"<what in the image tells a muted viewer the topic>\"}. "
    "No prose outside the JSON."
)

def parse_sections(md):
    secs = []
    for block in re.split(r"\n(?=## )", md.strip()):
        block = block.strip()
        if block.startswith("## "):
            head, _, body = block.partition("\n")
            secs.append((head[3:].strip(), body.strip()))
    return secs

def slug(h):
    return re.sub(r"[^a-z0-9]+", "_", h.lower()).strip("_")[:40]

def main():
    sections = parse_sections(pathlib.Path(TRANSCRIPT).read_text())
    payload = "\n\n".join(f"[{i}] {h}\n{b}" for i, (h, b) in enumerate(sections))
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
    r = client.chat.completions.create(
        model="qwen3-30b",
        messages=[{"role": "system", "content": SYS},
                  {"role": "user", "content": f"THE 13 SECTIONS:\n\n{payload}"}],
        temperature=0.4, max_tokens=2600,
    )
    raw = r.choices[0].message.content.strip()
    raw = raw[raw.find("["):raw.rfind("]") + 1]
    beats = json.loads(raw)
    by_i = {b["i"]: b for b in beats}
    shots = []
    for i, (heading, body) in enumerate(sections):
        b = by_i.get(i, {"beat": heading, "why_legible": ""})
        shots.append({"id": f"{i:02d}_{slug(heading)}", "heading": heading, "source": body[:240],
                      "beat": b["beat"], "why_legible": b.get("why_legible", ""),
                      "prompt": f"{b['beat']} {STYLE}", "negative": NEGATIVE})
        print(f"[{i}] {heading}\n     SEE: {b['beat'][:150]}\n     WHY: {b.get('why_legible','')[:120]}\n",
              flush=True)
    OUT.write_text(json.dumps(shots, indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({len(shots)} shots)", flush=True)

if __name__ == "__main__":
    main()
