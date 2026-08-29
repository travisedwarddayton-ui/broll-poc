"""Sanitize the v2 storyboard: remove ONLY on-screen text / UI / written objects (which FLUX
renders as garbage), while keeping the human drama and physical props (a phone held to the ear,
a clipboard) intact. Devices-as-objects are fine; text-as-meaning is not.
"""
import json, re, pathlib
from openai import OpenAI

ROOT = pathlib.Path(__file__).resolve().parent.parent
F = ROOT / "out" / "shot_list_v2.json"

STYLE = ("cinematic documentary realism, photographic, naturalistic lighting that fits the moment, "
         "shallow depth of field, 35mm, real Barcelona medical clinic, raw human emotion, "
         "strong visual storytelling, no readable text, no on-screen graphics, no watermark")
NEGATIVE = ("text, words, letters, numbers, captions, signage text, on-screen text, ui, dashboard, "
            "app interface, hud, garbled text, watermark, logo, deformed hands, extra fingers, "
            "distorted faces, blurry faces, low quality, cartoon, illustration, 3d render, "
            "generic stock photo, identical compositions")

SYS = (
    "You clean storyboard beats for a film whose subject is INVISIBLE software, rendered by an image "
    "model that CANNOT draw legible text. For each beat, REMOVE anything that depends on readable text "
    "or a UI: on-screen messages, dashboards, alerts, badges, pop-ups, printed words, handwritten "
    "names/notes, checkmarks-as-symbols, calendars-with-marks. KEEP the people, emotion, setting, "
    "time of day, light, action, and physical props (a phone held to the ear, a clipboard in hand are "
    "fine — just no readable content on them). Re-express the same meaning through HUMAN behaviour and "
    "environment only. Keep it one vivid concrete sentence, same moment, just text-free.\n"
    "Return ONLY a JSON array of {\"i\":<int>, \"beat\":\"...\", \"why_legible\":\"...\"}."
)

def main():
    shots = json.loads(F.read_text())
    payload = "\n".join(f'[{i}] {s["beat"]}' for i, s in enumerate(shots))
    cli = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
    r = cli.chat.completions.create(model="qwen3-30b",
        messages=[{"role": "system", "content": SYS}, {"role": "user", "content": payload}],
        temperature=0.3, max_tokens=2400)
    raw = r.choices[0].message.content
    raw = raw[raw.find("["):raw.rfind("]") + 1]
    clean = {b["i"]: b for b in json.loads(raw)}
    for i, s in enumerate(shots):
        if i in clean:
            s["beat"] = clean[i]["beat"]
            s["why_legible"] = clean[i].get("why_legible", s["why_legible"])
        s["prompt"] = f"{s['beat']} {STYLE}"
        s["negative"] = NEGATIVE
    F.write_text(json.dumps(shots, indent=2, ensure_ascii=False))
    # text-leak recheck (text/ui only, NOT physical devices)
    bad = re.compile(r'\b(reads?|shows?|displays?|message|dashboard|badge|pop-?up|checkmark|'
                     r'handwritten|printed|caption|label|on-screen|alert)\b', re.I)
    leaks = [(s["heading"], bad.findall(s["beat"])) for s in shots if bad.search(s["beat"])]
    for i, s in enumerate(shots):
        print(f"[{i}] {s['heading']}\n    SEE: {s['beat'][:150]}\n")
    print("TEXT/UI leaks remaining:", len(leaks))
    for h, w in leaks: print("   -", h, "->", set(w))

if __name__ == "__main__":
    main()
