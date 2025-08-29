"""Minimal SFT job for style tuning on OpenAI‑supported models.
Prepare JSONL with {"messages": [{"role":"system","content":...},{"role":"user","content":...},{"role":"assistant","content": ideal_scene}]} triplets.
"""
import os, json, glob, pathlib
import openai

print("This is not ready for testing, do not use until this message is gone.")
exit(1)

DATA_OUT = "finetune/train.jsonl"
MODEL_BASE = os.environ.get("FT_BASE", "gpt-4.1-mini")  # change to supported base

TEMPLATE_USER = "Write the following scene in the specified style and canon.\n\n[SCENE_BEATS]"

SYSTEM = open("prompts/story_system.md","r",encoding="utf-8").read()
STYLE = open("style/style_guide.md","r",encoding="utf-8").read()
CANON = open("style/canon_notes.md","r",encoding="utf-8").read() if os.path.exists("style/canon_notes.md") else ""

# For demo, we use your gold scenes as targets (replace with human‑edited exemplars when you have them)
SCENES = sorted(glob.glob("manuscript/chapter*_scene*.md"))

pathlib.Path("finetune").mkdir(exist_ok=True)
with open(DATA_OUT, "w", encoding="utf-8") as f:
    for p in SCENES:
        beats = open(p,"r",encoding="utf-8").read()
        user = TEMPLATE_USER.replace("[SCENE_BEATS]", beats)
        sys_full = f"{SYSTEM}\n\n<STYLE_GUIDE>\n{STYLE}\n</STYLE_GUIDE>\n\n<CANON_NOTES>\n{CANON}\n</CANON_NOTES>"
        ideal = open(p, "r", encoding="utf-8").read()  # replace with curated target text
        rec = {"messages": [
            {"role":"system","content": sys_full},
            {"role":"user","content": user},
            {"role":"assistant","content": ideal}
        ]}
        f.write(json.dumps(rec)+"\n")

print("Wrote", DATA_OUT)

# Create the job
client = openai.OpenAI()
file = client.files.create(file=open(DATA_OUT, "rb"), purpose="fine-tune")
job = client.fine_tuning.jobs.create(training_file=file.id, model=MODEL_BASE)
print("Job:", job.id)