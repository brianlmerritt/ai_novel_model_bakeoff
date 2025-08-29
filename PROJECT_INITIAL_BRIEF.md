# AI Novel Model Bake‑Off & Fine‑Tuning Harness

A minimal, reproducible workflow to:

1) Generate four scene drafts from multiple models
2) Shortlist the best models with an AI judge
3) Fine‑tune the most promising model for style
4) Re‑test and compare

> Assumes your manuscript scenes live as Markdown files, e.g. `chapter1_scene1.md` … `chapter2_scene2.md`.

---

## 📁 Project layout

```
.
├── manuscript/
│   ├── chapter1_scene1.md
│   ├── chapter1_scene2.md
│   ├── chapter2_scene1.md
│   └── chapter2_scene2.md
├── style/
│   ├── style_guide.md           # your house style / voice card
│   └── canon_notes.md           # characters, worlds, continuity constraints (optional)
├── prompts/
│   ├── story_system.md          # system prompt template used for all models
│   └── scene_prompt.md          # per‑scene user prompt template
├── configs/
│   └── models.yaml              # which models to test + pricing for cost calc
├── outputs/
│   └── ...                      # generated drafts saved per model/scene
├── eval/
│   ├── rubric.md                # judging rubric (criteria + 1–7 scale)
│   └── results.csv              # scores, costs, latency, notes
└── scripts/
    ├── generate.py              # batch generation across providers
    ├── evaluate.py              # AI‑as‑judge (pairwise + direct scoring)
    └── fine_tune_openai.py      # SFT job for OpenAI‑supported models
```

---

## 🔐 Environment

Set the .env for whatever providers you plan to test (only those used are required):

```text
OPENAI_API_KEY=your_open_ai_key
ANTHROPIC_API_KEY=your_anthropic_key
GOOGLE_API_KEY=your_google_api_key   
```

Create and enable a virtual environment (use your ide if you have one, otherwise...)

```bash
python -m venv .venv
source .venv/bin/activate
```


Install deps:

```bash
pip install -r requirements.txt
```

> If you plan to fine‑tune an open‑source model locally, consider **LLaMA‑Factory** or **Unsloth** (guide links in README of your actual repo).

---

## ✍️ Prompts

**prompts/story_system.md**

```md
You are a professional science‑fiction novelist. Follow the project style guide and canon notes to the letter. Output clean Markdown only.

Style priorities (highest → lowest):
1) Voice & prose rhythm as defined in the style guide
2) Character continuity and motivations from canon notes
3) Worldbuilding consistency and tone
4) Scene beats: honor the provided beat list in order
5) Pacing and paragraphing optimized for readability

Rules:
- Do not invent new canon unless explicitly allowed.
- Keep names, terms, and technology consistent with the canon.
- Prefer concrete sensory detail over exposition.
- Avoid clichés; show, don’t tell.
```

**prompts/scene_prompt.md**

```md
Write the scene described below. Use the system style and canon. Return only the scene in Markdown (no headings beyond what belongs to the story).

[SCENE_BEATS]
```

---

## ⚙️ Model configuration

**configs/models.yaml**

```yaml
# Add/remove as you like. "price" is optional—used for cost estimates when token usage is reported.
# Use provider:model_id format.
models:
  - id: openai:gpt-4.1
    label: GPT-4.1 (OpenAI)
    price: {input_per_million: 3.0, output_per_million: 12.0}
  - id: openai:gpt-4.1-mini
    label: GPT-4.1 mini (OpenAI)
    price: {input_per_million: 0.8, output_per_million: 3.2}
  - id: openai:o4-mini
    label: o4‑mini reasoning (OpenAI)
    price: {input_per_million: 1.0, output_per_million: 4.0}
  - id: anthropic:claude-sonnet-4
    label: Claude Sonnet 4 (Anthropic)
  - id: anthropic:claude-haiku-3
    label: Claude 3 Haiku (Anthropic)
  - id: cohere:command-r-plus
    label: Cohere Command R+ (Cohere)
  - id: google:gemini-1.5-pro
    label: Gemini 1.5 Pro (Google)
  - id: together:meta-llama/Llama-3.1-70B-Instruct-Turbo
    label: Llama 3.1 70B (Together)

# shared generation params
params:
  temperature: 0.8
  top_p: 0.9
  max_output_tokens: 1400
```

---

## 🏃‍♀️ Batch generation

**scripts/generate.py**

```python
import os, time, glob, yaml, json, pathlib
from dataclasses import dataclass
from typing import List, Dict, Tuple
from rich import print
from rich.table import Table

# Providers
import openai
import anthropic
import cohere
import google.generativeai as genai
import requests

MANUSCRIPT_GLOB = "manuscript/chapter*_scene*.md"
STYLE_GUIDE = "style/style_guide.md"
CANON_NOTES = "style/canon_notes.md"
SYSTEM_PATH = "prompts/story_system.md"
SCENE_PROMPT = "prompts/scene_prompt.md"
MODELS_YAML = "configs/models.yaml"
OUT_DIR = pathlib.Path("outputs")

@dataclass
class GenResult:
    model: str
    scene: str
    tokens_in: int
    tokens_out: int
    seconds: float
    path: str


def load_text(p):
    return open(p, "r", encoding="utf-8").read() if os.path.exists(p) else ""


def price(cost_cfg, in_tokens, out_tokens):
    if not cost_cfg: return None
    def usd(million_rate, toks):
        return (million_rate or 0) * (toks / 1_000_000)
    return round(usd(cost_cfg.get("input_per_million"), in_tokens) + usd(cost_cfg.get("output_per_million"), out_tokens), 4)


def call_openai(model, sys, user, params):
    client = openai.OpenAI()
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
        temperature=params.get("temperature", 0.7),
        top_p=params.get("top_p", 0.95),
        max_tokens=params.get("max_output_tokens", 1400),
    )
    t1 = time.time()
    out = resp.choices[0].message.content
    usage = resp.usage or {}
    return out, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), t1 - t0


def call_anthropic(model, sys, user, params):
    client = anthropic.Anthropic()
    t0 = time.time()
    msg = client.messages.create(
        model=model,
        system=sys,
        max_tokens=params.get("max_output_tokens", 1400),
        temperature=params.get("temperature", 0.7),
        top_p=params.get("top_p", 0.95),
        messages=[{"role": "user", "content": user}],
    )
    t1 = time.time()
    out = "".join([b.text for b in msg.content if hasattr(b, "text")])
    usage = getattr(msg, "usage", None) or {}
    return out, usage.get("input_tokens", 0), usage.get("output_tokens", 0), t1 - t0


def call_cohere(model, sys, user, params):
    co = cohere.Client()
    t0 = time.time()
    resp = co.chat(model=model, message=user, temperature=params.get("temperature", 0.7), preamble=sys, max_tokens=params.get("max_output_tokens", 1400))
    t1 = time.time()
    out = resp.text
    usage = getattr(resp, "usage", None) or {}
    return out, usage.get("tokens_input", 0), usage.get("tokens_output", 0), t1 - t0


def call_google(model, sys, user, params):
    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    m = genai.GenerativeModel(model)
    t0 = time.time()
    resp = m.generate_content([sys, user], generation_config={"temperature": params.get("temperature", 0.7), "top_p": params.get("top_p", 0.95), "max_output_tokens": params.get("max_output_tokens", 1400)})
    t1 = time.time()
    out = resp.text
    usage = getattr(resp, "usage_metadata", None) or {}
    return out, usage.get("prompt_token_count", 0), usage.get("candidates_token_count", 0), t1 - t0


def call_together(model, sys, user, params):
    # Simple REST call; you can also pip install together and use its SDK
    headers = {"Authorization": f"Bearer {os.environ.get('TOGETHER_API_KEY')}", "Content-Type": "application/json"}
    t0 = time.time()
    r = requests.post("https://api.together.xyz/v1/chat/completions", json={
        "model": model,
        "messages": [{"role":"system","content":sys},{"role":"user","content":user}],
        "temperature": params.get("temperature", 0.7),
        "top_p": params.get("top_p", 0.95),
        "max_tokens": params.get("max_output_tokens", 1400)
    }, headers=headers, timeout=600)
    r.raise_for_status()
    data = r.json()
    t1 = time.time()
    out = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return out, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), t1 - t0

CALLERS = {
    "openai": call_openai,
    "anthropic": call_anthropic,
    "cohere": call_cohere,
    "google": call_google,
    "together": call_together,
}


def main():
    cfg = yaml.safe_load(open(MODELS_YAML))
    models = cfg["models"]
    params = cfg.get("params", {})

    system = load_text(SYSTEM_PATH)
    style = load_text(STYLE_GUIDE)
    canon = load_text(CANON_NOTES)
    scene_tmpl = load_text(SCENE_PROMPT)

    scenes = sorted(glob.glob(MANUSCRIPT_GLOB))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = []

    for m in models:
        provider, model_id = m["id"].split(":", 1)
        caller = CALLERS[provider]
        print(f"\n[bold]→ {m['label']}[/bold] · {m['id']}")

        for spath in scenes:
            beats = load_text(spath)
            user = scene_tmpl.replace("[SCENE_BEATS]", beats)
            sys_full = f"{system}\n\n<STYLE_GUIDE>\n{style}\n</STYLE_GUIDE>\n\n<CANON_NOTES>\n{canon}\n</CANON_NOTES>"

            out_text, tin, tout, secs = caller(model_id, sys_full, user, params)

            out_path = OUT_DIR / f"{m['label'].replace(' ', '_')}/{pathlib.Path(spath).stem}.md"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            open(out_path, "w", encoding="utf-8").write(out_text)

            usd = price(m.get("price"), tin, tout)
            log.append(GenResult(m["label"], pathlib.Path(spath).name, tin, tout, secs, str(out_path)).__dict__ | {"usd": usd})
            print(f"  └─ {spath}  tokens: in={tin} out={tout}  time={secs:.1f}s  cost≈${usd if usd is not None else '?'}")

    import pandas as pd
    df = pd.DataFrame(log)
    df.to_csv("eval/generation_log.csv", index=False)

    # Pretty table
    table = Table(title="Generation Summary")
    for c in ["model", "scene", "tokens_in", "tokens_out", "seconds", "usd", "path"]:
        table.add_column(c)
    for r in log:
        table.add_row(*[str(r.get(c, "")) for c in ["model","scene","tokens_in","tokens_out","seconds","usd","path"]])
    print(table)

if __name__ == "__main__":
    main()
```

---

## 🧪 AI‑as‑Judge evaluation

**eval/rubric.md**

```md
Score each scene on a 1–7 Likert scale for each criterion, then provide a 3‑sentence justification and 1 actionable suggestion.

Criteria (weight in parentheses):
- Voice & prose fidelity to style guide (3)
- Character consistency and motivation (2)
- Worldbuilding & continuity with canon (2)
- Beat coverage & pacing (2)
- Originality / avoidance of cliché (1)
- Overall coherence & readability (2)

Bias guards:
- Blind the model IDs.
- Normalize for length; do not reward verbosity.
- Penalize hallucinated canon.
```

**scripts/evaluate.py**

```python
import os, glob, json, random, pathlib, yaml
import pandas as pd
from rich import print
from typing import List
import openai

RUBRIC_PATH = "eval/rubric.md"
OUT_DIR = pathlib.Path("outputs")
RESULTS_CSV = "eval/results.csv"

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-4.1-mini")

PROMPT = """
You are a meticulous literary editor.

Task: Evaluate the two candidate scenes A and B against the rubric below. Return JSON with fields:
{
  "winner": "A"|"B"|"tie",
  "scores": {"A": {"voice":1-7, "character":1-7, "canon":1-7, "pacing":1-7, "originality":1-7, "coherence":1-7}, "B": {...}},
  "justification": "3-5 sentences comparing A vs B",
  "suggestion": "One actionable revision suggestion for the winner."
}
Rules:
- Blind to author/model; evaluate text only.
- Ignore length differences unless they harm pacing.
- Deduct for canon violations.

RUBRIC:
<<<RUBRIC>>>
"""

SYSTEM = "Return valid, compact JSON. No markdown, no extra text."


def judge_pair(a_text, b_text, rubric):
    client = openai.OpenAI()
    usr = PROMPT.replace("<<<RUBRIC>>>", rubric).replace("A and B", "A and B (order randomized)")
    # randomize order to reduce position bias
    if random.random() < 0.5:
        A, B = a_text, b_text
        mapback = {"A": "A", "B": "B"}
    else:
        A, B = b_text, a_text
        mapback = {"A": "B", "B": "A"}

    content = f"SCENE A:\n\n{A}\n\nSCENE B:\n\n{B}"
    resp = client.chat.completions.create(model=JUDGE_MODEL, messages=[{"role":"system","content":SYSTEM},{"role":"user","content":usr+"\n\n"+content}], temperature=0.0, max_tokens=800)
    text = resp.choices[0].message.content
    try:
        data = json.loads(text)
    except Exception:
        # retry once with "json repair"
        fixer = client.chat.completions.create(model=JUDGE_MODEL, messages=[{"role":"system","content":"Fix invalid JSON only."},{"role":"user","content":text}], temperature=0)
        data = json.loads(fixer.choices[0].message.content)

    # map back if we swapped order
    data["scores"] = {mapback[k]: v for k, v in data["scores"].items()}
    if data.get("winner") in mapback:
        data["winner"] = mapback[data["winner"]]
    return data


def main():
    rubric = open("%s" % RUBRIC_PATH, "r", encoding="utf-8").read()

    # collect model outputs per scene
    by_scene = {}
    for model_dir in OUT_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        for p in model_dir.glob("*.md"):
            by_scene.setdefault(p.name, {})[model_dir.name] = open(p, "r", encoding="utf-8").read()

    rows = []
    models = sorted({m for d in by_scene.values() for m in d.keys()})

    # pairwise all models per scene
    for scene, drafts in by_scene.items():
        keys = list(drafts.keys())
        for i in range(len(keys)):
            for j in range(i+1, len(keys)):
                A, B = keys[i], keys[j]
                res = judge_pair(drafts[A], drafts[B], rubric)
                rows.append({
                    "scene": scene,
                    "A": A, "B": B,
                    "winner": res.get("winner"),
                    "scores_json": json.dumps(res.get("scores")),
                    "justification": res.get("justification",""),
                    "suggestion": res.get("suggestion",""),
                })
                print(f"{scene}: {A} vs {B} → winner: {res.get('winner')}")

    df = pd.DataFrame(rows)
    # aggregate simple Elo‑like points
    points = {}
    for _, r in df.iterrows():
        if r.winner == r.A:
            points[r.A] = points.get(r.A, 0) + 1
        elif r.winner == r.B:
            points[r.B] = points.get(r.B, 0) + 1
        else:
            points[r.A] = points.get(r.A, 0) + 0.5
            points[r.B] = points.get(r.B, 0) + 0.5

    score_df = pd.DataFrame([{"model": m, "pairwise_points": points.get(m, 0)} for m in models]).sort_values("pairwise_points", ascending=False)
    df.to_csv(RESULTS_CSV, index=False)
    score_df.to_csv("eval/leaderboard.csv", index=False)
    print("Saved:", RESULTS_CSV, "& eval/leaderboard.csv")

if __name__ == "__main__":
    main()
```

---

## 🎯 Shortlisting

Use `eval/leaderboard.csv` (pairwise points across scenes). Combine with cost/latency from `eval/generation_log.csv` to pick a shortlist, e.g. top‑2 quality and one value model.

---

## 🎛️ Fine‑tuning (OpenAI SFT)

**scripts/fine_tune_openai.py**

```python
"""Minimal SFT job for style tuning on OpenAI‑supported models.
Prepare JSONL with {"messages": [{"role":"system","content":...},{"role":"user","content":...},{"role":"assistant","content": ideal_scene}]} triplets.
"""
import os, json, glob, pathlib
import openai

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
```

> After training completes, update `configs/models.yaml` to include your new fine‑tuned model ID and re‑run generation + evaluation.

---

## 📝 Notes

- Use **version‑pinned model IDs** in production; aliases are convenient for tests but can drift.
- Keep the judge **separate** from candidates (e.g., use a strong but affordable model as judge).
- Randomize pair order and blind model names to reduce bias; run multiple judging passes with different seeds if you want extra rigor.
- For open‑source fine‑tuning, try **LLaMA‑Factory** or **Unsloth** (QLoRA). Export to GGUF/SAFETensors and serve via vLLM/TGI or an API host (Together, Fireworks) for the same harness.

---

## ▶️ Quickstart

```bash
# 1) Generate drafts
python scripts/generate.py

# 2) Evaluate with AI judge (pairwise)
JUDGE_MODEL=gpt-4.1-mini python scripts/evaluate.py

# 3) Inspect eval/leaderboard.csv and eval/generation_log.csv

# 4) (Optional) Fine‑tune top cost‑effective model on your exemplars
FT_BASE=gpt-4.1-mini python scripts/fine_tune_openai.py

# 5) Add the new model to configs/models.yaml and re‑run steps 1–2