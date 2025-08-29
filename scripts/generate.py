import os, time, glob, yaml, json, pathlib
from dataclasses import dataclass
from typing import List, Dict, Tuple
from rich import print
from rich.table import Table

# Providers
import openai
import anthropic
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



def call_google(model, sys, user, params):
    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    m = genai.GenerativeModel(model)
    t0 = time.time()
    resp = m.generate_content([sys, user], generation_config={"temperature": params.get("temperature", 0.7), "top_p": params.get("top_p", 0.95), "max_output_tokens": params.get("max_output_tokens", 1400)})
    t1 = time.time()
    out = resp.text
    usage = getattr(resp, "usage_metadata", None) or {}
    return out, usage.get("prompt_token_count", 0), usage.get("candidates_token_count", 0), t1 - t0


def call_litellm(model, sys, user, params):
    pass

CALLERS = {
    "openai": call_openai,
    "anthropic": call_anthropic,
    "google": call_google,
    "litellm": call_litellm,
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