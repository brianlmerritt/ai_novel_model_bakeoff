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