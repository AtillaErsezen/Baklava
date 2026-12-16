# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Train a "System One" decision model with Kev, an open Jev-style model: it answers typed
questions about a piece of text (pick an option, yes/no, a level) with probabilities, in one
pass, instead of writing prose.

Repo: https://github.com/jaredpalmer/kev
Data: either Kev's JSONL (one {"state": ..., "questions": {id: {type, instructions, criteria, label}}}
per line), or a table: input text columns plus one column per decision. A column with a few text
values becomes a choice question, a yes/no column a yes-no ("noul") question, and a column with
a few ordered numbers a score question. Override the guess with inputs=[...] and
questions={column: {"type": ..., "levels": [...]}}, and the wording with instructions={column: "..."}.
Score: Kev's benchmark objective on held-out rows (minus the mean log-loss; higher is better).
Output: outputs/kev, a Kev checkpoint. Serve it with Kev's TypeSafe-compatible API:
`uv run --extra serve python -m kev.serve --run <path to outputs/kev> --port 8009` in a Kev checkout.
Benchmark (bench): Kev's public transfer suite, against the checkpoint it started from.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "decision",
    "title": "Decision models, Jev-style (Kev)",
    "repo": "https://github.com/jaredpalmer/kev",
    "license": "Apache-2.0",
    "gpu": "L4",
    "keys": [],
    "params": {"base": "Qwen/Qwen3.5-0.8B-Base", "init_from": "jaredpalmer/kev-0.8b", "epochs": 2,
               "learning_rate": 2e-5, "batch": 1, "accum": 8, "inputs": None, "questions": None, "instructions": {}},
    "candidates": [{"base": "Qwen/Qwen3.5-0.8B-Base", "init_from": "jaredpalmer/kev-0.8b"},
                   {"base": "Qwen/Qwen3.5-4B-Base", "init_from": "jaredpalmer/kev-4b"}],
}

YES, NO = {"1", "true", "yes", "y"}, {"0", "false", "no", "n"}


def guess_questions(df, skip):
    """{column: spec} for the columns that look like decisions, and the text columns left over."""
    pd = need("pandas")
    questions, inputs = {}, []
    for c in df.columns:
        if c in skip:
            continue
        s = df[c].dropna()
        values = set(s.astype(str).str.strip().str.lower())
        if pd.api.types.is_bool_dtype(s) or (len(values) == 2 and values <= YES | NO):
            questions[c] = {"type": "noul"}
        elif pd.api.types.is_numeric_dtype(s) and 2 <= s.nunique() <= 10:
            questions[c] = {"type": "score", "levels": sorted(s.unique().tolist())}
        elif not pd.api.types.is_numeric_dtype(s) and 2 <= s.nunique() <= min(50, max(2, len(s) // 2)):
            questions[c] = {"type": "choice", "options": sorted(s.astype(str).unique().tolist())}
        elif not pd.api.types.is_numeric_dtype(s):
            inputs.append(c)
    return questions, inputs


def requests_from(p):
    """Labelled Kev requests from Kev JSONL or from a table."""
    src = p["data"]
    if src.lower().endswith(".jsonl") and not src.startswith("hf:"):
        with open(fetch(src), encoding="utf-8") as f:
            first = json.loads(f.readline() or "{}")
        if "state" in first and "questions" in first:
            with open(fetch(src), encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
    df = load_table(src, p.get("max_rows"))
    questions = p["questions"] or guess_questions(df, set(p["inputs"] or []))[0]
    inputs = p["inputs"] or guess_questions(df, set(questions))[1]
    if not questions or not inputs:
        raise SystemExit(f"Need input text columns and decision columns; found inputs={inputs}, questions={list(questions)}.")
    log(f"inputs: {inputs}; questions: {json.dumps(questions, default=str)}")
    out = []
    for row in df.to_dict("records"):
        state = str(row[inputs[0]]) if len(inputs) == 1 else {c: str(row[c]) for c in inputs}
        qs = {}
        for col, spec in questions.items():
            value = row.get(col)
            if value is None or (isinstance(value, float) and value != value):
                continue
            words = col.replace("_", " ")
            if spec["type"] == "choice":
                if str(value) not in spec["options"]:
                    continue
                q = {"criteria": {o: None for o in spec["options"]}, "label": str(value),
                     "instructions": f"Which {words} fits best?"}
            elif spec["type"] == "noul":
                q = {"label": str(value).strip().lower() in YES, "instructions": f"Is it {words}?"}
            else:
                levels = [str(v) for v in spec["levels"]]
                if str(value) not in levels:
                    continue
                q = {"criteria": levels, "label": levels.index(str(value)), "instructions": f"What is the {words}?"}
            qs[col] = {"type": spec["type"], **q, "instructions": p["instructions"].get(col, q["instructions"])}
        if qs:
            out.append({"state": state, "questions": qs})
    return out


def main(p):
    train, test = split_rows(requests_from(p))
    out = outdir(p)
    for name, rows in (("train", train), ("test", test)):
        with open(os.path.join(out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
    if not shutil.which("uv"):
        pip("uv")
    uv = shutil.which("uv") or tool("uv")
    repo = clone("https://github.com/jaredpalmer/kev")
    run([uv, "sync"], cwd=repo)
    checkpoint = os.path.join(out, "kev")
    run([uv, "run", "python", "-m", "kev.train", "--data", os.path.join(out, "train.jsonl"), "--base", p["base"],
         *(["--init_from", p["init_from"]] if p["init_from"] else []), "--epochs", p["epochs"],
         "--lr", p["learning_rate"], "--batch", p["batch"], "--accum", p["accum"],
         "--dtype", "bf16" if bf16_ok() else "fp32", "--checkpointing", "1", "--device", "auto",
         "--out", checkpoint], cwd=repo)
    run([uv, "run", "python", "-m", "kev.benchmark", "--run", checkpoint, "--data", os.path.join(out, "test.jsonl"),
         "--out", os.path.join(out, "eval")], cwd=repo)
    with open(os.path.join(out, "eval", "report.json")) as f:
        report = json.load(f)
    finish(p, report.get("objective"), "kev_objective", model=checkpoint, base_model=p["init_from"] or None,
           base=p["base"], train_rows=len(train), test_rows=len(test),
           report={k: report.get(k) for k in ("objective", "clean", "coverage")})
