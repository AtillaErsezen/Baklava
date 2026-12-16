# /// script
# requires-python = ">=3.10"
# dependencies = ["litgpt[all]"]
# ///
"""Train a small GPT-style language model from scratch on your own text with LitGPT.

Repo: https://github.com/Lightning-AI/litgpt
Data: .txt files (one file, a folder or an archive), or a table with a text column.
Score: validation loss on the last 5% of the text (lower is better), from LitGPT's CSV log.
Output: outputs/pretrain/final (chat with `litgpt chat outputs/pretrain/final`) and outputs/sample.txt.
Benchmark (bench): LitGPT evaluate (lm-evaluation-harness).
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "pretrain",
    "title": "Train an LLM from scratch (LitGPT)",
    "repo": "https://github.com/Lightning-AI/litgpt",
    "license": "Apache-2.0",
    "gpu": "T4",
    "keys": [],
    "params": {"model": "pythia-14m", "tokenizer": "EleutherAI/pythia-14m", "max_tokens": 20_000_000,
               "learning_rate": 0.005, "warmup_steps": 200, "columns": None, "prompt": "Once upon a time"},
    "candidates": [{"model": "pythia-14m", "tokenizer": "EleutherAI/pythia-14m"},
                   {"model": "pythia-70m", "tokenizer": "EleutherAI/pythia-70m"}],
}


def main(p):
    import csv

    out = outdir(p)
    src = p["data"]
    path = None if src.startswith(("hf:", "openml:")) else fetch(src)
    if path and (os.path.isdir(path) or path.lower().endswith(".txt")):
        files = sorted(glob.glob(os.path.join(path, "**", "*.txt"), recursive=True)) if os.path.isdir(path) else [path]
        text = "\n\n".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
    else:
        cols = p.get("columns") or {}
        text = "\n\n".join(str(t) for t in (pick(r, "text", cols) for r in records(p)) if t is not None)
    if len(text) < 10_000:
        raise SystemExit("Need more text: at least about 10,000 characters.")
    cut = text.rfind("\n", 0, int(len(text) * 0.95))
    cut = cut if cut > 0 else int(len(text) * 0.95)
    chunk = 50_000_000  # LitGPT suggests files of about 50 MB
    for name, part in (("train", text[:cut]), ("val", text[cut:])):
        os.makedirs(os.path.join(out, "text", name), exist_ok=True)
        for i in range(0, len(part), chunk):
            with open(os.path.join(out, "text", name, f"{i // chunk:04d}.txt"), "w", encoding="utf-8") as f:
                f.write(part[i:i + chunk])

    litgpt = tool("litgpt")
    run([litgpt, "download", p["tokenizer"], "--tokenizer_only", "true"], cwd=out)
    run([litgpt, "pretrain", p["model"], "--tokenizer_dir", os.path.join("checkpoints", p["tokenizer"]),
         "--data", "TextFiles", "--data.train_data_path", os.path.join(out, "text", "train"),
         "--data.val_data_path", os.path.join(out, "text", "val"), "--train.max_tokens", str(p["max_tokens"]),
         "--train.lr_warmup_steps", str(p["warmup_steps"]), "--optimizer", "AdamW",
         "--optimizer.lr", str(p["learning_rate"]), "--out_dir", os.path.join(out, "pretrain"),
         "--logger_name", "csv"], cwd=out)

    val_loss = None
    for log_file in glob.glob(os.path.join(out, "pretrain", "**", "metrics.csv"), recursive=True):
        with open(log_file) as f:
            losses = [float(r["val_loss"]) for r in csv.DictReader(f) if r.get("val_loss")]
        val_loss = losses[-1] if losses else val_loss
    final = os.path.join(out, "pretrain", "final")
    try:
        sample = subprocess.run([litgpt, "generate", final, "--prompt", p["prompt"], "--max_new_tokens", "100"],
                                capture_output=True, text=True, cwd=out, timeout=600).stdout
        with open(os.path.join(out, "sample.txt"), "w") as f:
            f.write(sample)
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"Sampling failed: {e}")
    finish(p, val_loss, "val_loss", higher_is_better=False, model=final, architecture=p["model"],
           train_chars=cut, val_chars=len(text) - cut)
