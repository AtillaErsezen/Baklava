"""
AI Factory: one entry point to train and fine-tune models with the open-source tools and hosted
APIs that already do it well. Each recipe in recipes/ wraps one of them. The factory turns a
recipe plus your data into a self-contained Python job, runs candidates in parallel here and keeps
the one with the best test score, or exports the jobs for another platform.

  uv run factory.py list
  uv run factory.py show llm_unsloth
  uv run factory.py run tabular_flaml --data data/churn.csv --set target=Churn
  uv run factory.py run stt_whisper --data hf:org/speech --sweep base_model=openai/whisper-base,openai/whisper-small --target kaggle
  uv run factory.py auto --data tickets.csv --goal "route support tickets"   # the agent picks recipes and candidates
  uv run factory.py compare runs/<run_id>

Targets: local (run now), script, notebook (Colab/Jupyter), kaggle, skypilot (AWS, GCP, Azure,
Kubernetes, RunPod, Lambda, Vast, ...), modal, hf-jobs.

Then benchmark, ship and report:

  uv run factory.py run llm_unsloth --data chats.jsonl --bench quick --ship hf:me/my-model --ship ollama:me/my-model
  uv run factory.py bench --model Qwen/Qwen3-1.7B --task llm --suite math --target kaggle
  uv run factory.py ship runs/<run_id> --to github:me/models
  uv run factory.py report runs/<run_id> --copy
"""
import argparse
import ast
import base64
import glob
import json
import os
import pprint
import re
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.parse
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.abspath(__file__))
RECIPES = os.path.join(ROOT, "recipes")
sys.path.insert(0, RECIPES)
import _bench as bench_lib  # noqa: E402
import _common as common  # noqa: E402
import agent  # noqa: E402  (the agent loop, event stream and saving)

IMPORT = "from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here"
BENCH_IMPORT = "from _common import *  # noqa: F403 -- for imports from factory.py; dropped when pasted into a job"
TARGETS = ("local", "script", "notebook", "kaggle", "skypilot", "modal", "hf-jobs")
SHARED = {"data", "name", "recipe", "task", "max_rows", "push_to_hub", "out", "bench", "bench_base"}  # every job takes these
EMBED_LIMIT = 5 * 2 ** 20  # local data files up to this size travel inside exported notebooks
GPUS = {  # a recipe's GPU class -> the name each platform uses (smallest that fits the defaults)
    "T4": {"skypilot": "{T4: 1, L4: 1, A10G: 1}", "modal": "T4", "hf-jobs": "t4-small"},
    "L4": {"skypilot": "{L4: 1, A10G: 1, L40S: 1, A100: 1}", "modal": "L4", "hf-jobs": "l4x1"},
    "A100": {"skypilot": "{A100-80GB: 1, H100: 1}", "modal": "A100-80GB", "hf-jobs": "a100-large"},
}
AUTO = {  # task -> recipes the agentless `auto` tries (hosted ones only with --allow-paid)
    "tabular": ["tabular_flaml", "tabular_autogluon"], "clustering": ["cluster_sklearn"], "vision": ["vision_yolo"],
    "llm": ["llm_unsloth"], "vlm": ["vlm_unsloth"], "pretrain": ["llm_pretrain_litgpt"], "decision": ["decision_kev"],
    "image": ["diffusion_aitoolkit"], "video": ["diffusion_aitoolkit"], "tts": ["tts_piper", "tts_f5"],
    "stt": ["stt_whisper"],
}
GOAL_WORDS = {  # goal keywords that settle a task the data leaves open
    "clustering": ("cluster", "segment", "group similar", "unsupervised"),
    "video": ("video", "animation", "motion"),
    "stt": ("transcri", "speech to text", "speech-to-text", "asr", "dictation", "recogni"),
    "tts": ("voice", "speak", "text to speech", "text-to-speech", "tts", "narrat", "read aloud"),
    "pretrain": ("from scratch", "pretrain", "pre-train"),
}


# ------------------------------------------------------------------ registry and rendering

def recipes():
    """{name: recipe} from recipes/*.py, read without importing them (their imports are heavy):
    the RECIPE literal, the inline-dependency header, the docstring and the source."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RECIPES, "*.py"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name.startswith("_"):
            continue
        with open(path, encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src)
        recipe = next(ast.literal_eval(n.value) for n in tree.body
                      if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "RECIPE")
        header = re.search(r"^# /// script\n(.*?)^# ///$", src, re.M | re.S)
        meta = tomllib.loads("\n".join(line[2:] for line in header.group(1).splitlines()))
        tasks = recipe["task"] if isinstance(recipe["task"], list) else [recipe["task"]]
        out[name] = {**recipe, "name": name, "tasks": tasks, "path": path, "source": src,
                     "deps": meta.get("dependencies", []), "python": meta.get("requires-python"),
                     "doc": ast.get_docstring(tree), "hosted": recipe.get("hosted", False)}
    return out


def render(recipe, params):
    """One runnable script: the recipe (with its inline-dependency header for `uv run`), the shared
    and benchmark helpers pasted in, and the parameters. After training it benchmarks and ships."""
    with open(os.path.join(RECIPES, "_common.py"), encoding="utf-8") as f:
        helpers = f.read().rstrip() + "\n\n\n"
    with open(os.path.join(RECIPES, "_bench.py"), encoding="utf-8") as f:
        helpers += f.read().replace(BENCH_IMPORT + "\n", "").rstrip() + "\n"
    if IMPORT not in recipe["source"]:
        raise SystemExit(f"{recipe['path']} must contain the line: {IMPORT}")
    return (recipe["source"].replace(IMPORT, helpers).rstrip() + "\n\n\nPARAMS = "
            + pprint.pformat(params, sort_dicts=False, width=110)
            + '\n\nif __name__ == "__main__":\n'
              '    PARAMS["data"] = os.environ.get("FACTORY_DATA") or PARAMS["data"]  # notebooks can repoint the data\n'
              "    main(PARAMS)\n"
              "    after(PARAMS)  # benchmark (bench) and push to the Hugging Face Hub (push_to_hub)\n")


def parse_value(text):
    """A --set value: JSON when it parses (numbers, true, lists, objects), else the plain string."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def make_params(recipe, cand_name, data, task, overrides, push_to_hub=None, max_rows=None, bench=None):
    """The job's PARAMS: the recipe defaults, the shared keys and the overrides (checked)."""
    unknown = set(overrides) - set(recipe["params"]) - SHARED
    if unknown:
        raise SystemExit(f"{recipe['name']} has no parameter {sorted(unknown)}. It takes: {sorted(recipe['params'])}")
    return {**recipe["params"], "recipe": recipe["name"], "name": cand_name, "data": data, "task": task,
            "max_rows": max_rows, "push_to_hub": push_to_hub, "bench": bench, **overrides}


# ------------------------------------------------------------------ data profiling (cheap, for choosing a task)

def _api(url):
    headers = {"User-Agent": "ai-factory"}
    if os.getenv("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
        return json.load(r)


def sample_table(source):
    """(first rows as a DataFrame, total rows or None, media {column: 'image'|'audio'|[class names]}).
    Hugging Face datasets are sampled through the dataset viewer API, without downloading them."""
    import pandas as pd

    if not source.startswith("hf:"):
        df = common.load_table(source)
        return df.head(200), len(df), {}
    name, config, split = (source[3:].split(":") + [None, None])[:3]
    viewer = "https://datasets-server.huggingface.co"
    try:
        if not config:
            config = _api(f"{viewer}/splits?dataset={urllib.parse.quote(name)}")["splits"][0]["config"]
        q = urllib.parse.urlencode({"dataset": name, "config": config, "split": split or "train"})
        first = _api(f"{viewer}/first-rows?{q}")
        sizes = _api(f"{viewer}/size?{q}").get("size", {})
    except Exception as e:
        raise SystemExit(f"Could not read Hugging Face dataset '{name}': {e}") from None
    df = pd.DataFrame([r["row"] for r in first["rows"]])
    media = {}
    for f in first["features"]:
        kind = f["type"].get("_type")
        if kind in ("Image", "Audio"):
            media[f["name"]] = kind.lower()
        elif kind == "ClassLabel":
            names = media[f["name"]] = f["type"]["names"]
            df[f["name"]] = df[f["name"]].map(lambda i, names=names: names[i] if isinstance(i, int) and i >= 0 else None)
    return df, (sizes.get("split") or sizes.get("config") or {}).get("num_rows"), media


def guess_from_table(df, media=None):
    """{'task', 'mapping' (field -> column), 'questions'} guessed from a table's columns."""
    import pandas as pd

    media = media or {}
    lower = {str(c).lower(): c for c in df.columns}
    cols = {f: lower[a] for f, names in common.ALIASES.items() for a in reversed(names) if a in lower}
    is_text = lambda s: s.dtype == object or pd.api.types.is_string_dtype(s)  # noqa: E731

    def holding(kind, exts):
        hits = [c for c, k in media.items() if k == kind]
        hits += [c for c in df.columns if is_text(df[c]) and len(df[c].dropna()) and
                 df[c].dropna().astype(str).str.lower().str.endswith(exts).mean() > 0.9]
        return hits[0] if hits else None

    audio, image = holding("audio", common.AUDIO), holding("image", common.IMAGES)
    if audio:
        return {"task": None, "mapping": {**cols, "audio": audio}, "questions": {}}
    if image:
        task = "vlm" if "prompt" in cols and "response" in cols else "image"
        return {"task": task, "mapping": {**cols, "image": image}, "questions": {}}
    if {"messages", "conversations"} & set(lower) or ("prompt" in cols and "response" in cols) or "chosen" in lower:
        return {"task": "llm", "mapping": cols, "questions": {}}
    questions, inputs = {}, []
    for c in df.columns:
        if isinstance(media.get(c), list):
            questions[c] = {"type": "choice", "options": media[c]}
            continue
        s = df[c].dropna()
        values = set(s.astype(str).str.strip().str.lower())
        if pd.api.types.is_bool_dtype(s) or (len(values) == 2 and values <= {"yes", "no", "true", "false", "0", "1"}):
            questions[c] = {"type": "noul"}
        elif not pd.api.types.is_numeric_dtype(s) and 1 < s.nunique() <= min(50, max(2, len(s) // 2)):
            questions[c] = {"type": "choice", "options": sorted(s.astype(str).unique())}
        elif is_text(s) and s.astype(str).str.len().mean() > 30:
            inputs.append(c)
    if inputs and questions:
        return {"task": "decision", "mapping": {**cols, "inputs": inputs}, "questions": questions}
    if inputs and len(df.columns) == 1:
        return {"task": "pretrain", "mapping": cols, "questions": {}}
    return {"task": "tabular" if len(df.columns) > 1 else None, "mapping": cols, "questions": {},
            "target_suggestion": str(df.columns[-1])}


def profile(data):
    """What the data looks like, read cheaply, and a guessed task: a table's columns and first rows,
    or the mix of files in a folder or zip. Remote kaggle:, openml: and URL sources are not inspected."""
    if data.startswith(("kaggle:", "openml:", "http://", "https://")):
        return {"source": data, "task": None, "note": "Not inspected here; the job downloads it."}
    if data.startswith("hf:") or (os.path.isfile(data) and data.lower().endswith(common.TABLES)):
        df, rows, media = sample_table(data)
        short = lambda v: v if not isinstance(v, str) or len(v) <= 200 else v[:200] + "..."  # noqa: E731
        sample = json.loads(df.head(3).to_json(orient="records", default_handler=str))
        return {"source": data, "rows": rows, "columns": {str(c): str(t) for c, t in df.dtypes.items()},
                "sample_rows": [{c: short(v) for c, v in r.items()} for r in sample], **guess_from_table(df, media)}
    if os.path.isdir(data):
        names = [os.path.relpath(f, data) for f in glob.glob(os.path.join(data, "**", "*"), recursive=True) if os.path.isfile(f)]
    elif data.lower().endswith(".zip") and os.path.isfile(data):
        import zipfile
        with zipfile.ZipFile(data) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
    elif data.lower().endswith(".txt") and os.path.isfile(data):
        return {"source": data, "files": {".txt": 1}, "task": "pretrain"}
    else:
        raise SystemExit(f"Data not found or not understood: {data}")
    lowered = [n.lower() for n in names]
    count = lambda exts: sum(n.endswith(exts) for n in lowered)  # noqa: E731
    files = {"images": count(common.IMAGES), "captions": count((".txt",)), "audio": count(common.AUDIO),
             "videos": count((".mp4", ".mov", ".webm")), "tables": count(common.TABLES), "yaml": count((".yaml", ".yml"))}
    image_dirs = {os.path.dirname(n) for n in lowered if n.endswith(common.IMAGES)}
    if files["yaml"] and files["images"]:
        task = "vision"  # YOLO detection data
    elif files["images"] and len(image_dirs) > 1 and files["captions"] < files["images"] / 2:
        task = "vision"  # one folder per class
    elif files["images"]:
        task = "image"
    elif files["audio"]:
        task = None  # speech-to-text or text-to-speech: the goal decides
    elif files["captions"] and not files["tables"]:
        task = "pretrain"
    else:
        task = None
    return {"source": data, "files": files, "examples": names[:8], "task": task}


def choose_task(prof, goal, task=None):
    """The task to train: the user's --task, else the data's guess refined by goal keywords."""
    if task:
        return task
    goal, guess = (goal or "").lower(), prof.get("task")
    said = [t for t, words in GOAL_WORDS.items() if any(w in goal for w in words)]
    if guess == "tabular" and "clustering" in said:
        return "clustering"
    if guess == "image" and "video" in said:
        return "video"
    if guess == "llm" and "pretrain" in said:
        return "pretrain"
    if guess is None and (prof.get("files", {}).get("audio") or "audio" in prof.get("mapping", {})):
        return next((t for t in said if t in ("stt", "tts")), None)
    return guess or next(iter(said), None)


def search_models(task, query=None, max_params=None):
    """Open, most-downloaded transformers models on the Hub for llm, vlm or stt."""
    pipeline = {"llm": "text-generation", "vlm": "image-text-to-text", "stt": "automatic-speech-recognition"}.get(task)
    if not pipeline:
        return []
    q = urllib.parse.urlencode({"pipeline_tag": pipeline, "library": "transformers", "sort": "downloads",
                                "direction": "-1", "limit": "60", **({"search": query} if query else {})})
    found = _api(f"https://huggingface.co/api/models?{q}&expand[]=safetensors&expand[]=downloads&expand[]=gated")
    out = []
    for m in found:
        size = (m.get("safetensors") or {}).get("total")
        if not size or (m.get("gated") and not os.getenv("HF_TOKEN")) or (max_params and size > max_params):
            continue
        out.append({"id": m["id"], "params_millions": round(size / 1e6), "downloads": m.get("downloads")})
    return out[:15]


# ------------------------------------------------------------------ targets: write jobs and launch files

def _slug(text):
    return re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-")


def _local_data(data):
    """Absolute path for local data, None for remote sources (hf:, kaggle:, openml:, URLs) or none."""
    return None if not data or re.match(r"^(hf|kaggle|openml):|^https?://", data) else os.path.abspath(data)


def write_jobs(cands, run_dir, data):
    """Write <run_dir>/<candidate>/job.py for every candidate, with `data` as the data path."""
    folders = []
    for c in cands:
        folder = os.path.join(run_dir, c["name"])
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "job.py"), "w", encoding="utf-8") as f:
            f.write(render(c["recipe"], {**c["params"], "data": data}))
        folders.append(folder)
    return folders


def _keys(cands):
    return sorted({k for c in cands for k in c["recipe"]["keys"]})


def _gpu(cands):
    """The largest GPU class any candidate needs, or None when all run on a CPU."""
    order = [None, "T4", "L4", "A100"]
    return max((c["recipe"]["gpu"] for c in cands), key=order.index)


def export_notebook(cands, run_dir, data, kaggle_user=None, kaggle=False):
    """One notebook (Jupyter, Colab or Kaggle) that installs everything, writes every candidate's
    job, runs them in parallel (one per GPU), and prints the leaderboard and the winner. `data`
    is the original data source."""
    local = _local_data(data)
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}  # noqa: E731
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}  # noqa: E731
    deps = sorted({d for c in cands for d in c["recipe"]["deps"]})
    keys = _keys(cands)
    gpu = _gpu(cands)
    cells = [md(
        f"# AI Factory: {', '.join(sorted({c['recipe']['title'] for c in cands}))}\n\n"
        f"{len(cands)} candidate(s): {', '.join(c['name'] for c in cands)}. They train in parallel, one per GPU, "
        "and the one with the best test score wins.\n\n"
        + ("**Kaggle:** in the right panel set *Accelerator* to *GPU T4 x2* and turn *Internet* on. "
           if gpu else "")
        + "**Colab:** *Runtime > Change runtime type > GPU*. "
        + (f"Add these secrets (Kaggle: *Add-ons > Secrets*; Colab: the key icon): {', '.join(keys)}. " if keys else "")
        + "Then run all cells.")]
    if deps:
        cells.append(code("%pip install -q " + " ".join(shlex.quote(d) for d in deps)))
    if local and os.path.isfile(local) and os.path.getsize(local) <= EMBED_LIMIT:
        name = re.sub(r"[^\w.-]", "_", os.path.basename(local))
        with open(local, "rb") as f:
            payload = base64.b64encode(f.read()).decode()
        cells.append(code(f'import base64, os\nos.makedirs("data", exist_ok=True)\nwith open("data/{name}", "wb") as f:\n'
                          f'    f.write(base64.b64decode("{payload}"))\nDATA = os.path.abspath("data/{name}")'))
        cells[0]["source"] += f"\n\nThe data (`{name}`) is embedded in this notebook: keep it private if the data is."
    elif local:
        where = "/kaggle/input/YOUR-DATASET" if kaggle else "/content/YOUR-DATA"
        cells.append(code(f'DATA = "{where}"  # upload {os.path.basename(local)} (Kaggle: as a dataset; Colab: files panel) and put its path here'))
    else:
        cells.append(code(f"DATA = {data!r}"))
    cells.append(code("%%writefile _common.py\n" + open(os.path.join(RECIPES, "_common.py"), encoding="utf-8").read()))
    cells.append(code("import os\nfor d in " + repr([c["name"] for c in cands]) + ":\n    os.makedirs(d, exist_ok=True)"))
    for c in cands:
        cells.append(code(f"%%writefile {c['name']}/job.py\n" + render(c["recipe"], c["params"])))
    cells.append(code(
        "import json, os\nimport _common\n\nos.environ[\"FACTORY_DATA\"] = DATA\n"
        f"for key in {keys!r}:\n    _common.secret(key, required=False)  # notebook secrets -> environment for the jobs\n"
        f"results = _common.run_jobs({[c['name'] for c in cands]!r})\nwinner = _common.pick_winner(results)\n"
        "for r in results:\n    print(r.get('name'), '|', r.get('metric'), '=', r.get('score') if r['ok'] else 'FAILED (see job.log)')\n"
        "print('\\nWinner:', winner['name'] if winner else 'none (no comparable test scores)')\n"
        "json.dump({'results': results, 'winner': winner}, open('summary.json', 'w'), indent=2, default=str)"))
    cells.append(md("## Download\n\nEach candidate's model is in `<candidate>/outputs/` (Kaggle: the *Output* tab after "
                    "*Save Version*; Colab: the files panel). `summary.json` holds every score. Text models include a "
                    "`.gguf` file and a `Modelfile`: `ollama create my-model -f Modelfile`."))
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    path = os.path.join(run_dir, "notebook.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    lines = [f"Notebook: {path}"]
    if kaggle:
        slug = _slug(f"ai-factory-{os.path.basename(run_dir)}")
        user = kaggle_user or os.environ.get("KAGGLE_USERNAME") or "YOUR-KAGGLE-USERNAME"
        meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "notebook.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": bool(gpu), "enable_internet": True,
                "dataset_sources": [c["params"]["data"][7:] for c in cands[:1] if c["params"]["data"].startswith("kaggle:")],
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
        if gpu:
            meta["machine_shape"] = "NvidiaTeslaT4"  # 2x T4, 16 GB each
        with open(os.path.join(run_dir, "kernel-metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if gpu in ("L4", "A100"):
            lines.append(f"Note: a candidate is sized for a {gpu} (24 GB+); Kaggle's T4s have 16 GB, so pick a smaller model if it runs out of memory.")
        lines += [f"Push and run it on Kaggle: kaggle kernels push -p {run_dir}",
                  f"Then: kaggle kernels status {user}/{slug} ; kaggle kernels output {user}/{slug} -p {run_dir}/kaggle-output"]
    else:
        lines.append("Open it in Jupyter, or upload it to Colab (File > Upload notebook).")
    return lines


def export_skypilot(cands, run_dir, folders, local):
    """A SkyPilot task per candidate (any cloud or Kubernetes SkyPilot knows) and launch.sh.
    `local` is the local data path to upload, or None."""
    launch = ["#!/usr/bin/env bash", "# Needs `pip install skypilot[<your clouds>]` and `sky check`.", "set -euo pipefail",
              'cd "$(dirname "$0")"']
    launch += ['ENVS=(); for k in ' + " ".join(["HF_TOKEN", *_keys(cands)]) + '; do [ -n "${!k:-}" ] && ENVS+=(--env "$k"); done']
    for i, (c, folder) in enumerate(zip(cands, folders)):
        gpu = c["recipe"]["gpu"]
        lines = [f"name: {_slug(c['name'])}", "resources:",
                 f"  accelerators: {GPUS[gpu]['skypilot']}" if gpu else "  cpus: 4+", "  disk_size: 256",
                 f"workdir: {json.dumps(folder)}"]
        if local:
            lines += ["file_mounts:", f"  {json.dumps('/data/' + os.path.basename(local))}: {json.dumps(local)}"]
        lines += ["setup: |", "  pip install -q uv", "run: |", "  uv run job.py"]
        with open(os.path.join(folder, "task.yaml"), "w") as f:
            f.write("\n".join(lines) + "\n")
        cluster = f"aif-{_slug(os.path.basename(run_dir))[-8:]}-{i + 1}"
        launch.append(f'sky launch -y -d -c {cluster} ${{ENVS[@]+"${{ENVS[@]}}"}} {shlex.quote(c["name"])}/task.yaml')
    with open(os.path.join(run_dir, "launch.sh"), "w") as f:
        f.write("\n".join(launch) + "\n")
    os.chmod(os.path.join(run_dir, "launch.sh"), 0o755)
    return [f"SkyPilot tasks: {run_dir}/<candidate>/task.yaml; start all: bash {run_dir}/launch.sh",
            "When a job is done: rsync -Pavz <cluster>:~/sky_workdir/outputs/ <candidate>/outputs/ then sky down <cluster>",
            f"Then pick the winner: uv run factory.py compare {run_dir}"]


def export_modal(cands, run_dir, folders, local):
    """A Modal app per candidate; outputs land in the Modal volume 'ai-factory'. `local` is the
    local data path to upload, or None."""
    run_id = os.path.basename(run_dir)
    launch = ["#!/usr/bin/env bash", "# Needs `pip install modal` and `modal setup`.", "set -euo pipefail", 'cd "$(dirname "$0")"']
    for c, folder in zip(cands, folders):
        gpu = c["recipe"]["gpu"]
        add_data = ""
        if local:
            method = "add_local_dir" if os.path.isdir(local) else "add_local_file"
            add_data = f"\n    .{method}({local!r}, {('/data/' + os.path.basename(local))!r})"
        pip = f"    .pip_install(*{c['recipe']['deps']!r})\n" if c["recipe"]["deps"] else ""
        src = f'''"""Run candidate {c['name']} ({c['recipe']['title']}) on Modal: modal run modal_job.py"""
import os
import subprocess

import modal

KEYS = {["HF_TOKEN", *c["recipe"]["keys"]]!r}
app = modal.App({_slug("ai-factory-" + c["name"])!r})
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "cmake", "ninja-build", "ffmpeg")
{pip}    .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "job.py"), "/root/job.py"){add_data}
)
volume = modal.Volume.from_name("ai-factory", create_if_missing=True)


@app.function(image=image, gpu={(GPUS[gpu]["modal"] if gpu else None)!r}, timeout=24 * 3600, volumes={{"/vol": volume}},
              secrets=[modal.Secret.from_dict({{k: os.environ[k] for k in KEYS if os.environ.get(k)}})])
def train():
    work = "/vol/{run_id}/{c['name']}"
    os.makedirs(work, exist_ok=True)
    try:
        subprocess.run(["python", "/root/job.py"], cwd=work, check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    train.remote()
    print("Outputs: modal volume get ai-factory {run_id}/{c['name']}/outputs ./outputs")
'''
        with open(os.path.join(folder, "modal_job.py"), "w") as f:
            f.write(src)
        launch.append(f"(cd {shlex.quote(c['name'])} && modal run modal_job.py) &")
    launch.append("wait")
    with open(os.path.join(run_dir, "launch.sh"), "w") as f:
        f.write("\n".join(launch) + "\n")
    os.chmod(os.path.join(run_dir, "launch.sh"), 0o755)
    return [f"Modal apps: {run_dir}/<candidate>/modal_job.py; start all: bash {run_dir}/launch.sh",
            f"Outputs: modal volume get ai-factory {run_id}/<candidate>/outputs {run_dir}/<candidate>/outputs",
            f"Then pick the winner: uv run factory.py compare {run_dir}"]


def export_hf_jobs(cands, run_dir, folders, local):
    """An `hf jobs uv run` command per candidate (Hugging Face Jobs, pay as you go). `local` is the
    local data path to mount, or None."""
    launch = ["#!/usr/bin/env bash", "# Needs `pip install huggingface_hub` and `hf auth login`; a job's files vanish when it ends,",
              "# so every candidate pushes its outputs to the Hub repo in its push_to_hub parameter.", "set -euo pipefail",
              'cd "$(dirname "$0")"']
    for c in cands:
        if not c["params"].get("push_to_hub"):
            raise SystemExit("hf-jobs keeps nothing after a job ends: pass --push-to-hub <user>/<repo>.")
        gpu = c["recipe"]["gpu"]
        mount = ""
        if local:
            src = local if os.path.isdir(local) else os.path.dirname(local)
            mount = f" -v {shlex.quote(src)}:/data/{shlex.quote(os.path.basename(src))}"
        secrets = " ".join(f"--secrets {k}" for k in ["HF_TOKEN", *c["recipe"]["keys"]])
        launch.append(f"hf jobs uv run --flavor {GPUS[gpu]['hf-jobs'] if gpu else 'cpu-upgrade'} --timeout 12h {secrets}"
                      f"{mount} -d --name {_slug(c['name'])} {shlex.quote(c['name'])}/job.py")
    with open(os.path.join(run_dir, "launch.sh"), "w") as f:
        f.write("\n".join(launch) + "\n")
    os.chmod(os.path.join(run_dir, "launch.sh"), 0o755)
    return [f"Start all on Hugging Face Jobs: bash {run_dir}/launch.sh (watch with: hf jobs ls)",
            "Outputs go to each candidate's push_to_hub repo; download them into <candidate>/outputs "
            f"(hf download <repo> --local-dir {run_dir}/<candidate>/outputs), then: uv run factory.py compare {run_dir}"]


def remote_data(target, data):
    """The data path a job sees on the target platform."""
    local = _local_data(data)
    if not local:
        return data
    if target in ("local", "script"):
        return local
    if target == "hf-jobs" and os.path.isfile(local):
        return f"/data/{os.path.basename(os.path.dirname(local))}/{os.path.basename(local)}"
    if target in ("skypilot", "modal", "hf-jobs"):
        return f"/data/{os.path.basename(local)}"
    return data  # notebooks get DATA through the FACTORY_DATA environment variable


def execute(cands, target, args, run_dir):
    """Write the candidates' jobs for the target, then run them (local) or print how to launch them.
    Returns the results of a local run, else []."""
    os.makedirs(run_dir, exist_ok=True)
    source = cands[0]["params"]["data"]
    local = _local_data(source)  # read before the params point at the platform's copy
    journal(run_dir, "train", target=target, data=source, task=cands[0]["params"]["task"],
            bench=cands[0]["params"].get("bench"),
            candidates=[{"name": c["name"], "recipe": c["recipe"]["name"], "changed": _changed(c["recipe"], c["params"])}
                        for c in cands])
    for c in cands:
        c["params"]["data"] = remote_data(target, source)
    if target == "local":
        need_gpu = [c["name"] for c in cands if c["recipe"]["gpu"]]
        if need_gpu and not common.gpu_count() and not args.force:
            raise SystemExit(f"{need_gpu} need an NVIDIA GPU and this machine has none. Export them instead "
                             "(--target kaggle, notebook, skypilot, modal or hf-jobs), or pass --force.")
        missing = [k for k in _keys(cands) if not os.environ.get(k)]
        if missing:
            raise SystemExit(f"Set {', '.join(missing)} first (the hosted recipe needs it).")
        folders = write_jobs(cands, run_dir, cands[0]["params"]["data"])
        common.log(f"Running {len(folders)} candidate(s) in {run_dir}")
        results = common.run_jobs(folders, args.parallel)
        leaderboard(results, run_dir)
        write_report(run_dir)
        return results
    if target in ("notebook", "kaggle"):
        lines = export_notebook(cands, run_dir, source, args.kaggle_user, kaggle=target == "kaggle")
        launch = ["kaggle", "kernels", "push", "-p", run_dir] if target == "kaggle" else None
    else:
        folders = write_jobs(cands, run_dir, cands[0]["params"]["data"])
        if target == "script":
            lines = [f"Jobs: {run_dir}/<candidate>/job.py. Run one with `uv run job.py` in its folder, or "
                     "`pip install <its dependencies>` and `python job.py` (dependencies are listed at the top)."]
            launch = None
        else:
            exporter = {"skypilot": export_skypilot, "modal": export_modal, "hf-jobs": export_hf_jobs}[target]
            lines = exporter(cands, run_dir, folders, local)
            launch = ["bash", os.path.join(run_dir, "launch.sh")]
    print("\n".join(lines))
    write_report(run_dir)
    if args.launch and launch:
        common.run(launch)
        journal(run_dir, "launch", target=target, command=shlex.join(launch))
    return []


def leaderboard(results, run_dir):
    """Print the leaderboard and the winner; write summary.json."""
    winner = common.pick_winner(results)
    print("\nLeaderboard")
    order = sorted(results, key=lambda r: (not r.get("ok"), r.get("score") is None,
                                           -(r.get("score") or 0) if r.get("higher_is_better", True) else (r.get("score") or 0)))
    for r in order:
        status = (f"{r.get('metric')} = {r['score']:.4f}" if r.get("score") is not None else "no test score") if r.get("ok") else "FAILED"
        print(f"  {'*' if r is winner else ' '} {r.get('name') or os.path.basename(r['folder'])}: {status}")
    if winner:
        print(f"\nWinner: {winner['name']} ({winner['metric']} {winner['score']:.4f}). Model: {os.path.join(winner['folder'], 'outputs')}")
    elif any(r.get("ok") for r in results):
        print("\nNo winner picked: the results have no comparable test score. Compare their outputs by eye.")
    failed = [r for r in results if not r.get("ok")]
    for r in failed:
        print(f"\n{os.path.basename(r['folder'])} failed; end of job.log:\n{r['error'][-800:]}")
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({"results": results, "winner": winner}, f, indent=2, default=str)
    return winner


def compare(run_dir):
    """Leaderboard of a run whose candidates ran elsewhere, once their outputs are copied back."""
    results = []
    for folder in sorted(glob.glob(os.path.join(run_dir, "*", ""))):
        path = os.path.join(folder, "outputs", "result.json")
        if os.path.exists(path):
            with open(path) as f:
                results.append({**json.load(f), "ok": True, "folder": folder.rstrip("/")})
        elif os.path.exists(os.path.join(folder, "job.py")):
            results.append({"ok": False, "folder": folder.rstrip("/"), "name": os.path.basename(folder.rstrip("/")),
                            "error": "no outputs/result.json yet (copy the outputs back first)"})
    if not results:
        raise SystemExit(f"No candidates found in {run_dir}")
    winner = leaderboard(results, run_dir)
    journal(run_dir, "compare", winner=winner and winner.get("name"))
    write_report(run_dir)
    return winner


# ------------------------------------------------------------------ journal, report, shipping, benchmarking later

def journal(run_dir, step, **info):
    """Append one step (train, launch, compare, bench, ship) to the run's journal.jsonl; the report
    is written from it."""
    os.makedirs(run_dir, exist_ok=True)
    entry = {"time": time.strftime("%Y-%m-%d %H:%M"), "step": step,
             "command": shlex.join(["uv", "run", "factory.py", *sys.argv[1:]]), **info}
    with open(os.path.join(run_dir, "journal.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def _changed(recipe, params):
    """The settings that differ from the recipe's defaults."""
    return {k: v for k, v in params.items() if k in recipe["params"] and v != recipe["params"][k]}


def job_params(folder):
    """PARAMS of a written job.py."""
    with open(os.path.join(folder, "job.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "PARAMS")


def run_results(run_dir):
    """(results, winner) of a run: every candidate folder's outputs/result.json (or why it has none),
    and the winner named in summary.json, else the best comparable score."""
    results = []
    for folder in sorted(glob.glob(os.path.join(run_dir, "*", "job.py"))):
        folder = os.path.dirname(folder)
        path, log_path = os.path.join(folder, "outputs", "result.json"), os.path.join(folder, "job.log")
        if os.path.exists(path):
            with open(path) as f:
                results.append({**json.load(f), "ok": True, "folder": folder})
        else:
            error = open(log_path, errors="replace").read()[-1500:] if os.path.exists(log_path) else "not run here"
            results.append({"ok": False, "folder": folder, "name": os.path.basename(folder), "error": error})
    winner = None
    if os.path.exists(os.path.join(run_dir, "summary.json")):
        with open(os.path.join(run_dir, "summary.json")) as f:
            named = (json.load(f).get("winner") or {}).get("name")
        winner = next((r for r in results if r.get("ok") and r.get("name") == named), None)
    return results, winner or common.pick_winner(results)


def _cell(value):
    text = json.dumps(value, default=str) if isinstance(value, (dict, list)) else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _num(value):
    return "–" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))


EXTRA_METRICS = ("f1_macro", "rmse", "davies_bouldin", "calinski_harabasz")  # shown next to the main score
STEPS = {
    "train": lambda s: (f"Wrote {len(s['candidates'])} candidate job(s) "
                        f"({', '.join(sorted({c['recipe'] for c in s['candidates']}))}) for {s['target']}"
                        + (f", with the {s['bench']} benchmark" if s.get("bench") else "")
                        + (" and ran them here" if s["target"] == "local" else "")),
    "launch": lambda s: f"Started the jobs on {s['target']}",
    "compare": lambda s: f"Collected the results; winner: {s.get('winner') or 'none'}",
    "bench": lambda s: f"Benchmarked {s.get('candidate')} ({s.get('suite')}); results in {s.get('bench_run')}",
    "ship": lambda s: f"Shipped {s.get('candidate')} to {s['to']}" + (" (dry run)" if s.get("dry_run") else f": {s.get('url')}"),
}


def build_report(run_dir):
    """The Markdown report of everything done in a run: steps and commands, data, candidates and
    their scores, the winner, baselines, benchmarks, where it was shipped, how to use and
    reproduce it, and licences."""
    registry = recipes()
    steps = []
    if os.path.exists(os.path.join(run_dir, "journal.jsonl")):
        with open(os.path.join(run_dir, "journal.jsonl"), encoding="utf-8") as f:
            steps = [json.loads(line) for line in f if line.strip()]
    results, winner = run_results(run_dir)
    train = next((s for s in steps if s["step"] == "train"), {})
    lines = [f"# AI Factory report: {os.path.basename(os.path.abspath(run_dir))}", "",
             f"Data: `{train.get('data') or '–'}` · task: {train.get('task') or '–'} · where it ran: {train.get('target') or '–'}"]
    if steps:
        lines += ["", "## What was done", ""]
        lines += [f"{i}. {s['time']}: {STEPS.get(s['step'], lambda s: s['step'])(s)}.  \n   `{s['command']}`"
                  for i, s in enumerate(steps, 1)]
    if results:
        lines += ["", "## Candidates", "", "| Candidate | Recipe | Wraps | Settings changed | Score | Status |",
                  "|---|---|---|---|---|---|"]
        changed = {c["name"]: c["changed"] for s in steps if s["step"] == "train" for c in s["candidates"]}
        for r in results:
            name = r.get("name") or os.path.basename(r["folder"])
            recipe = registry.get(r.get("recipe") or job_params(r["folder"]).get("recipe"), {})
            score = f"{r.get('metric')} = {_num(r.get('score'))}" if r.get("score") is not None else "no test score"
            score += "".join(f"; {k} = {_num(r[k])}" for k in EXTRA_METRICS if r.get(k) is not None)
            status = ("winner" if r is winner else "done") if r.get("ok") else "failed or not run"
            lines.append(f"| {name} | `{recipe.get('name', '?')}` | {recipe.get('repo', '')} | {_cell(changed[name]) if changed.get(name) else '–'} "
                         f"| {score if r.get('ok') else '–'} | {status} |")
        if winner:
            better = "higher" if winner.get("higher_is_better", True) else "lower"
            lines += ["", f"**Winner: {winner['name']}**, {winner['metric']} {_num(winner['score'])} "
                          f"({better} is better). Its files: `{os.path.join(winner['folder'], 'outputs')}`."]
        for r in results:
            if not r.get("ok") and r.get("error") != "not run here":
                lines += ["", f"{r['name']} failed. End of its log:", "", "```", r["error"][-600:].strip(), "```"]
    for r in results:
        if r.get("baselines"):
            lines += ["", f"### Baselines for {r['name']}", "", f"| Model | {r['metric']} |", "|---|---|",
                      f"| {r['name']} | {_num(r['score'])} |"] + [f"| {k} | {_num(v)} |" for k, v in r["baselines"].items()]
    benched = [r for r in results if r.get("bench")]
    if benched:
        lines += ["", "## Benchmarks"]
        for r in benched:
            b = r["bench"]
            lines += ["", f"### {r['name']}: {b.get('suite')}", ""]
            if b.get("error"):
                lines.append(f"The benchmark failed: `{b['error']}`")
                continue
            lines += [b.get("note") or "", ""] if b.get("note") else []
            if b.get("rows"):
                lines += ["| Benchmark | Metric | This model | Compared with | Their value | Change |", "|---|---|---|---|---|---|"]
                for x in b["rows"]:
                    change = ""
                    if x.get("other") is not None and x.get("value") is not None:
                        delta = x["value"] - x["other"]
                        good = delta >= 0 if x.get("higher_is_better", True) else delta <= 0
                        change = f"{delta:+.4f} ({'better' if good else 'worse'})" if delta else "same"
                    lines.append(f"| {_cell(x['benchmark'])} | {x['metric']} | {_num(x.get('value'))} | "
                                 f"{x.get('other_label') or '–'} | {_num(x.get('other'))} | {change or '–'} |")
    shipped = [s for s in steps if s["step"] == "ship"]
    in_job = [(r["name"], s) for r in results for s in r.get("shipped") or [] if s.get("to") == "hf"]
    if shipped or in_job:
        lines += ["", "## Shipped", ""]
        lines += [f"- {s['candidate']} → {s['to']}: " + ("dry run, nothing sent" if s.get("dry_run") else str(s.get("url")))
                  for s in shipped]
        lines += [f"- {name} → Hugging Face (pushed by the job): {s['url']}" for name, s in in_job]
    if winner:
        recipe = registry.get(winner.get("recipe"), {})
        doc = recipe.get("doc") or ""
        output = re.search(r"Output:(.*?)(?:\n[A-Z][\w ()]+:|\Z)", doc, re.S)
        lines += ["", "## Use the model", "", f"Model: `{winner.get('model') or os.path.join(winner['folder'], 'outputs')}`"]
        if output:
            lines += ["", " ".join(output.group(1).split())]
    if results:
        lines += ["", "## Reproduce", "", "Every candidate is one self-contained script; its dependencies are listed at its top.", ""]
        lines += [f"- `cd {r['folder']} && uv run job.py`" for r in results]
        used = sorted({r.get("recipe") or job_params(r["folder"]).get("recipe") for r in results})
        lines += ["", "## Licences", ""]
        lines += [f"- `{n}`: {registry.get(n, {}).get('license', '?')}. {registry.get(n, {}).get('repo', '')}" for n in used]
        lines += ["- A fine-tuned model also keeps the licence of the model it started from."]
    lines += ["", "Scores are comparable only within one metric and one held-out split; benchmark rows marked with a "
                  "limit used that many examples per task."]
    return "\n".join(lines) + "\n"


REPORT_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Factory report</title>
<style>
:root{--bg:#fbfbf8;--fg:#1d1f1c;--muted:#5d625a;--line:#d9dcd3;--accent:#2f6f4e;--code:#eef0ea}
@media (prefers-color-scheme:dark){:root{--bg:#161815;--fg:#e8eae4;--muted:#a4aa9e;--line:#343832;--accent:#8fd1a8;--code:#22251f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
header{position:sticky;top:0;display:flex;gap:10px;align-items:center;padding:12px 20px;background:var(--bg);border-bottom:1px solid var(--line)}
header strong{flex:1}button{font:inherit;font-weight:600;padding:7px 14px;border-radius:6px;border:1px solid var(--accent);background:var(--accent);color:var(--bg);cursor:pointer}
button.alt{background:transparent;color:var(--fg);border-color:var(--line)}main{max-width:980px;margin:0 auto;padding:8px 20px 60px}
h1{font-size:1.6rem}h2{margin-top:2rem;border-bottom:1px solid var(--line);padding-bottom:4px}table{border-collapse:collapse;width:100%;margin:10px 0;display:block;overflow-x:auto}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:600}
code,pre{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.9em;background:var(--code);border-radius:4px}code{padding:1px 4px}pre{padding:10px;overflow-x:auto}
a{color:var(--accent)}#status{color:var(--muted);font-size:.9em}:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
</style></head><body>
<header><strong>AI Factory report</strong><span id="status" role="status" aria-live="polite"></span>
<button id="copy" type="button">Copy Markdown</button><button id="save" class="alt" type="button">Download .md</button></header>
<main id="doc"></main>
<script>
const MD = __MARKDOWN__;
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const inline = s => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
  .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2">$1</a>').replace(/(^|[\s(])(https?:\/\/[^\s<)|]+)/g, '$1<a href="$2">$2</a>');
function render(md) {
  const out = [], lines = md.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (l.startsWith("```")) { const code = []; while (++i < lines.length && !lines[i].startsWith("```")) code.push(esc(lines[i])); out.push("<pre><code>" + code.join("\n") + "</code></pre>"); }
    else if (/^#{1,3} /.test(l)) { const n = l.match(/^#+/)[0].length; out.push(`<h${n}>${inline(l.slice(n + 1))}</h${n}>`); }
    else if (l.startsWith("|")) { const rows = []; for (; i < lines.length && lines[i].startsWith("|"); i++) rows.push(lines[i]); i--;
      const cells = r => r.slice(1, -1).split(/(?<!\\)\|/).map(c => inline(c.trim().replace(/\\\|/g, "|")));
      out.push("<table><thead><tr>" + cells(rows[0]).map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>" +
        rows.slice(2).map(r => "<tr>" + cells(r).map(c => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody></table>"); }
    else if (/^(\d+\.|-) /.test(l)) { const ordered = /^\d/.test(l), items = [];
      for (; i < lines.length && (/^(\d+\.|-) /.test(lines[i]) || /^   \S/.test(lines[i])); i++)
        /^   \S/.test(lines[i]) ? items[items.length - 1] += "<br>" + inline(lines[i].trim()) : items.push(inline(lines[i].replace(/^(\d+\.|-) /, "").replace(/ {2}$/, "")));
      i--; out.push(`<${ordered ? "ol" : "ul"}>` + items.map(x => `<li>${x}</li>`).join("") + `</${ordered ? "ol" : "ul"}>`); }
    else if (l.trim()) out.push(`<p>${inline(l)}</p>`);
  }
  return out.join("\n");
}
document.getElementById("doc").innerHTML = render(MD);
const status = t => { document.getElementById("status").textContent = t; setTimeout(() => document.getElementById("status").textContent = "", 2500); };
document.getElementById("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(MD); status("Copied"); }
  catch { const t = document.createElement("textarea"); t.value = MD; document.body.append(t); t.select();
          status(document.execCommand("copy") ? "Copied" : "Copy failed: select the text and copy it"); t.remove(); }
};
document.getElementById("save").onclick = () => {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([MD], {type: "text/markdown"}));
  a.download = "REPORT.md"; a.click(); URL.revokeObjectURL(a.href);
};
</script></body></html>
"""


def copy_to_clipboard(text):
    """Copy text with the first clipboard tool found; returns the tool's name, or None."""
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"], ["pbcopy"],
                ["clip.exe"], ["clip"]):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode(), check=True, timeout=10)
                return cmd[0]
            except (OSError, subprocess.SubprocessError):
                continue
    return None


def write_report(run_dir, out=None, copy=False):
    """Write REPORT.md and report.html (a page with Copy and Download buttons) into the run folder;
    optionally also to `out` and to the clipboard. Returns the Markdown."""
    md = build_report(run_dir)
    with open(os.path.join(run_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(run_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write(REPORT_PAGE.replace("__MARKDOWN__", json.dumps(md).replace("</", "<\\/")))
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(md)
    if copy:
        used = copy_to_clipboard(md)
        print(f"Report copied to the clipboard with {used}." if used else
              "No clipboard tool found (wl-copy, xclip, xsel, pbcopy or clip); open report.html and use its Copy button.")
    return md


def ship(run_dir, dests, candidate=None, public=False, dry_run=False):
    """Ship a run's winner (or the named candidate) to each destination:
    hf:<user>/<repo>      a Hugging Face model repo with a model card (benchmarks in its model-index);
    github:<owner>/<repo> a GitHub release: the model zipped, result.json, and the report as release notes;
    ollama:<name>         `ollama create` from the GGUF export, and `ollama push` when the name has a namespace.
    Private by default. With dry_run nothing is sent; the commands are returned and recorded."""
    results, winner = run_results(run_dir)
    pick = next((r for r in results if r.get("name") == candidate), None) if candidate else winner
    if not pick or not pick.get("ok"):
        raise SystemExit(f"Nothing to ship in {run_dir}: " + (f"no finished candidate {candidate!r}." if candidate else
                         "no winner (run it here first, or copy the outputs back and run compare)."))
    out = os.path.join(pick["folder"], "outputs")
    p = {**job_params(pick["folder"]), "out": out}
    recipe = recipes().get(p["recipe"], {})
    report_md = os.path.join(run_dir, "REPORT.md")
    write_report(run_dir)
    shutil.copy(report_md, os.path.join(out, "REPORT.md"))
    model, done = pick.get("model"), []
    for dest in dests:
        kind, _, where = dest.partition(":")
        url, cmds = None, []
        if kind == "hf" and "/" in where:
            cmds = [["upload", out, f"huggingface.co/{where}", "private" if not public else "public"]]
            url = f"https://huggingface.co/{where}" if dry_run else bench_lib.ship_hub(
                p, pick, where, private=not public, recipe=recipe, usage=recipe.get("doc", ""))
        elif kind == "github" and "/" in where:
            if not dry_run and not shutil.which("gh"):
                raise SystemExit("Install the GitHub CLI (gh) and run `gh auth login` first.")
            tag = _slug(f"{pick['name']}-{os.path.basename(os.path.abspath(run_dir))}")
            assets = [os.path.join(out, "result.json"), report_md]
            if model and os.path.exists(model):
                zipped = os.path.join(run_dir, "ship", f"{tag}-model.zip")
                if os.path.isdir(model) and not dry_run:
                    os.makedirs(os.path.dirname(zipped), exist_ok=True)
                    shutil.make_archive(zipped[:-4], "zip", model)
                assets.insert(0, zipped if os.path.isdir(model) else model)
            big = [a for a in assets if os.path.exists(a) and os.path.getsize(a) >= 2 * 1024 ** 3]
            if big:
                common.log(f"Left out of the release (GitHub's limit is 2 GiB a file): {big}; ship those to hf: instead.")
            exists = dry_run or subprocess.run(["gh", "repo", "view", where], capture_output=True).returncode == 0
            cmds = ([] if exists else [["gh", "repo", "create", where, "--public" if public else "--private"]]) + [
                ["gh", "release", "create", tag, *[a for a in assets if a not in big], "--repo", where,
                 "--title", f"{pick['name']} ({p['recipe']})", "--notes-file", report_md]]
            url = f"https://github.com/{where}/releases/tag/{tag}"
        elif kind == "ollama" and where:
            files = glob.glob(os.path.join(out, "**", "Modelfile"), recursive=True)
            if not files:
                raise SystemExit("No Modelfile in the outputs: only LLM recipes with a GGUF export ship to Ollama.")
            cmds = [["ollama", "create", where, "-f", files[0]]] + ([["ollama", "push", where]] if "/" in where else [])
            url = f"https://ollama.com/{where}" if "/" in where else f"ollama run {where}"
        else:
            raise SystemExit(f"Unknown destination {dest!r}: use hf:<user>/<repo>, github:<owner>/<repo> or ollama:<name>.")
        if not dry_run and kind != "hf":
            for cmd in cmds:
                common.run(cmd, cwd=os.path.dirname(files[0]) if kind == "ollama" else None)
        record = {"to": dest, "url": url, "dry_run": dry_run, "commands": [shlex.join(c) for c in cmds]}
        journal(run_dir, "ship", candidate=pick["name"], **record)
        done.append(record)
        print(("Would ship" if dry_run else "Shipped") + f" {pick['name']} to {dest}: {url}"
              + ("".join(f"\n  {shlex.join(c)}" for c in cmds) if dry_run else ""))
    if not dry_run:
        path = os.path.join(out, "result.json")
        with open(path) as f:
            r = json.load(f)
        r["shipped"] = (r.get("shipped") or []) + [{"to": d["to"].split(":")[0], "url": d["url"]} for d in done]
        with open(path, "w") as f:
            json.dump(r, f, indent=2, default=str)
    write_report(run_dir)
    return done


def finished(results, args, run_dir):
    """After run or auto: ship the winner of a local run when --ship asked, and point at the report."""
    if args.ship:
        if args.target != "local":
            print(f"--ship acts on local runs. When the outputs are back: uv run factory.py compare {run_dir}, then "
                  f"uv run factory.py ship {run_dir} " + " ".join(f"--to {d}" for d in args.ship))
        elif common.pick_winner(results) or any(r.get("ok") for r in results):
            ship(run_dir, args.ship, public=args.public)
    print(f"\nReport: {os.path.join(run_dir, 'REPORT.md')} (Copy and Download buttons: {os.path.join(run_dir, 'report.html')})")
    return results


def bench_command(args):
    """Benchmark a model: --model (a folder or Hugging Face id) for --task, or --run (the winner of a
    finished local run, whose result then carries the benchmark)."""
    registry = recipes()
    tasks = registry["bench_model"]["tasks"]
    winner = None
    if args.run:
        _, winner = run_results(args.run)
        if not winner or not winner.get("model"):
            raise SystemExit(f"No finished winner with a model in {args.run}.")
        if args.target != "local":
            raise SystemExit("--run benchmarks files on this machine: use --target local, or push the model to the Hub and use --model.")
        model, base, task = winner["model"], winner.get("base_model"), job_params(winner["folder"])["task"]
    else:
        model, base, task = args.model, args.base, args.task
    if not model or task not in tasks:
        raise SystemExit(f"Give --model and --task ({', '.join(tasks)}), or --run. Voices and image or video LoRAs are "
                         "benchmarked inside their training job: train them with --bench.")
    args.data, args.bench, args.allow_paid = "", args.suite, False
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    run_dir = os.path.join(ROOT, "runs", run_id)
    cands = plan(task, [("bench_model", {"model": model, "base_model": base, "bench_data": args.bench_data})], args, registry)
    results = execute(cands, args.target, args, run_dir)
    if winner and results and results[0].get("ok") and results[0].get("bench"):
        path = os.path.join(winner["folder"], "outputs", "result.json")
        with open(path) as f:
            r = json.load(f)
        r["bench"] = results[0]["bench"]
        with open(path, "w") as f:
            json.dump(r, f, indent=2, default=str)
        journal(args.run, "bench", candidate=winner["name"], suite=args.suite, bench_run=run_dir)
        write_report(args.run)
        print(f"Benchmark added to {winner['name']}; report: {os.path.join(args.run, 'REPORT.md')}")


# ------------------------------------------------------------------ the agent (auto)

MAX_ROUNDS, MAX_CANDIDATES = 2, 4


def agent_prompt():
    return f"""You are the crafter agent of AI Factory. You get a dataset, a goal and a list of recipes. Each recipe
wraps an open-source trainer or a hosted training API. You choose the task, the recipes and the candidates to
train; a harness runs them in parallel and scores each one on the same held-out data.

Workflow
1. get_data_profile, then list_recipes for the task that fits the goal and the data.
2. Optionally search_models for base models on Hugging Face (llm, vlm and stt recipes take a base_model).
3. run_candidates with 1-{MAX_CANDIDATES} candidates that differ in a way worth testing: two recipes for the same
   task, two base models, or two settings. Budget: {MAX_ROUNDS} rounds; a second round should refine the first.
4. write_report: what was trained and why, the winner and how to use it, caveats. Then stop.

Rules
- Use only recipe names and params that list_recipes shows. Hosted recipes cost money: use them only when the
  goal asks for that provider.
- Before every tool call, write 1-2 plain sentences explaining your reasoning; a non-expert reads them live.
- Never invent numbers; use only numbers returned by tools."""


def _tool(name, description, properties=None, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties or {}, "required": list(required)}}}


AGENT_TOOLS = [
    _tool("get_data_profile", "Columns or files of the data, a guessed task, the goal and the hardware."),
    _tool("list_recipes", "Recipes for a task with their params and defaults.",
          {"task": {"type": "string", "enum": sorted(AUTO)}}, ["task"]),
    _tool("search_models", "Open, most-downloaded base models on Hugging Face (llm, vlm, stt).",
          {"task": {"type": "string", "enum": ["llm", "vlm", "stt"]}, "query": {"type": "string"}}, ["task"]),
    _tool("run_candidates", "Train the candidates in parallel and score each on held-out data (or export them "
          "when the target is not local). Returns a leaderboard.", {
              "rationale": {"type": "string", "description": "Why these candidates. Shown to the user."},
              "task": {"type": "string", "enum": sorted(AUTO)},
              "candidates": {"type": "array", "minItems": 1, "maxItems": MAX_CANDIDATES, "items": {
                  "type": "object", "required": ["recipe"], "properties": {
                      "recipe": {"type": "string"}, "params": {"type": "object", "description": "Overrides of the recipe's params."}}}}},
          ["rationale", "task", "candidates"]),
    _tool("write_report", "Save the report (the harness appends the leaderboard). Call once, at the end.",
          {"markdown": {"type": "string"}}, ["markdown"]),
]


def plan(task, picks, args, registry):
    """Candidates [{name, recipe, params}] from [(recipe name, overrides)], checked."""
    cands = []
    for i, (name, overrides) in enumerate(picks):
        recipe = registry.get(name)
        if not recipe:
            raise ValueError(f"Unknown recipe {name!r}. Recipes for {task}: {[r for r in registry if task in registry[r]['tasks']]}")
        if task not in recipe["tasks"]:
            raise ValueError(f"{name} does not do {task}; it does {recipe['tasks']}.")
        if recipe["hosted"] and not args.allow_paid:
            raise ValueError(f"{name} is a paid hosted service; it needs --allow-paid.")
        cand = f"c{i + 1}-{name}"
        push = args.push_to_hub and (args.push_to_hub if len(picks) == 1 else f"{args.push_to_hub}-{cand}")
        cands.append({"name": cand, "recipe": recipe,
                      "params": make_params(recipe, cand, args.data, task, overrides or {}, push, args.max_rows,
                                            getattr(args, "bench", None))})
    return cands


def auto(args):
    """Pick a task, recipes and candidates for the data and goal (with the LLM agent unless --no-llm),
    then run or export them."""
    registry = recipes()
    prof = profile(args.data)
    task = choose_task(prof, args.goal, args.task)
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    run_dir = os.path.join(ROOT, "runs", run_id)
    if args.no_llm:
        if not task:
            raise SystemExit(f"Could not tell the task from the data{' and goal' if args.goal else ''}. "
                             f"Pass --task ({', '.join(sorted(AUTO))}). Profile: {json.dumps(prof, default=str)[:400]}")
        picks = [(name, c) for name in AUTO[task] for c in registry[name]["candidates"]]
        common.log(f"task {task}: {len(picks)} candidate(s) from {', '.join(AUTO[task])}")
        return finished(execute(plan(task, picks, args, registry), args.target, args, run_dir), args, run_dir)
    return FactoryAgent(args, registry, prof, task, run_dir).run()


class FactoryAgent(agent.FactoryRun):
    """The LLM picks the task, recipes and candidates through tools; the loop, the event stream
    and saving come from agent.FactoryRun."""

    system_prompt, tools = agent_prompt(), AGENT_TOOLS

    def __init__(self, args, registry, prof, task, run_dir):
        self.args, self.registry, self.task_guess, self.run_dir = args, registry, task, run_dir
        self.run_id = os.path.basename(run_dir)
        self.profile = {**prof, "goal": args.goal, "target": args.target,
                        "local_gpus": common.gpu_count(), "suggested_task": task}
        self.rounds, self.results, self.events = 0, [], []
        self.finalists, self.final, self.report = None, None, None
        self.tokens = {"prompt": 0, "completion": 0}
        self.client = agent._llm()

    def tool_get_data_profile(self, _):
        return self.profile

    def tool_list_recipes(self, inp):
        return {"recipes": [{"name": r["name"], "title": r["title"], "gpu": r["gpu"], "hosted": r["hosted"],
                             "keys": r["keys"], "params": r["params"], "default_candidates": r["candidates"],
                             "about": (r["doc"] or "").split("\n\n")[0]}
                            for r in self.registry.values() if inp["task"] in r["tasks"] and not r.get("bench_only")]}

    def tool_search_models(self, inp):
        return {"models": search_models(inp["task"], inp.get("query"))}

    def tool_run_candidates(self, inp):
        if self.rounds >= MAX_ROUNDS:
            return {"error": f"Budget exhausted ({MAX_ROUNDS} rounds). Call write_report."}
        try:
            cands = plan(inp["task"], [(c.get("recipe"), c.get("params")) for c in inp["candidates"][:MAX_CANDIDATES]],
                         self.args, self.registry)
        except (ValueError, SystemExit) as e:
            return {"error": str(e)}
        self.rounds += 1
        self.emit("round_start", {"round": self.rounds, "rationale": inp["rationale"],
                                  "candidates": [{"name": c["name"], "recipe": c["recipe"]["name"]} for c in cands]})
        try:
            results = execute(cands, self.args.target, self.args, os.path.join(self.run_dir, f"round{self.rounds}"))
        except SystemExit as e:
            return {"error": str(e)}
        self.results += results
        rows = [{k: r.get(k) for k in ("name", "recipe", "score", "metric", "higher_is_better", "ok")} |
                ({"error": r["error"][-500:]} if not r.get("ok") else {}) for r in results]
        self.emit("leaderboard", {"round": self.rounds, "rows": rows})
        if self.args.target != "local":
            return {"exported": True, "run_dir": self.run_dir, "note": "Jobs were exported, not run. Call write_report."}
        return {"round": self.rounds, "rounds_left": MAX_ROUNDS - self.rounds, "leaderboard": rows}

    def tool_write_report(self, inp):
        winner = common.pick_winner(self.results)
        self.final = winner and {**winner, "model_path": os.path.join(winner["folder"], "outputs")}
        table = [f"- {r.get('name')}: " + (f"{r.get('metric')} = {r.get('score')}" if r.get("ok") else "failed")
                 for r in self.results]
        self.report = {"recommended": winner and winner.get("name"), "spoken_summary": "",
                       "markdown": inp["markdown"].rstrip() + "\n\n## Candidates (scored by the harness)\n\n"
                                   + ("\n".join(table) or "Exported; not run here.") + "\n"}
        self.emit("report", self.report)
        return {"saved": True, "winner": winner and winner.get("name")}

    def _start(self):
        self.emit("run_start", {"dataset": self.args.data, "goal": self.args.goal, "target": self.args.target})
        hint = f" The data suggests the task {self.task_guess}." if self.task_guess else ""
        return f"Data: {self.args.data}. Goal: {self.args.goal or 'not given'}.{hint} Start with the data profile."


# ------------------------------------------------------------------ CLI

def main():
    ap = argparse.ArgumentParser(description="Train models with the best open-source tools and hosted APIs, from one place.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list recipes by task").add_argument("--task", choices=sorted(AUTO))
    sub.add_parser("show", help="a recipe's details and parameters").add_argument("recipe")
    sub.add_parser("compare", help="leaderboard of a run whose outputs were copied back").add_argument("run_dir")
    sp = sub.add_parser("ship", help="ship a run's winner to the Hugging Face Hub, a GitHub release or Ollama")
    sp.add_argument("run_dir")
    sp.add_argument("--to", action="append", required=True, metavar="DEST",
                    help="hf:<user>/<repo>, github:<owner>/<repo> or ollama:<name> (repeatable)")
    sp.add_argument("--candidate", help="ship this candidate instead of the winner")
    sp.add_argument("--public", action="store_true", help="make new repos public (default: private)")
    sp.add_argument("--dry-run", action="store_true", help="show what would be sent, send nothing")
    sp = sub.add_parser("report", help="write the run's Markdown report (REPORT.md, report.html)")
    sp.add_argument("run_dir")
    sp.add_argument("--copy", action="store_true", help="also copy it to the clipboard")
    sp.add_argument("--out", help="also save it to this file")
    for name in ("run", "auto", "bench"):
        help_text = {"run": "run one recipe", "auto": "let the agent pick recipes and candidates",
                     "bench": "benchmark a model (a folder or Hugging Face id) or a run's winner"}[name]
        sp = sub.add_parser(name, help=help_text)
        if name == "bench":
            sp.add_argument("--model", help="a local model folder or a Hugging Face model id")
            sp.add_argument("--run", help="benchmark the winner of this finished local run instead")
            sp.add_argument("--base", help="a model to compare with (folder or Hugging Face id)")
            sp.add_argument("--suite", default="quick", help="quick, knowledge, math, instruct, leaderboard, or the "
                            "benchmark's own task names (LLMs: lm-evaluation-harness tasks; speech: test-set names)")
            sp.add_argument("--bench-data", help="vision only: the dataset yaml or folder to measure on")
            sp.add_argument("--task", choices=["llm", "vlm", "stt", "pretrain", "vision", "decision"])
        elif name == "run":
            sp.add_argument("recipe")
            sp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a parameter")
            sp.add_argument("--sweep", action="append", default=[], metavar="KEY=V1,V2", help="one candidate per value")
        else:
            sp.add_argument("--goal", help="what the model is for")
            sp.add_argument("--no-llm", action="store_true", help="no agent: the default candidates for the task")
            sp.add_argument("--allow-paid", action="store_true", help="let auto use paid hosted recipes")
        if name != "bench":
            sp.add_argument("--data", required=True, help="file, folder, archive, hf:org/name[:config[:split]], kaggle:owner/name, openml:<id> or URL")
            sp.add_argument("--task", choices=sorted(AUTO), help="the task, when the data and goal do not settle it")
            sp.add_argument("--bench", nargs="?", const="quick", metavar="SUITE",
                            help="benchmark each trained model on its task's public benchmark (SUITE: quick by default)")
            sp.add_argument("--ship", action="append", default=[], metavar="DEST",
                            help="after a local run, ship the winner: hf:<user>/<repo>, github:<owner>/<repo>, ollama:<name>")
            sp.add_argument("--public", action="store_true", help="make repos created by --ship public (default: private)")
        sp.add_argument("--target", choices=TARGETS, default="local")
        sp.add_argument("--parallel", type=int, help="candidates at once (default: one per GPU, else 2)")
        sp.add_argument("--max-rows", type=int, help="use at most this many rows")
        sp.add_argument("--push-to-hub", metavar="USER/REPO", help="also upload each candidate's outputs to this Hub repo")
        sp.add_argument("--kaggle-user", help="your Kaggle username, for the kaggle target")
        sp.add_argument("--launch", action="store_true", help="after exporting, start the jobs on the target (costs may apply)")
        sp.add_argument("--force", action="store_true", help="run GPU recipes locally even without a GPU")
    args = ap.parse_args()
    registry = recipes()

    if args.cmd == "list":
        for task in sorted(AUTO):
            if args.task and task != args.task:
                continue
            print(f"\n{task}")
            for r in registry.values():
                if task in r["tasks"] and not r.get("bench_only"):
                    where = "hosted API, " + ", ".join(r["keys"]) if r["hosted"] else (f"GPU {r['gpu']}" if r["gpu"] else "CPU")
                    print(f"  {r['name']:<22} {r['title']}  [{where}; {r['license']}]")
    elif args.cmd == "show":
        r = registry.get(args.recipe) or sys.exit("Unknown recipe. Run: uv run factory.py list")
        print(f"{r['name']}: {r['title']}\n\n{r['doc']}\n\nTasks: {', '.join(r['tasks'])}\nGPU: {r['gpu'] or 'none'}"
              f"\nKeys: {', '.join(r['keys']) or 'none'}\nDependencies: {', '.join(r['deps']) or 'none'}\n\nParameters (--set KEY=VALUE):")
        for k, v in r["params"].items():
            print(f"  {k} = {json.dumps(v)}")
        print(f"\nDefault candidates for auto: {json.dumps(r['candidates'])}")
        print("\nBenchmark any model: factory.py bench --model <folder or Hugging Face id> --task <task>")
    elif args.cmd == "compare":
        compare(args.run_dir)
    elif args.cmd == "ship":
        ship(args.run_dir, args.to, args.candidate, args.public, args.dry_run)
    elif args.cmd == "report":
        write_report(args.run_dir, args.out, args.copy)
        print(f"Report: {os.path.join(args.run_dir, 'REPORT.md')} (page with Copy and Download: {os.path.join(args.run_dir, 'report.html')})")
    elif args.cmd == "bench":
        bench_command(args)
    elif args.cmd == "run":
        recipe = registry.get(args.recipe) or sys.exit(f"Unknown recipe {args.recipe!r}. Run: uv run factory.py list")
        if recipe["hosted"]:
            common.log(f"{recipe['title']} is a paid service; the job bills your {', '.join(recipe['keys'])} account.")
        bad = [kv for kv in args.set + args.sweep if "=" not in kv]
        if bad:
            sys.exit(f"Use KEY=VALUE: {bad}")
        overrides = {k: parse_value(v) for k, v in (kv.split("=", 1) for kv in args.set)}
        combos = [{}]
        for kv in args.sweep:
            key, values = kv.split("=", 1)
            combos = [{**c, key: parse_value(v)} for c in combos for v in values.split(",")]
        task = args.task or recipe["tasks"][0]
        args.allow_paid = True  # naming a hosted recipe is the consent
        cands = plan(task, [(recipe["name"], {**overrides, **c}) for c in combos], args, registry)
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        run_dir = os.path.join(ROOT, "runs", run_id)
        finished(execute(cands, args.target, args, run_dir), args, run_dir)
    else:
        auto(args)


if __name__ == "__main__":
    main()
