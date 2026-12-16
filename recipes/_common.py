"""Shared helpers for AI Factory jobs.

factory.py pastes this file into every job it writes, so each job is one self-contained script
that runs wherever Python runs. Only the standard library is imported at the top; any other
package is installed the first time it is needed (need()).
"""
import glob
import importlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time  # noqa: F401  (recipes that poll hosted APIs use it)
import urllib.request
import zipfile

SEED = 42
CACHE = os.path.expanduser(os.environ.get("AI_FACTORY_CACHE", "~/.cache/ai-factory"))
TABLES = (".csv", ".tsv", ".parquet", ".jsonl", ".json", ".xlsx")
IMAGES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
AUDIO = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz")
ALIASES = {  # common column names, tried in order when p["columns"] does not map a field
    "prompt": ("prompt", "instruction", "question", "input", "query"),
    "response": ("response", "output", "answer", "completion"),
    "text": ("text", "sentence", "transcript", "transcription", "normalized_text", "caption"),
    "audio": ("audio", "audio_path", "audio_file", "file", "path", "wav"),
    "image": ("image", "image_path", "img", "file_name", "path"),
}
ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "model": "assistant",
         "system": "system"}


def log(*parts):
    print("[factory]", *parts, flush=True)


# ------------------------------------------------------------------ installing and running tools

def run(cmd, cwd=None, env=None):
    """Run a command, streaming its output; raise if it fails. This interpreter's folder goes first
    on the PATH, so tools that call `python` or a console script get this job's environment."""
    cmd = [str(c) for c in cmd]
    log("$", " ".join(cmd))
    path = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    subprocess.run(cmd, cwd=cwd, env={**os.environ, "PATH": path, **(env or {})}, check=True)


def pip(*args):
    """Install packages into this interpreter. Environments made by `uv run` have no pip, so use
    uv when it is on the PATH."""
    if shutil.which("uv"):
        run(["uv", "pip", "install", "--python", sys.executable, *args])
    else:
        run([sys.executable, "-m", "pip", "install", "-q", *args])


def need(module, package=None):
    """Import a module, installing its package first when it is missing."""
    try:
        return importlib.import_module(module)
    except ImportError:
        pip(package or module.split(".")[0])
        importlib.invalidate_caches()
        return importlib.import_module(module)


def tool(name):
    """Path of a console script installed into this interpreter's environment."""
    path = os.path.join(os.path.dirname(sys.executable), name)
    return path if os.path.exists(path) else (shutil.which(name) or name)


def clone(url):
    """Shallow-clone a repository into the cache once and return its folder."""
    path = os.path.join(CACHE, "repos", url.rstrip("/").split("/")[-1])
    if not os.path.isdir(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.part{os.getpid()}"
        run(["git", "clone", "--depth", "1", url, tmp])
        try:
            os.rename(tmp, path)  # atomic, so a parallel job never sees half a clone
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)  # another job cloned it first
    return path


def gpu_count():
    """Number of NVIDIA GPUs, without importing torch."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
        return len(out.stdout.strip().splitlines()) if out.returncode == 0 else 0
    except (OSError, subprocess.TimeoutExpired):
        return 0


def bf16_ok():
    """True on Ampere or newer GPUs. T4, V100 and P100 have no bf16, so use fp16 or fp32 there."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(out.strip()) and not any(old in out for old in ("T4", "V100", "P100", "P40", "K80"))


def secret(name, required=True):
    """An API key: the environment variable, else a Kaggle or Colab notebook secret of that name."""
    value = os.environ.get(name)
    if not value:
        try:
            from kaggle_secrets import UserSecretsClient
            value = UserSecretsClient().get_secret(name)
        except Exception:
            pass
    if not value:
        try:
            from google.colab import userdata
            value = userdata.get(name)
        except Exception:
            pass
    if value:
        os.environ[name] = value
    elif required:
        raise SystemExit(f"{name} is not set. Export it, or add a notebook secret named {name}.")
    return value


# ------------------------------------------------------------------ data sources

def download(url, path):
    """Download a URL to a file (written under a temporary name first)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)
    return path


def fetch(src):
    """Local path for a data source: a file or folder, hf:org/name (the dataset repo's files),
    kaggle:owner/dataset, or an http(s) URL. Archives (.zip, .tar, .tar.gz, .tgz) are extracted."""
    if src.startswith("hf:"):
        hub = need("huggingface_hub")
        return hub.snapshot_download(repo_id=src[3:].split(":")[0], repo_type="dataset",
                                     token=secret("HF_TOKEN", required=False))
    if src.startswith("kaggle:"):
        return extract(need("kagglehub").dataset_download(src[7:]))
    if src.startswith(("http://", "https://")):
        name = re.sub(r"[^\w.-]", "_", src.split("?")[0].rstrip("/").split("/")[-1]) or "download"
        path = os.path.join(CACHE, "downloads", name)
        return extract(path if os.path.exists(path) else download(src, path))
    if not os.path.exists(src):
        raise SystemExit(f"Data not found: {src}")
    return extract(os.path.abspath(src))


def extract(path):
    """Unpack an archive next to itself once and return the folder (or its single top-level
    folder). Members cannot be written outside that folder. Other paths come back unchanged."""
    if not path.lower().endswith(ARCHIVES):
        return path
    dest = re.sub(r"(\.tar\.gz|\.tgz|\.tar|\.zip)$", "", path, flags=re.I) + "_files"
    if not os.path.isdir(dest):
        tmp = f"{dest}.part{os.getpid()}"
        if path.lower().endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                z.extractall(tmp)  # zipfile drops absolute paths and ".." parts
        else:
            with tarfile.open(path) as t:
                t.extractall(tmp, filter="data")  # refuses links and paths outside tmp
        try:
            os.rename(tmp, dest)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
    entries = os.listdir(dest)
    one = os.path.join(dest, entries[0]) if len(entries) == 1 else None
    return one if one and os.path.isdir(one) else dest


def load_table(src, max_rows=None):
    """A pandas DataFrame from a table file (csv, tsv, parquet, json, jsonl, xlsx), a folder or
    archive holding one, hf:org/name[:config[:split]], openml:<id or name>, kaggle:owner/dataset
    or an http(s) URL."""
    pd = need("pandas")
    if src.startswith("hf:"):
        name, config, split = (src[3:].split(":") + [None, None])[:3]
        df = need("datasets").load_dataset(name, config or None, split=split or "train").to_pandas()
    elif src.startswith("openml:"):
        ref = src[7:]
        df = need("openml").datasets.get_dataset(int(ref) if ref.isdigit() else ref).get_data()[0]
    else:
        path = fetch(src)
        if os.path.isdir(path):
            found = sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                           if f.lower().endswith(TABLES))
            if not found:
                raise SystemExit(f"No table file (csv, tsv, parquet, json, jsonl, xlsx) in {path}")
            log(f"Using {found[0]}; point the data at a file to pick another.")
            path = found[0]
        ext = path.lower().rsplit(".", 1)[-1]
        if ext in ("csv", "tsv"):
            df = pd.read_csv(path, sep="\t" if ext == "tsv" else ",")
        elif ext == "parquet":
            need("pyarrow")
            df = pd.read_parquet(path)
        elif ext in ("json", "jsonl"):
            df = pd.read_json(path, lines=ext == "jsonl")
        elif ext == "xlsx":
            need("openpyxl")
            df = pd.read_excel(path)
        else:
            raise SystemExit(f"Not a table file: {path}")
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=SEED).reset_index(drop=True)
    return df


def data_dir(p):
    """Folder that relative file paths inside the data (images, audio) are resolved against."""
    src = p["data"]
    if src.startswith(("hf:", "openml:")):
        return os.getcwd()
    path = fetch(src)
    return path if os.path.isdir(path) else os.path.dirname(path)


def records(p):
    """The rows of p["data"] as a list of dicts. Audio and image columns of Hugging Face datasets
    come as {"bytes", "path"} dicts, so nothing needs a decoding library."""
    src = p["data"]
    if not src.startswith("hf:"):
        return load_table(src, p.get("max_rows")).to_dict("records")
    dsl = need("datasets")
    name, config, split = (src[3:].split(":") + [None, None])[:3]
    ds = dsl.load_dataset(name, config or None, split=split or "train")
    for col, feature in ds.features.items():
        if isinstance(feature, (dsl.Audio, dsl.Image)):
            ds = ds.cast_column(col, type(feature)(decode=False))
    ds = ds.shuffle(seed=SEED)
    if p.get("max_rows"):
        ds = ds.select(range(min(len(ds), p["max_rows"])))
    return list(ds)


def pick(row, field, cols=None):
    """A field's value in a row: the column mapped in cols, else the first common alias present."""
    if cols and field in cols:
        return row.get(cols[field])
    lower = {str(k).lower(): k for k in row}
    for alias in ALIASES.get(field, (field,)):
        value = row.get(lower[alias]) if alias in lower else None
        if value is not None and not (isinstance(value, float) and value != value):  # skip NaN
            return value
    return None


def chat_rows(p):
    """Rows as {"messages": [...]}: from a messages column (OpenAI format), a conversations column
    (ShareGPT from/value), or prompt and response columns (common names are recognised; map
    others with columns={"prompt": "q", "response": "a"})."""
    cols = p.get("columns") or {}
    out = []
    for row in records(p):
        msgs = pick(row, "messages", cols)
        msgs = pick(row, "conversations", cols) if msgs is None else msgs
        if msgs is not None:
            msgs = [{"role": ROLES.get(str(m.get("role", m.get("from"))).lower(), "user"),
                     "content": m.get("content", m.get("value"))} for m in list(msgs)]
        else:
            prompt, response = pick(row, "prompt", cols), pick(row, "response", cols)
            if prompt is None or response is None:
                continue
            msgs = [{"role": "user", "content": str(prompt)}, {"role": "assistant", "content": str(response)}]
        if p.get("system") and msgs and msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": p["system"]})
        if msgs and msgs[-1]["role"] == "assistant":
            out.append({"messages": msgs})
    if not out:
        raise SystemExit("No usable rows: give a messages column, or prompt and response columns.")
    return out


def split_rows(rows, test_frac=0.1, max_test=200):
    """Seeded shuffle and split into (train, test). Every job splits the same way, so candidates
    trained on the same data are scored on the same rows."""
    rows = list(rows)
    if len(rows) < 2:
        raise SystemExit("Need at least 2 rows.")
    random.Random(SEED).shuffle(rows)
    n = max(1, min(max_test, round(len(rows) * test_frac)))
    return rows[n:], rows[:n]


def load_image(x, base="."):
    """RGB PIL image from a path (relative to base), a URL, a PIL image or a {"bytes", "path"} dict."""
    image = need("PIL.Image", "pillow")
    if isinstance(x, dict):
        x = io.BytesIO(x["bytes"]) if x.get("bytes") else x["path"]
    elif isinstance(x, str) and x.startswith(("http://", "https://")):
        x = io.BytesIO(urllib.request.urlopen(x, timeout=60).read())
    elif isinstance(x, str) and not os.path.isabs(x):
        x = os.path.join(base, x)
    return (x if hasattr(x, "convert") else image.open(x)).convert("RGB")


def caption_folder(p, dest):
    """Copy the images of p["data"] into dest as jpg files with same-name .txt captions and return
    how many there are. A missing caption becomes p["caption"], if given. Sources: a folder or
    archive of images (captions in same-name .txt files), or an hf: dataset with image and
    text/caption columns."""
    os.makedirs(dest, exist_ok=True)
    items = []
    if p["data"].startswith("hf:"):
        cols = p.get("columns") or {}
        items = [(pick(r, "image", cols), pick(r, "text", cols)) for r in records(p)]
    else:
        root = fetch(p["data"])
        for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if path.lower().endswith(IMAGES):
                txt = os.path.splitext(path)[0] + ".txt"
                caption = open(txt, encoding="utf-8").read().strip() if os.path.exists(txt) else None
                items.append((path, caption))
    n = 0
    for image, caption in items:
        if image is None:
            continue
        load_image(image).save(os.path.join(dest, f"{n:05d}.jpg"), quality=95)
        caption = caption or p.get("caption")
        if caption:
            with open(os.path.join(dest, f"{n:05d}.txt"), "w", encoding="utf-8") as f:
                f.write(str(caption))
        n += 1
    return n


def audio_rows(p):
    """(audio_path, text) pairs. Sources: a folder with metadata.csv (LJSpeech style "file|text",
    or a header with audio and text columns), a table file with those columns, or an hf: audio
    dataset, whose clips are written into the cache."""
    cols = p.get("columns") or {}
    pairs = []
    if p["data"].startswith("hf:"):
        folder = os.path.join(CACHE, "audio", re.sub(r"\W", "_", p["data"]))
        os.makedirs(folder, exist_ok=True)
        for i, row in enumerate(records(p)):
            audio, text = pick(row, "audio", cols), pick(row, "text", cols)
            if not isinstance(audio, dict) or text is None:
                continue
            path = os.path.join(folder, f"{i:06d}{os.path.splitext(audio.get('path') or '')[1] or '.wav'}")
            if audio.get("bytes") and not os.path.exists(path):
                with open(path, "wb") as f:
                    f.write(audio["bytes"])
            pairs.append((path if audio.get("bytes") else audio.get("path"), str(text)))
    else:
        path = fetch(p["data"])
        base = path if os.path.isdir(path) else os.path.dirname(path)
        meta = path
        if os.path.isdir(path):
            names = ("metadata.csv", "metadata.tsv", "metadata.txt", "transcripts.csv")
            found = [os.path.join(path, n) for n in names if os.path.exists(os.path.join(path, n))]
            found = found or sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
            if not found:
                raise SystemExit(f"No metadata.csv (file|text per line) in {path}")
            meta = found[0]
        with open(meta, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
        if lines and "|" in lines[0]:  # LJSpeech style: id|text[|normalized text]
            for line in lines:
                parts = line.split("|")
                if len(parts) < 2 or parts[0].strip().lower() in ("audio_file", "file", "path", "audio", "id"):
                    continue
                text = parts[2] if len(parts) > 2 and parts[2].strip() else parts[1]
                pairs.append((_audio_path(base, parts[0].strip()), text.strip()))
        else:
            for row in load_table(meta).to_dict("records"):
                audio, text = pick(row, "audio", cols), pick(row, "text", cols)
                if audio is not None and text is not None:
                    pairs.append((_audio_path(base, str(audio)), str(text)))
    found = [(a, t) for a, t in pairs if a and os.path.exists(a) and t.strip()]
    if len(found) < len(pairs):
        log(f"Skipped {len(pairs) - len(found)} rows whose audio file was missing or text empty.")
    if not found:
        raise SystemExit("No audio clips with transcripts found.")
    return found


def _audio_path(base, name):
    for candidate in (name, os.path.join(base, name), os.path.join(base, "wavs", name)):
        for ext in ("", ".wav", ".flac", ".mp3"):
            if os.path.exists(candidate + ext):
                return os.path.abspath(candidate + ext)
    return None


# ------------------------------------------------------------------ tables

def guess_task(y):
    """classification for non-numeric targets or integers with at most 20 values, else regression."""
    pd = need("pandas")
    numeric = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    return "classification" if not numeric or (pd.api.types.is_integer_dtype(y) and y.nunique() <= 20) else "regression"


def split_table(df, target, kind, test_frac=0.2):
    """Seeded (train, test) split of a table, stratified for classification when it can be."""
    model_selection = need("sklearn.model_selection", "scikit-learn")
    y = df[target].astype(str)
    strat = y if kind == "classification" and y.value_counts().min() >= 2 else None
    train, test = model_selection.train_test_split(df, test_size=test_frac, random_state=SEED, stratify=strat)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def table_score(kind, y_true, y_pred):
    """(score, metric, extra metrics): accuracy for classification, R² for regression."""
    m = need("sklearn.metrics", "scikit-learn")
    if kind == "classification":
        t, pr = [str(v) for v in y_true], [str(v) for v in y_pred]
        return float(m.accuracy_score(t, pr)), "accuracy", {"f1_macro": float(m.f1_score(t, pr, average="macro"))}
    return float(m.r2_score(y_true, y_pred)), "r2", {"rmse": float(m.mean_squared_error(y_true, y_pred) ** 0.5)}


def table_baselines(kind, train, test, target):
    """Test scores of a constant guess (majority class or mean) and a plain linear model on the same
    split: the floor a trained model has to beat."""
    pd = need("pandas")
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X, Xt = (d.drop(columns=[target]).select_dtypes(exclude=["datetime", "datetimetz"]) for d in (train, test))
    text = {c: object for c in X if not pd.api.types.is_numeric_dtype(X[c])}
    X, Xt = X.astype(text), Xt.astype(text)
    y = train[target].astype(str) if kind == "classification" else train[target]
    prep = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), make_column_selector(dtype_include="number")),
        (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", max_categories=20)),
         make_column_selector(dtype_exclude="number")))
    models = {"constant guess": DummyClassifier(strategy="most_frequent") if kind == "classification" else DummyRegressor(),
              "linear model": make_pipeline(prep, LogisticRegression(max_iter=1000) if kind == "classification" else Ridge())}
    return {name: round(table_score(kind, test[target], m.fit(X, y).predict(Xt))[0], 4) for name, m in models.items()}


# ------------------------------------------------------------------ text and speech scores

def _words(s):
    return re.sub(r"[^\w\s]", " ", str(s).lower()).split()


def token_f1(pred, ref):
    """SQuAD-style word-overlap F1 between a generated answer and the reference."""
    p, r = _words(pred), _words(ref)
    if not p or not r:
        return float(p == r)
    pool, common = list(r), 0
    for w in p:
        if w in pool:
            pool.remove(w)
            common += 1
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def wer(preds, refs):
    """Word error rate over transcripts: word edit distance divided by reference words."""
    errors = total = 0
    for pred, ref in zip(preds, refs):
        p, r = _words(pred), _words(ref)
        row = list(range(len(p) + 1))
        for i, rw in enumerate(r, 1):
            prev, row[0] = row[0], i
            for j, pw in enumerate(p, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != pw))
        errors, total = errors + row[-1], total + len(r)
    return errors / max(total, 1)


def asr_wer(wavs, texts, model="openai/whisper-small"):
    """Word error rate of Whisper's transcripts of generated speech against the text it should
    say: an automatic intelligibility score for voices (lower is better). A missing file counts
    as silence."""
    transformers, librosa, torch = need("transformers"), need("librosa"), need("torch")
    asr = transformers.pipeline("automatic-speech-recognition", model=model,
                                device=0 if torch.cuda.is_available() else -1)
    preds = [asr({"raw": librosa.load(w, sr=16000)[0], "sampling_rate": 16000})["text"] if os.path.exists(w) else ""
             for w in wavs]
    return wer(preds, texts)


# ------------------------------------------------------------------ exporting and results

def to_gguf(model_dir, outtype="q8_0"):
    """Convert a Hugging Face model folder to model.gguf with llama.cpp's converter and write an
    Ollama Modelfile beside it. Returns the gguf path, or None when conversion fails (the
    Hugging Face folder still works with transformers, vLLM and `ollama create` for many models)."""
    try:
        repo = clone("https://github.com/ggml-org/llama.cpp")
        pip("sentencepiece", "protobuf")
        out = os.path.join(model_dir, "model.gguf")
        run([sys.executable, os.path.join(repo, "convert_hf_to_gguf.py"), model_dir, "--outfile", out,
             "--outtype", outtype])
        with open(os.path.join(model_dir, "Modelfile"), "w") as f:
            f.write("FROM ./model.gguf\n")
        return out
    except (OSError, subprocess.CalledProcessError) as e:
        log(f"GGUF conversion failed ({e}); the Hugging Face model folder is complete.")
        return None


def outdir(p):
    """The job's output folder (outputs/ next to the job unless p["out"] says otherwise)."""
    path = os.path.abspath(p.get("out") or "outputs")
    os.makedirs(path, exist_ok=True)
    return path


def finish(p, score=None, metric=None, higher_is_better=True, **info):
    """Write outputs/result.json, which the factory reads to pick the winner. Recipes pass model=
    (the file or folder to ship) and, when they start from one, base_model= (what to compare with)."""
    out = outdir(p)
    result = {"recipe": p.get("recipe"), "name": p.get("name"), "score": score, "metric": metric,
              "higher_is_better": higher_is_better, **info}
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    log("result:", json.dumps(result, default=str)[:600])
    return result


# ------------------------------------------------------------------ running several jobs (factory and notebooks)

def run_jobs(folders, parallel=None):
    """Run job folders (each holds job.py) at the same time, one per GPU or `parallel` at once,
    and return their results. Output goes to <folder>/outputs, the log to <folder>/job.log."""
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue

    gpus = gpu_count()
    width = parallel or gpus or 2
    slots = Queue()
    for i in range(width):
        slots.put(i)

    def one(folder):
        slot = slots.get()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(slot % gpus)  # each job gets a GPU to itself
        cmd = ["uv", "run", "job.py"] if shutil.which("uv") else [sys.executable, "job.py"]
        log(f"started {os.path.basename(folder)}" + (f" on GPU {slot % gpus}" if gpus else ""))
        try:
            with open(os.path.join(folder, "job.log"), "w") as out:
                code = subprocess.run(cmd, cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
        finally:
            slots.put(slot)
        result_path = os.path.join(folder, "outputs", "result.json")
        if code == 0 and os.path.exists(result_path):
            with open(result_path) as f:
                result = {**json.load(f), "ok": True, "folder": folder}
        else:
            with open(os.path.join(folder, "job.log"), errors="replace") as f:
                result = {"ok": False, "folder": folder, "name": os.path.basename(folder), "error": f.read()[-2000:]}
        log(f"finished {os.path.basename(folder)}: " + (f"{result.get('metric')} = {result.get('score')}"
                                                        if result["ok"] else "FAILED, see job.log"))
        return result

    with ThreadPoolExecutor(width) as pool:
        return list(pool.map(one, folders))


def pick_winner(results):
    """The successful result with the best score, or None. Results are only compared when they
    report the same metric."""
    scored = [r for r in results if r.get("ok") and r.get("score") is not None]
    if not scored or len({r.get("metric") for r in scored}) > 1:
        return None
    return max(scored, key=lambda r: r["score"] if r.get("higher_is_better", True) else -r["score"])
