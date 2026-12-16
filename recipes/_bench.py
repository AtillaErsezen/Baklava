"""Benchmarks and shipping for AI Factory jobs.

factory.py pastes this file into every job after _common.py. After training, after(p) runs the
public benchmark for the job's task on the trained model (when p["bench"] is set), compares it
with the model it started from, and pushes the outputs to the Hugging Face Hub with a model card
(when p["push_to_hub"] is set). Benchmark libraries are installed only when a benchmark runs.
"""
from _common import *  # noqa: F403 -- for imports from factory.py; dropped when pasted into a job

HARVARD = [  # Harvard sentences (IEEE 1969), the classic public test set for speech
    "The birch canoe slid on the smooth planks.", "Glue the sheet to the dark blue background.",
    "It's easy to tell the depth of a well.", "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.", "The juice of lemons makes fine punch.",
    "The box was thrown beside the parked truck.", "The hogs were fed chopped corn and garbage.",
    "Four hours of steady work faced us.", "A large size in stockings is hard to sell.",
    "The boy was there when the sun rose.", "A rod is used to catch pink salmon.",
    "The source of the huge river is the clear spring.", "Kick the ball straight and follow through.",
    "Help the woman get back to her feet.", "A pot of tea helps to pass the evening.",
    "Smoky fires lack flame and heat.", "The soft cushion broke the man's fall.",
    "The salt breeze came across from the sea.", "The girl at the booth sold fifty bonds.",
]
_DB_SHARED = ["a {0} {1} in the jungle", "a {0} {1} in the snow", "a {0} {1} on the beach",
              "a {0} {1} on a cobblestone street", "a {0} {1} on top of pink fabric", "a {0} {1} on top of a wooden floor",
              "a {0} {1} with a city in the background", "a {0} {1} with a mountain in the background",
              "a {0} {1} with a blue house in the background", "a {0} {1} on top of a purple rug in a forest"]
_DB_END = ["a red {0} {1}", "a purple {0} {1}", "a shiny {0} {1}", "a wet {0} {1}", "a cube shaped {0} {1}"]
DREAMBENCH = {  # DreamBooth's evaluation prompts ({0} = trigger word, {1} = class noun)
    "object": _DB_SHARED + [
        "a {0} {1} with a wheat field in the background", "a {0} {1} with a tree and autumn leaves in the background",
        "a {0} {1} with the Eiffel Tower in the background", "a {0} {1} floating on top of water",
        "a {0} {1} floating in an ocean of milk", "a {0} {1} on top of green grass with sunflowers around it",
        "a {0} {1} on top of a mirror", "a {0} {1} on top of the sidewalk in a crowded street",
        "a {0} {1} on top of a dirt road", "a {0} {1} on top of a white rug"] + _DB_END,
    "live": _DB_SHARED + [
        "a {0} {1} wearing a red hat", "a {0} {1} wearing a santa hat", "a {0} {1} wearing a rainbow scarf",
        "a {0} {1} wearing a black top hat and a monocle", "a {0} {1} in a chef outfit",
        "a {0} {1} in a firefighter outfit", "a {0} {1} in a police outfit", "a {0} {1} wearing pink glasses",
        "a {0} {1} wearing a yellow shirt", "a {0} {1} in a purple wizard outfit"] + _DB_END,
}
LM_EVAL = {  # preset: (lm-evaluation-harness tasks, examples per task or None for all, use the chat template)
    "quick": ("arc_easy,hellaswag,winogrande", 500, False),
    "knowledge": ("mmlu", 50, False),
    "math": ("gsm8k", 250, True),
    "instruct": ("ifeval", None, True),
    "leaderboard": ("leaderboard", None, True),  # the Open LLM Leaderboard v2 set; hours on one GPU
}
ASR_SETS = "hf-audio/open-asr-leaderboard"  # the Open ASR Leaderboard's English test sets
LMMS_MODELS = {"qwen2_5_vl": "qwen2_5_vl", "qwen3_vl": "qwen3_vl", "qwen2_vl": "qwen2_vl", "llava_onevision": "llava_onevision"}
HUB_TASKS = {"llm": "text-generation", "pretrain": "text-generation", "vlm": "image-text-to-text",
             "stt": "automatic-speech-recognition", "tts": "text-to-speech", "image": "text-to-image",
             "video": "text-to-video", "decision": "text-classification"}
NOT_UPLOADED = ["checkpoints/**", "dataset/**", "data/**", "text/**", "voice/**", "train/**", "cache/**",
                "**/*.part", "**/optimizer.pt"]
_HEADLINE = ("acc_norm,none", "acc,none", "exact_match,strict-match", "exact_match,flexible-extract",
             "prompt_level_strict_acc,none", "exact_match,none", "f1,none")


def bench_row(benchmark, metric, value, other=None, other_label=None, higher_is_better=True, **extra):
    """One benchmark result: this model's value and, when there is one, the value it is compared with."""
    row = {"benchmark": benchmark, "metric": metric, "value": None if value is None else round(float(value), 4),
           "higher_is_better": higher_is_better, **extra}
    if other is not None:
        row.update(other=round(float(other), 4), other_label=other_label)
    return row


# ------------------------------------------------------------------ language models

def harness_results(folder):
    """{task: (metric, value)} from the newest lm-evaluation-harness style results*.json under folder."""
    files = sorted(glob.glob(os.path.join(folder, "**", "*results*.json"), recursive=True), key=os.path.getmtime)
    if not files:
        raise RuntimeError(f"No results file was written under {folder}")
    with open(files[-1]) as f:
        results = json.load(f).get("results", {})
    out = {}
    for task, metrics in results.items():
        numeric = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and "stderr" not in k}
        key = next((k for k in _HEADLINE if k in numeric), next(iter(numeric), None))
        if key:
            out[task] = (key.split(",")[0], float(numeric[key]))
    return out


def lm_eval(model, tasks, limit, out, chat):
    """Run EleutherAI's lm-evaluation-harness on a Hugging Face model (folder or Hub id)."""
    pip("lm_eval[hf,ifeval,math,sentencepiece]")
    cmd = [tool("lm_eval"), "--model", "hf", "--model_args", f"pretrained={model},dtype=auto", "--tasks", tasks,
           "--batch_size", "auto", "--output_path", out]
    run(cmd + (["--limit", limit] if limit else []) + (["--apply_chat_template"] if chat else []))
    return harness_results(out)


def bench_llm(p, r, suite):
    """lm-evaluation-harness on the fine-tuned model and on the model it started from."""
    if not r.get("model") or not os.path.isdir(str(r["model"])):
        return [], "No local Hugging Face model folder to benchmark."
    tasks, limit, chat = LM_EVAL.get(suite, (suite, None, False))  # a preset, or lm-eval task names
    out = os.path.join(outdir(p), "bench")
    ours = lm_eval(r["model"], tasks, limit, os.path.join(out, "model"), chat)
    base = lm_eval(r["base_model"], tasks, limit, os.path.join(out, "base"), chat) \
        if r.get("base_model") and p.get("bench_base", True) else {}
    note = f"lm-evaluation-harness, tasks {tasks}" + (f", first {limit} examples per task" if limit else "")
    return [bench_row(task, metric, value, base.get(task, (None, None))[1], "base model")
            for task, (metric, value) in ours.items()], note


def bench_pretrain(p, r, suite):
    """LitGPT's evaluate (lm-evaluation-harness underneath) on the checkpoint trained from scratch."""
    tasks, limit, _ = LM_EVAL.get(suite, (suite, None, False))
    out = os.path.join(outdir(p), "bench")
    run([tool("litgpt"), "evaluate", r["model"], "--tasks", tasks, "--batch_size", "4", "--out_dir", out]
        + (["--limit", limit] if limit else []))
    note = f"LitGPT evaluate (lm-evaluation-harness), tasks {tasks}; small models from scratch score near chance"
    return [bench_row(task, metric, value) for task, (metric, value) in harness_results(out).items()], note


def bench_vlm(p, r, suite):
    """lmms-eval (MME by default) on the fine-tuned vision-language model and its base model."""
    with open(os.path.join(r["model"], "config.json")) as f:
        arch = json.load(f).get("model_type")
    kind = p.get("lmms_model") or LMMS_MODELS.get(arch)
    if not kind:
        return [], f"lmms-eval has no model type for '{arch}'; set lmms_model to its --model name."
    pip("lmms-eval @ git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git")
    tasks = "mme" if suite in ("default", "quick", True) else suite
    scores = {}
    for who, model in (("model", r["model"]), ("base", r.get("base_model"))):
        if model:
            out = os.path.join(outdir(p), "bench", who)
            run([sys.executable, "-m", "lmms_eval", "--model", kind, "--model_args", f"pretrained={model}",
                 "--tasks", tasks, "--batch_size", "1", "--limit", "300", "--output_path", out])
            scores[who] = harness_results(out)
    return [bench_row(t, m, v, scores.get("base", {}).get(t, (None, None))[1], "base model")
            for t, (m, v) in scores["model"].items()], f"lmms-eval, tasks {tasks}, first 300 examples"


# ------------------------------------------------------------------ speech

def bench_stt(p, r, suite):
    """Word error rate on the Open ASR Leaderboard's English test sets, for the fine-tuned model and
    its base model, after the leaderboard's text normalisation."""
    if (p.get("language") or "english").lower() not in ("english", "en"):
        return [], "The Open ASR Leaderboard sets are English; pass bench=<config,...> to use them anyway."
    configs = ["librispeech", "tedlium", "voxpopuli"] if suite in ("default", "quick", True) else suite.split(",")
    dsl, librosa, transformers, torch = need("datasets"), need("librosa"), need("transformers"), need("torch")
    sets = {}
    for config in configs:  # streamed: only the clips used are downloaded
        ds = dsl.load_dataset(ASR_SETS, config, split="test", streaming=True).cast_column("audio", dsl.Audio(decode=False))
        sets[config] = [(librosa.load(io.BytesIO(x["audio"]["bytes"]), sr=16000)[0], x["text"])
                        for x in ds.take(200) if x["audio"].get("bytes") and x.get("text")]
    scores = {}
    for who, model in (("model", r["model"]), ("base", r.get("base_model"))):
        if not model:
            continue
        asr = transformers.pipeline("automatic-speech-recognition", model=model,
                                    device=0 if torch.cuda.is_available() else -1)
        norm = getattr(asr.tokenizer, "normalize", None) or (lambda s: s)  # Whisper's English normaliser
        for config, clips in sets.items():
            preds = [o["text"] for o in asr([{"raw": a, "sampling_rate": 16000} for a, _ in clips], batch_size=8)]
            scores[(who, config)] = wer([norm(x) for x in preds], [norm(t) for _, t in clips])
    return [bench_row(f"{c} (Open ASR Leaderboard)", "wer", scores[("model", c)], scores.get(("base", c)), "base model",
                      higher_is_better=False) for c in configs], "200 clips per test set, streamed from " + ASR_SETS


def bench_tts(p, r, suite):
    """Seed-TTS-eval style scores on the Harvard sentences the job spoke with the new voice:
    intelligibility (Whisper large-v3 word error rate), speaker similarity to the reference clip
    (WavLM speaker verification) and naturalness (UTMOS). Real recordings of the speaker are the comparison."""
    samples = [s for s in r.get("bench_samples") or [] if os.path.exists(s["wav"])]
    if not samples:
        return [], "The job rendered no benchmark sentences."
    librosa, transformers, torch = need("librosa"), need("transformers"), need("torch")
    wavs, texts = [s["wav"] for s in samples], [s["text"] for s in samples]
    real = [w for w in r.get("real_samples") or [] if os.path.exists(w)]
    rows = [bench_row("Harvard sentences: intelligibility", "wer", asr_wer(wavs, texts, "openai/whisper-large-v3-turbo"),
                      higher_is_better=False)]
    load = lambda w: librosa.load(w, sr=16000)[0]  # noqa: E731
    mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    utmos = lambda ws: sum(float(mos(torch.from_numpy(load(w)).unsqueeze(0), 16000)) for w in ws) / len(ws)  # noqa: E731
    rows.append(bench_row("Harvard sentences: naturalness", "utmos", utmos(wavs), utmos(real) if real else None,
                          "real recordings"))
    if r.get("reference") and os.path.exists(r["reference"]):
        fx = transformers.Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        sv = transformers.WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()

        def embed(w):
            with torch.no_grad():
                e = sv(**fx(load(w), sampling_rate=16000, return_tensors="pt")).embeddings
            return torch.nn.functional.normalize(e, dim=-1)[0]

        ref = embed(r["reference"])
        sim = lambda ws: sum(float(embed(w) @ ref) for w in ws) / len(ws)  # noqa: E731
        rows.append(bench_row("Harvard sentences: speaker similarity", "cosine", sim(wavs), sim(real) if real else None,
                              "real recordings"))
    return rows, f"{len(wavs)} Harvard sentences; UTMOS22 (SpeechMOS) and WavLM-base-plus-sv"


# ------------------------------------------------------------------ images and video

def _frames(path):
    """RGB frames of an image, an animated image or a video file."""
    image, sequence = need("PIL.Image", "pillow"), need("PIL.ImageSequence", "pillow")
    try:
        with image.open(path) as im:
            return [f.convert("RGB") for f in sequence.Iterator(im)]
    except Exception:  # not an image Pillow can open: decode it as a video
        need("av")
        iio = need("imageio.v3", "imageio")
        return [image.fromarray(f) for f in iio.imread(path, index=None, plugin="pyav")]


def bench_media(p, r, suite):
    """DreamBench protocol on the samples rendered with DreamBooth's prompts before and after
    training: DINO ViT-S/16 and CLIP ViT-B/32 image similarity to your images (subject fidelity) and
    CLIP text similarity to the prompt (prompt following). Videos also get VBench's consistency
    method: DINO (subject) and CLIP (background) similarity between consecutive frames."""
    folder, prompts = r.get("samples"), r.get("bench_prompts") or []
    if not folder or not prompts or not os.path.isdir(folder):
        return [], "No benchmark samples were rendered."
    by_step = {}
    for f in glob.glob(os.path.join(folder, "*")):
        m = re.search(r"_(\d{9})_(\d+)\.\w+$", f)
        if m:
            by_step.setdefault(int(m.group(1)), {})[int(m.group(2))] = f
    if not by_step:
        return [], f"No sample files matched in {folder}."
    transformers, torch = need("transformers"), need("torch")
    clip = transformers.CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    clip_proc = transformers.CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    dino = transformers.AutoModel.from_pretrained("facebook/dino-vits16").eval()
    dino_proc = transformers.AutoImageProcessor.from_pretrained("facebook/dino-vits16")
    unit = lambda x: torch.nn.functional.normalize(x, dim=-1)  # noqa: E731
    with torch.no_grad():
        img_clip = lambda ims: unit(clip.get_image_features(**clip_proc(images=ims, return_tensors="pt")))  # noqa: E731
        img_dino = lambda ims: unit(dino(**dino_proc(images=ims, return_tensors="pt")).last_hidden_state[:, 0])  # noqa: E731
        real = [load_image(f) for f in sorted(glob.glob(os.path.join(r.get("training_images") or "", "*.jpg")))[:20]]
        real_clip, real_dino = (img_clip(real), img_dino(real)) if real else (None, None)
        scores = {}
        for step in (min(by_step), max(by_step)):
            clip_t, clip_i, dino_i, subj, back = [], [], [], [], []
            for i, path in sorted(by_step[step].items()):
                if i >= len(prompts):
                    continue
                frames = _frames(path)[:16]
                fc, fd = img_clip(frames), img_dino(frames)
                text = unit(clip.get_text_features(**clip_proc(text=[prompts[i]], return_tensors="pt", padding=True)))
                clip_t.append(float((fc @ text.T).mean()))
                if real:
                    clip_i.append(float((fc @ real_clip.T).mean()))
                    dino_i.append(float((fd @ real_dino.T).mean()))
                if len(frames) > 1:
                    subj.append(float((fd[1:] * fd[:-1]).sum(-1).mean()))
                    back.append(float((fc[1:] * fc[:-1]).sum(-1).mean()))
            mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
            scores[step] = {"DreamBench DINO (subject fidelity)": mean(dino_i), "DreamBench CLIP-I (subject fidelity)": mean(clip_i),
                            "DreamBench CLIP-T (prompt following)": mean(clip_t),
                            "VBench subject consistency (DINO)": mean(subj), "VBench background consistency (CLIP)": mean(back)}
    first, last = min(by_step), max(by_step)
    rows = [bench_row(name, "cosine", value, scores[first][name] if first != last else None, "before training")
            for name, value in scores[last].items() if value is not None]
    return rows, f"{len(prompts)} DreamBench prompts, samples at step {first} and step {last}"


# ------------------------------------------------------------------ vision and decisions

def bench_vision(p, r, suite):
    """Ultralytics benchmark mode: accuracy and speed of the trained model after export to each format."""
    from ultralytics.utils.benchmarks import benchmark as yolo_benchmark

    rows = []
    for fmt in (["onnx"] if suite in ("default", "quick", True) else suite.split(",")):
        table = yolo_benchmark(model=r["model"], data=r["bench_data"], imgsz=r.get("imgsz") or 640, format=fmt,
                               device=0 if gpu_count() else "cpu")
        for row in (table.to_dicts() if hasattr(table, "to_dicts") else []):
            numbers = {k: v for k, v in row.items() if isinstance(v, (int, float))}
            metric = next((k for k in numbers if "map" in k.lower() or "acc" in k.lower()), None)
            rows.append(bench_row(f"{row.get('Format', fmt)} export", metric or "value", numbers.get(metric),
                                  **{k: v for k, v in numbers.items() if k != metric}))
    return rows, "Ultralytics benchmark mode on the validation data"


def bench_decision(p, r, suite):
    """Kev's public transfer suite (decision questions from sources the model never trained on), for
    the fine-tuned checkpoint and the checkpoint it started from."""
    suite = "evals/v4/transfer-v4" if suite in ("default", "quick", True) else suite
    repo, uv = clone("https://github.com/jaredpalmer/kev"), shutil.which("uv") or tool("uv")
    scores = {}
    for who, run_ref in (("model", r["model"]), ("base", r.get("base_model"))):
        if run_ref:
            out = os.path.join(outdir(p), "bench", who)
            run([uv, "run", "python", "-m", "kev.benchmark", "--run", run_ref, "--suite", suite, "--out", out], cwd=repo)
            with open(os.path.join(out, "report.json")) as f:
                scores[who] = json.load(f)
    base = scores.get("base", {})
    keys = [k for k, v in scores["model"].items() if isinstance(v, (int, float))]
    return [bench_row(f"{suite.split('/')[-1]}: {k}", k, scores["model"][k], base.get(k), "starting checkpoint")
            for k in keys], f"Kev benchmark on {suite}; published: Kev-4B 0.817 new-source accuracy (dev), Jev 0.857"


NO_BENCH = {  # tasks judged on the user's own data, where no public benchmark applies
    "tabular": "Public table benchmarks compare methods across many datasets, not one model on your data; "
               "see the baselines: a constant guess and a linear model on the same split.",
    "clustering": "No public benchmark applies to clustering your own data; see the silhouette, Davies-Bouldin "
                  "and Calinski-Harabasz scores.",
}
BENCHES = {"llm": bench_llm, "pretrain": bench_pretrain, "vlm": bench_vlm, "stt": bench_stt, "tts": bench_tts,
           "image": bench_media, "video": bench_media, "vision": bench_vision, "decision": bench_decision}


def benchmark(p, r):
    """Run the task's public benchmark on the trained model; returns {"suite", "note", "rows"}."""
    suite = "quick" if p["bench"] in (True, "default") else p["bench"]
    fn = BENCHES.get(p.get("task"))
    if not fn:
        return {"suite": suite, "rows": [], "note": NO_BENCH.get(p.get("task"), f"No public benchmark for {p.get('task')}.")}
    log(f"Benchmark: {fn.__name__} ({suite})")
    rows, note = fn(p, r, suite)
    return {"suite": suite, "note": note, "rows": rows}


# ------------------------------------------------------------------ shipping

def _yaml(value):
    return json.dumps(value, ensure_ascii=False)  # a JSON scalar or list is valid YAML


def model_card(p, r, repo, recipe=None, usage=None):
    """README.md for the Hub: metadata (base model, tags, benchmark results as model-index) and the
    results, benchmarks, usage and settings in prose."""
    recipe = recipe or globals().get("RECIPE") or {}
    usage = usage or (globals().get("__doc__") or "")
    task = p.get("task")
    lines = ["---", "tags: " + _yaml(["ai-factory", str(task), p.get("recipe")])]
    if r.get("base_model") and isinstance(r["base_model"], str) and "/" in r["base_model"] and not os.path.exists(r["base_model"]):
        lines.append("base_model: " + _yaml(r["base_model"]))
    if str(p.get("data", "")).startswith("hf:"):
        lines.append("datasets: " + _yaml([p["data"][3:].split(":")[0]]))
    rows = [x for x in (r.get("bench") or {}).get("rows", []) if x.get("value") is not None]
    if rows and task in HUB_TASKS:
        lines += ["model-index:", f"- name: {_yaml(repo.split('/')[-1])}", "  results:"]
        for x in rows:
            lines += [f"  - task: {{type: {_yaml(HUB_TASKS[task])}}}",
                      f"    dataset: {{name: {_yaml(x['benchmark'])}, type: {_yaml(x['benchmark'].split(' ')[0])}}}",
                      f"    metrics: [{{type: {_yaml(x['metric'])}, value: {x['value']}}}]"]
    lines += ["---", "", f"# {repo.split('/')[-1]}", "",
              f"Trained with the AI Factory recipe `{p.get('recipe')}`, which wraps {recipe.get('repo', 'an open-source tool')}."]
    if r.get("score") is not None:
        lines += ["", f"Held-out score: **{r['metric']} = {r['score']:.4f}** "
                      f"({'higher' if r.get('higher_is_better', True) else 'lower'} is better)."]
    if rows:
        lines += ["", "## Benchmarks", "", f"{(r.get('bench') or {}).get('note', '')}", "",
                  "| Benchmark | Metric | This model | Compared with | Their value |", "|---|---|---|---|---|"]
        lines += [f"| {x['benchmark']} | {x['metric']} | {x['value']} | {x.get('other_label') or ''} | "
                  f"{x.get('other', '')} |" for x in rows]
    output = re.search(r"Output:(.*?)(?:\n[A-Z][\w ]+:|\Z)", usage, re.S)
    if output:
        lines += ["", "## Use it", "", " ".join(output.group(1).split())]
    if task == "llm" and r.get("gguf"):
        lines += ["", f"With Ollama: `ollama run hf.co/{repo}`"]
    settings = {k: v for k, v in p.items() if k not in ("data", "push_to_hub", "out") and v not in (None, [], {})}
    lines += ["", "## Training settings", "", "```json", json.dumps(settings, indent=2, default=str), "```",
              "", f"Licence: the tool is {recipe.get('license', 'see its repository')}; the model also keeps its base model's licence."]
    return "\n".join(lines) + "\n"


def ship_hub(p, r, repo=None, private=True, recipe=None, usage=None):
    """Upload the outputs (without checkpoints and copies of the data) to a Hub model repo with a
    model card. Uses HF_TOKEN, else the token saved by `hf auth login`. Returns the repo URL."""
    hub = need("huggingface_hub")
    repo = repo or p["push_to_hub"]
    out = outdir(p)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(model_card(p, r, repo, recipe, usage))
    token = secret("HF_TOKEN", required=False)
    hub.create_repo(repo, private=private, exist_ok=True, token=token)
    hub.upload_folder(folder_path=out, repo_id=repo, token=token, ignore_patterns=NOT_UPLOADED)
    log(f"Shipped to https://huggingface.co/{repo}")
    return f"https://huggingface.co/{repo}"


def after(p):
    """Runs after main(): benchmark the model (p["bench"]) and push the outputs to the Hub
    (p["push_to_hub"]), recording both in outputs/result.json. A failed benchmark is recorded,
    not raised, so the trained model is never lost to it."""
    path = os.path.join(outdir(p), "result.json")
    with open(path) as f:
        r = json.load(f)
    if p.get("bench"):
        try:
            r["bench"] = benchmark(p, r)
        except Exception as e:
            log(f"Benchmark failed: {type(e).__name__}: {e}")
            r["bench"] = {"suite": p["bench"], "rows": [], "error": f"{type(e).__name__}: {e}"}
        with open(path, "w") as f:
            json.dump(r, f, indent=2, default=str)
    if p.get("push_to_hub"):
        r["shipped"] = [{"to": "hf", "url": ship_hub(p, r)}]
        with open(path, "w") as f:
            json.dump(r, f, indent=2, default=str)
    return r
