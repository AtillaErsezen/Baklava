# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml", "pillow"]
# ///
"""Train an image or video LoRA with Ostris AI Toolkit, starting from the toolkit's own example
config for the chosen model.

Repo: https://github.com/ostris/ai-toolkit
Data: images (jpg, png, webp; a folder, an archive or an hf: dataset with image and caption
columns) with same-name .txt captions. Video models (Wan) learn from still images too: the
toolkit trains them one frame at a time, so this teaches a look, character or style, not motion.
Score: none. Judge the samples it renders while training (outputs/<name>/samples).
Benchmark (bench): the DreamBench protocol. The samples become DreamBooth's evaluation prompts
(subject_kind "object" or "live", subject_class the noun, e.g. "dog"), rendered before training and
at the end, scored with DINO, CLIP-I and CLIP-T; video samples also get VBench's frame consistency.
Output: outputs/lora.safetensors, for ComfyUI, diffusers or the toolkit's own UI.
Presets, with the licence of their base model: chroma (Apache-2.0), flux_dev (gated,
non-commercial), flux_schnell (gated, Apache-2.0), qwen_image (Apache-2.0), sd35_large (gated),
wan21_1b, wan21_14b and wan22_14b (Apache-2.0). Gated models need HF_TOKEN and the licence
accepted on their Hugging Face page.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": ["image", "video"],
    "title": "Image and video LoRA (AI Toolkit)",
    "repo": "https://github.com/ostris/ai-toolkit",
    "license": "MIT; base models vary",
    "gpu": "L4",
    "keys": [],
    "params": {"preset": None, "steps": 2000, "trigger_word": None, "caption": None, "prompts": None,
               "subject_class": "subject", "subject_kind": "object",
               "torch_index": "https://download.pytorch.org/whl/cu128"},
    "candidates": [{}],
}
PRESETS = {  # preset: (example config in the repo, gated on Hugging Face)
    "chroma": ("train_lora_chroma_24gb.yaml", False),
    "flux_dev": ("train_lora_flux_24gb.yaml", True),
    "flux_schnell": ("train_lora_flux_schnell_24gb.yaml", True),
    "qwen_image": ("train_lora_qwen_image_24gb.yaml", False),
    "sd35_large": ("train_lora_sd35_large_24gb.yaml", True),
    "wan21_1b": ("train_lora_wan21_1b_24gb.yaml", False),
    "wan21_14b": ("train_lora_wan21_14b_24gb.yaml", False),
    "wan22_14b": ("train_lora_wan22_14b_24gb.yaml", False),
}


def main(p):
    import yaml

    preset = p["preset"] or ("wan21_1b" if p.get("task") == "video" else "chroma")
    if preset not in PRESETS:
        raise SystemExit(f"Unknown preset {preset!r}. Choose one of: {', '.join(PRESETS)}")
    example, gated = PRESETS[preset]
    if gated:
        secret("HF_TOKEN")
    out = outdir(p)
    images = os.path.join(out, "dataset")
    n = caption_folder(p, images)
    if not n:
        raise SystemExit("No images found in the data.")
    repo = clone("https://github.com/ostris/ai-toolkit")
    try:
        import torch  # noqa: F401  (Kaggle and Colab ship one; keep it)
    except ImportError:
        pip("torch", "torchvision", "torchaudio", "--index-url", p["torch_index"])
    pip("-r", os.path.join(repo, "requirements.txt"))

    with open(os.path.join(repo, "config", "examples", example)) as f:
        cfg = yaml.safe_load(f)
    name = re.sub(r"[^\w-]", "_", p.get("name") or preset)
    cfg["config"]["name"] = name
    proc = cfg["config"]["process"][0]
    proc.update(training_folder=out, device="cuda:0")
    proc["datasets"][0]["folder_path"] = images
    if p["trigger_word"]:
        proc["trigger_word"] = p["trigger_word"]
    proc["train"]["steps"] = p["steps"]
    proc["save"]["save_every"] = max(250, p["steps"] // 4)
    sample = proc.setdefault("sample", {})
    sample["sample_every"] = max(250, p["steps"] // 4)
    captions = [open(f, encoding="utf-8").read().strip() for f in sorted(glob.glob(os.path.join(images, "*.txt")))[:3]]
    prompts = p["prompts"] or [c for c in captions if c] or ["a photo"]
    sample["prompts"] = [("[trigger] " + s if p["trigger_word"] and "[trigger]" not in s else s) for s in prompts]
    bench_prompts = []
    if p.get("bench"):  # DreamBench: render its prompts before training and once at the end
        templates = DREAMBENCH[p["subject_kind"]][: 6 if p.get("task") == "video" else None]  # videos are slow to render
        fill = lambda t, trigger: " ".join(t.format(trigger, p["subject_class"]).split())  # noqa: E731
        sample["prompts"] = [fill(t, "[trigger]" if p["trigger_word"] else "") for t in templates]
        bench_prompts = [fill(t, "") for t in templates]
        sample["sample_every"] = p["steps"]
    cfg_path = os.path.join(out, "config.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    run([sys.executable, "run.py", cfg_path], cwd=repo)

    loras = sorted(glob.glob(os.path.join(out, name, "*.safetensors")), key=os.path.getmtime)
    if not loras:
        raise SystemExit(f"Training finished but no LoRA was written to {os.path.join(out, name)}")
    shutil.copy(loras[-1], os.path.join(out, "lora.safetensors"))
    finish(p, None, None, model=os.path.join(out, "lora.safetensors"), preset=preset, images=n,
           samples=os.path.join(out, name, "samples"), bench_prompts=bench_prompts, training_images=images)
