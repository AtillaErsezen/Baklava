# /// script
# requires-python = ">=3.10"
# dependencies = ["fal-client>=1.0", "pillow"]
# ///
"""Train a FLUX LoRA on fal.ai's GPUs through their API and download it.

Repo: https://fal.ai/models/fal-ai/flux-lora-fast-training (client: https://github.com/fal-ai/fal)
Data: images with optional same-name .txt captions (a folder, an archive or an hf: dataset).
Score: none. Output: outputs/lora.safetensors (diffusers format) and outputs/config.json.
Cost: billed by fal per run. Needs FAL_KEY. The FLUX.1 [dev] licence (non-commercial) applies to the base model.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "image",
    "title": "Hosted FLUX LoRA (fal.ai)",
    "repo": "https://fal.ai/models/fal-ai/flux-lora-fast-training",
    "license": "FLUX.1 [dev] non-commercial licence",
    "gpu": None,
    "keys": ["FAL_KEY"],
    "hosted": True,
    "params": {"endpoint": "fal-ai/flux-lora-fast-training", "trigger_word": None, "steps": 1000, "is_style": False,
               "caption": None},
    "candidates": [{}],
}


def main(p):
    secret("FAL_KEY")
    fal = need("fal_client", "fal-client")
    out = outdir(p)
    n = caption_folder(p, os.path.join(out, "dataset"))
    if not n:
        raise SystemExit("No images found in the data.")
    url = fal.upload_file(shutil.make_archive(os.path.join(out, "images"), "zip", os.path.join(out, "dataset")))
    args = {"images_data_url": url, "steps": p["steps"], "is_style": p["is_style"]}
    if p["trigger_word"]:
        args["trigger_word"] = p["trigger_word"]

    def show(update):
        for line in getattr(update, "logs", None) or []:
            log(line.get("message", line))

    result = fal.subscribe(p["endpoint"], arguments=args, with_logs=True, on_queue_update=show)
    lora = download(result["diffusers_lora_file"]["url"], os.path.join(out, "lora.safetensors"))
    if result.get("config_file"):
        download(result["config_file"]["url"], os.path.join(out, "config.json"))
    finish(p, None, None, model=lora, images=n, endpoint=p["endpoint"])
