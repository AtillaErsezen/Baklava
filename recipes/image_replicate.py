# /// script
# requires-python = ">=3.10"
# dependencies = ["replicate>=1.0", "pillow"]
# ///
"""Train a FLUX LoRA on Replicate with their fast-flux-trainer and download the weights.

Repo: https://replicate.com/replicate/fast-flux-trainer (client: https://github.com/replicate/replicate-python)
Data: images with optional same-name .txt captions (a folder, an archive or an hf: dataset).
Score: none. Output: the weight files Replicate returns, in outputs/, and a new version of your
destination model on Replicate.
Cost: billed by Replicate. Needs REPLICATE_API_TOKEN and destination=<your user>/<model name>
(created as a private model when it does not exist).
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "image",
    "title": "Hosted FLUX LoRA (Replicate)",
    "repo": "https://replicate.com/replicate/fast-flux-trainer",
    "license": "FLUX.1 [dev] non-commercial licence",
    "gpu": None,
    "keys": ["REPLICATE_API_TOKEN"],
    "hosted": True,
    "params": {"trainer": "replicate/fast-flux-trainer", "destination": None, "trigger_word": "TOK",
               "lora_type": "subject", "inputs": {}, "caption": None, "poll_seconds": 30},
    "candidates": [{}],
}


def main(p):
    secret("REPLICATE_API_TOKEN")
    replicate = need("replicate")
    if not p["destination"] or "/" not in p["destination"]:
        raise SystemExit("Set destination=<your Replicate user>/<model name> for the trained weights.")
    out = outdir(p)
    n = caption_folder(p, os.path.join(out, "dataset"))
    if not n:
        raise SystemExit("No images found in the data.")
    archive = shutil.make_archive(os.path.join(out, "images"), "zip", os.path.join(out, "dataset"))
    try:
        replicate.models.get(p["destination"])
    except Exception:
        owner, name = p["destination"].split("/", 1)
        replicate.models.create(owner=owner, name=name, visibility="private", hardware="gpu-t4")
    version = replicate.models.get(p["trainer"]).latest_version.id
    with open(archive, "rb") as images:
        training = replicate.trainings.create(
            model=p["trainer"], version=version, destination=p["destination"],
            input={"input_images": images, "trigger_word": p["trigger_word"], "lora_type": p["lora_type"], **p["inputs"]})
    log(f"Replicate training {training.id} started.")
    while training.status not in ("succeeded", "failed", "canceled"):
        time.sleep(p["poll_seconds"])
        training.reload()
    if training.status != "succeeded":
        raise SystemExit(f"Replicate training {training.id} {training.status}: {training.error}")
    output = training.output or {}
    files = [download(v, os.path.join(out, re.sub(r"[^\w.-]", "_", v.split("?")[0].split("/")[-1])))
             for v in output.values() if isinstance(v, str) and v.startswith("http")]
    finish(p, None, None, model=files[0] if files else None, files=files, images=n, training_id=training.id,
           version=output.get("version"))
