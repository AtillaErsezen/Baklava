# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Benchmark an existing model, a local folder or a Hugging Face model id, with the public
benchmark for its task, optionally against another model (base_model).

Tasks: llm (EleutherAI lm-evaluation-harness), vlm (lmms-eval), stt (Open ASR Leaderboard test
sets), pretrain (LitGPT evaluate on a LitGPT checkpoint), vision (Ultralytics benchmark mode;
needs bench_data, the dataset yaml or folder) and decision (Kev's transfer suite). Voices and
image or video LoRAs are benchmarked inside their training job, which renders the samples.
Output: outputs/result.json with the benchmark rows.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": ["llm", "vlm", "stt", "pretrain", "vision", "decision"],
    "title": "Benchmark an existing model",
    "repo": "https://github.com/EleutherAI/lm-evaluation-harness",
    "license": "the benchmark tools' own licences",
    "gpu": "T4",
    "keys": [],
    "bench_only": True,
    "params": {"model": None, "base_model": None, "bench_data": None, "imgsz": None},
    "candidates": [{}],
}


def main(p):
    if not p["model"]:
        raise SystemExit("Set model=<a local folder or a Hugging Face model id>.")
    model = os.path.abspath(p["model"]) if os.path.exists(p["model"]) else p["model"]
    if not os.path.exists(model) and p["task"] in ("llm", "vlm"):  # these benchmarks read a local folder
        model = need("huggingface_hub").snapshot_download(p["model"], token=secret("HF_TOKEN", required=False))
    finish(p, None, None, model=model, base_model=p["base_model"], bench_data=p["bench_data"], imgsz=p["imgsz"])
