# /// script
# requires-python = ">=3.10"
# dependencies = ["together>=2", "zstandard"]
# ///
"""Fine-tune an open LLM on Together AI's GPUs through their API, then download the weights.

Repo: https://docs.together.ai/docs/fine-tuning-quickstart (SDK: https://github.com/togethercomputer/together-python)
Data: chat rows (messages, conversations, or prompt and response columns).
Score: none here; Together computes the validation loss of the held-out rows (see the job page).
Output: outputs/model (merged Hugging Face weights) and, when gguf is set, outputs/model/model.gguf
with a Modelfile for Ollama.
Cost: billed by Together per training token. Needs TOGETHER_API_KEY.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "llm",
    "title": "Hosted LLM fine-tuning (Together AI)",
    "repo": "https://docs.together.ai/docs/fine-tuning-quickstart",
    "license": "Weights keep the base model's licence",
    "gpu": None,
    "keys": ["TOGETHER_API_KEY"],
    "hosted": True,
    "params": {"base_model": "Qwen/Qwen3.5-9B", "epochs": 3, "learning_rate": 1e-5, "lora": True,
               "suffix": "ai-factory", "system": None, "columns": None, "download": True, "gguf": None,
               "poll_seconds": 30},
    "candidates": [{}],
}


def main(p):
    together = need("together")
    client = together.Together(api_key=secret("TOGETHER_API_KEY"))
    train, test = split_rows(chat_rows(p))
    out = outdir(p)
    ids = {}
    for name, rows in (("train", train), ("validation", test)):
        path = os.path.join(out, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        ids[name] = client.files.upload(file=path, purpose="fine-tune", check=True).id
        for _ in range(120):  # the server validates uploads before a job may use them
            status = str(getattr(client.files.retrieve(ids[name]), "processing_status", "") or "").lower()
            if not status or "complete" in status:
                break
            if "invalid" in status or "fail" in status:
                raise SystemExit(f"Together rejected {name}.jsonl: {status}")
            time.sleep(5)
    job = client.fine_tuning.create(training_file=ids["train"], validation_file=ids["validation"], n_evals=2,
                                    model=p["base_model"], n_epochs=p["epochs"], learning_rate=p["learning_rate"],
                                    lora=p["lora"], suffix=p["suffix"])
    log(f"Together job {job.id} started.")
    while True:
        info = client.fine_tuning.retrieve(job.id)
        status = str(info.status).lower()
        if any(s in status for s in ("completed", "error", "cancel", "fail")):
            break
        time.sleep(p["poll_seconds"])
    if "completed" not in status:
        raise SystemExit(f"Together job {job.id} ended as {status}.")
    model_dir = gguf = None
    if p["download"]:
        zstandard = need("zstandard")
        archive = os.path.join(out, "model.tar.zst")
        client.fine_tuning.content(ft_id=job.id, checkpoint="merged" if p["lora"] else "model_output_path") \
            .write_to_file(archive)
        model_dir = os.path.join(out, "model")
        with open(archive, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as reader, \
                tarfile.open(fileobj=reader, mode="r|") as t:
            t.extractall(model_dir, filter="data")
        os.remove(archive)
        gguf = to_gguf(model_dir, p["gguf"]) if p["gguf"] else None
    finish(p, None, None, job_id=job.id, output_name=getattr(info, "output_name", None), base_model=p["base_model"],
           model_dir=model_dir, gguf=gguf, train_rows=len(train))
