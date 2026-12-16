# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml"]
# ///
"""Fine-tune an open LLM with LLaMA-Factory: 100+ model families, LoRA SFT or DPO on one or many
GPUs, configured from LLaMA-Factory's own example configs.

Repo: https://github.com/hiyouga/LLaMA-Factory
Data: chat rows (messages, conversations, or prompt and response columns). Rows with prompt,
chosen and rejected columns train DPO instead of SFT.
Score: word-overlap F1 of the merged model's answers to held-out prompts (against "chosen" for DPO).
Output: outputs/merged (Hugging Face model; LLaMA-Factory writes an Ollama Modelfile into it),
outputs/lora, and outputs/merged/model.gguf when gguf is set (q8_0, f16 or bf16).
Benchmark (bench): EleutherAI lm-evaluation-harness, this model against its base model.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "llm",
    "title": "LLM fine-tuning, SFT or DPO (LLaMA-Factory)",
    "repo": "https://github.com/hiyouga/LLaMA-Factory",
    "license": "Apache-2.0",
    "gpu": "L4",
    "keys": [],
    "params": {"base_model": "Qwen/Qwen3-1.7B", "template": "qwen3_nothink", "lora_rank": 8, "epochs": 3,
               "learning_rate": 1e-4, "cutoff_len": 2048, "batch_size": 1, "grad_accum": 8, "system": None,
               "columns": None, "gguf": None, "eval_rows": 100, "max_new_tokens": 256},
    "candidates": [{"base_model": "Qwen/Qwen3-1.7B"}, {"base_model": "Qwen/Qwen3-4B-Instruct-2507"}],
}


def main(p):
    import yaml

    repo = clone("https://github.com/hiyouga/LLaMA-Factory")
    pip("-e", repo)
    cli, out, cols = tool("llamafactory-cli"), outdir(p), p.get("columns") or {}
    data = os.path.join(out, "data")
    os.makedirs(data, exist_ok=True)
    rows = records(p)
    dpo = bool(rows) and pick(rows[0], "chosen") is not None and pick(rows[0], "rejected") is not None
    if dpo:
        items = [{"prompt": str(pick(r, "prompt", cols)), "chosen": str(pick(r, "chosen")), "rejected": str(pick(r, "rejected"))}
                 for r in rows if pick(r, "prompt", cols) is not None]
        train, test = split_rows(items)
        info = {"file_name": "train.json", "ranking": True,
                "columns": {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"}}
        cases = [([{"role": "user", "content": r["prompt"]}], r["chosen"]) for r in test]
        example = "qwen3_lora_dpo.yaml"
    else:
        train, test = split_rows(chat_rows(p))
        info = {"file_name": "train.json", "formatting": "sharegpt", "columns": {"messages": "messages"},
                "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                         "assistant_tag": "assistant", "system_tag": "system"}}
        cases = [(r["messages"][:-1], r["messages"][-1]["content"]) for r in test]
        example = "qwen3_lora_sft.yaml"
    with open(os.path.join(data, "train.json"), "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False)
    with open(os.path.join(data, "dataset_info.json"), "w") as f:
        json.dump({"factory": info}, f, indent=2)

    with open(os.path.join(repo, "examples", "train_lora", example)) as f:
        cfg = yaml.safe_load(f)
    for key in ("max_samples", "eval_dataset", "val_size"):
        cfg.pop(key, None)
    cfg.update(model_name_or_path=p["base_model"], template=p["template"], trust_remote_code=True, dataset="factory",
               dataset_dir=data, output_dir=os.path.join(out, "lora"), overwrite_output_dir=True, report_to="none",
               lora_rank=p["lora_rank"], num_train_epochs=float(p["epochs"]), learning_rate=p["learning_rate"],
               cutoff_len=p["cutoff_len"], per_device_train_batch_size=p["batch_size"],
               gradient_accumulation_steps=p["grad_accum"])
    if not bf16_ok():
        cfg.update(bf16=False, fp16=True)
    with open(os.path.join(out, "train.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    run([cli, "train", os.path.join(out, "train.yaml")])

    with open(os.path.join(repo, "examples", "merge_lora", "qwen3_lora_sft.yaml")) as f:
        merge = yaml.safe_load(f)
    merged = os.path.join(out, "merged")
    merge.update(model_name_or_path=p["base_model"], adapter_name_or_path=os.path.join(out, "lora"),
                 template=p["template"], trust_remote_code=True, export_dir=merged)
    with open(os.path.join(out, "merge.yaml"), "w") as f:
        yaml.safe_dump(merge, f)
    run([cli, "export", os.path.join(out, "merge.yaml")])

    transformers = need("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(merged)
    model = transformers.AutoModelForCausalLM.from_pretrained(merged, torch_dtype="auto", device_map="auto")
    f1 = []
    for messages, reference in cases[: p["eval_rows"]]:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=p["max_new_tokens"], do_sample=False)
        f1.append(token_f1(tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True), reference))
    gguf = to_gguf(merged, p["gguf"]) if p["gguf"] else None
    finish(p, sum(f1) / len(f1), "token_f1", model=merged, base_model=p["base_model"], method="dpo" if dpo else "sft",
           train_rows=len(train), test_rows=len(f1), gguf=gguf)
