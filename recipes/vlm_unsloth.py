# /// script
# requires-python = ">=3.10"
# dependencies = ["unsloth", "pillow"]
# ///
"""Fine-tune a vision-language model (image + question in, text out) with Unsloth.

Repo: https://github.com/unslothai/unsloth
Data: rows with an image (path relative to the data file, URL, or an hf: image column), a prompt
and a response column.
Score: word-overlap F1 of the model's answers on held-out rows (10%, at most 200).
Output: outputs/lora (adapter) and outputs/merged (16-bit model for transformers or vLLM).
Benchmark (bench): lmms-eval (MME by default), this model against its base model.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "vlm",
    "title": "Vision-language fine-tuning (Unsloth)",
    "repo": "https://github.com/unslothai/unsloth",
    "license": "Apache-2.0",
    "gpu": "T4",
    "keys": [],
    "params": {"base_model": "unsloth/Qwen3-VL-2B-Instruct", "load_in_4bit": True, "lora_r": 16, "epochs": 1,
               "max_steps": None, "learning_rate": 2e-4, "batch_size": 2, "grad_accum": 4, "columns": None,
               "eval_rows": 50, "max_new_tokens": 256},
    "candidates": [{}],
}


def main(p):
    from unsloth import FastVisionModel  # before transformers and trl, so Unsloth can patch them
    from trl import SFTConfig, SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    cols, base = p.get("columns") or {}, data_dir(p)
    rows = [{"image": pick(r, "image", cols), "prompt": pick(r, "prompt", cols), "response": pick(r, "response", cols)}
            for r in records(p)]
    rows = [r for r in rows if None not in r.values()]
    if not rows:
        raise SystemExit("No usable rows: need image, prompt and response columns.")
    train, test = split_rows(rows)

    def conversation(row):
        return {"messages": [
            {"role": "user", "content": [{"type": "image", "image": load_image(row["image"], base)},
                                         {"type": "text", "text": str(row["prompt"])}]},
            {"role": "assistant", "content": [{"type": "text", "text": str(row["response"])}]}]}

    model, tokenizer = FastVisionModel.from_pretrained(p["base_model"], load_in_4bit=p["load_in_4bit"],
                                                       use_gradient_checkpointing="unsloth")
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers=True, finetune_language_layers=True,
                                           finetune_attention_modules=True, finetune_mlp_modules=True,
                                           r=p["lora_r"], lora_alpha=p["lora_r"], lora_dropout=0, bias="none",
                                           random_state=3407)
    FastVisionModel.for_training(model)
    out = outdir(p)
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, data_collator=UnslothVisionDataCollator(model, tokenizer),
                         train_dataset=[conversation(r) for r in train], args=SFTConfig(
                             per_device_train_batch_size=p["batch_size"], gradient_accumulation_steps=p["grad_accum"],
                             num_train_epochs=p["epochs"], max_steps=p["max_steps"] or -1,
                             learning_rate=p["learning_rate"], warmup_steps=5, logging_steps=10, optim="adamw_8bit",
                             seed=3407, output_dir=os.path.join(out, "checkpoints"), report_to="none",
                             remove_unused_columns=False, dataset_text_field="",
                             dataset_kwargs={"skip_prepare_dataset": True}))
    trainer.train()

    FastVisionModel.for_inference(model)
    f1 = []
    for row in test[: p["eval_rows"]]:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": str(row["prompt"])}]}]
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        enc = tokenizer(load_image(row["image"], base), text, add_special_tokens=False, return_tensors="pt").to(model.device)
        gen = model.generate(**enc, max_new_tokens=p["max_new_tokens"], do_sample=False)
        answer = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        f1.append(token_f1(answer, row["response"]))
    model.save_pretrained(os.path.join(out, "lora"))
    tokenizer.save_pretrained(os.path.join(out, "lora"))
    model.save_pretrained_merged(os.path.join(out, "merged"), tokenizer, save_method="merged_16bit")
    finish(p, sum(f1) / len(f1), "token_f1", model=os.path.join(out, "merged"), base_model=p["base_model"],
           train_rows=len(train), test_rows=len(f1))
