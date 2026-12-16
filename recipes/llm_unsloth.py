# /// script
# requires-python = ">=3.10"
# dependencies = ["unsloth"]
# ///
"""Fine-tune an open LLM with Unsloth: LoRA on one GPU, faster and lighter than plain Hugging Face
training, with a GGUF export for Ollama and llama.cpp.

Repo: https://github.com/unslothai/unsloth
Data: chat rows: a messages column (OpenAI format), a ShareGPT conversations column, or prompt and
response columns.
Score: word-overlap F1 of the model's answers to held-out prompts (10% of rows, at most 200).
Output: outputs/lora (adapter), outputs/merged (16-bit model), and a .gguf file with a Modelfile:
`ollama create my-model -f Modelfile` in the folder that holds them.
Benchmark (bench): EleutherAI lm-evaluation-harness, this model against its base model.
License: Apache-2.0 (the optional Unsloth Studio UI is AGPL-3.0); the model keeps its base licence.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "llm",
    "title": "LLM fine-tuning (Unsloth)",
    "repo": "https://github.com/unslothai/unsloth",
    "license": "Apache-2.0",
    "gpu": "T4",
    "keys": [],
    "params": {"base_model": "unsloth/Qwen3-1.7B", "max_seq_length": 2048, "load_in_4bit": True, "lora_r": 16,
               "epochs": 1, "max_steps": None, "learning_rate": 2e-4, "batch_size": 2, "grad_accum": 4,
               "system": None, "columns": None, "gguf": "q4_k_m", "eval_rows": 100, "max_new_tokens": 256},
    "candidates": [{"base_model": "unsloth/Qwen3-1.7B"}, {"base_model": "unsloth/Llama-3.2-1B-Instruct"}],
}


def main(p):
    from unsloth import FastLanguageModel  # before transformers and trl, so Unsloth can patch them
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    train, test = split_rows(chat_rows(p))
    model, tokenizer = FastLanguageModel.from_pretrained(model_name=p["base_model"], max_seq_length=p["max_seq_length"],
                                                         load_in_4bit=p["load_in_4bit"])
    model = FastLanguageModel.get_peft_model(
        model, r=p["lora_r"], lora_alpha=p["lora_r"], lora_dropout=0, bias="none", random_state=3407,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")

    def render(messages, prompt_only=False):  # enable_thinking only matters to Qwen3 templates
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=prompt_only,
                                             enable_thinking=False)

    bos = tokenizer.bos_token or ""
    data = Dataset.from_list([{"text": render(r["messages"]).removeprefix(bos)} for r in train])  # the trainer adds BOS
    out = outdir(p)
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=data, args=SFTConfig(
        dataset_text_field="text", per_device_train_batch_size=p["batch_size"],
        gradient_accumulation_steps=p["grad_accum"], num_train_epochs=p["epochs"], max_steps=p["max_steps"] or -1,
        learning_rate=p["learning_rate"], warmup_steps=5, logging_steps=10, optim="adamw_8bit",
        lr_scheduler_type="linear", seed=3407, output_dir=os.path.join(out, "checkpoints"), report_to="none"))
    trainer.train()

    FastLanguageModel.for_inference(model)
    f1 = []
    for row in test[: p["eval_rows"]]:
        enc = tokenizer(render(row["messages"][:-1], prompt_only=True), return_tensors="pt",
                        add_special_tokens=False).to(model.device)  # the template already has them
        gen = model.generate(**enc, max_new_tokens=p["max_new_tokens"], do_sample=False)
        answer = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        f1.append(token_f1(answer, row["messages"][-1]["content"]))
    score = sum(f1) / len(f1)

    model.save_pretrained(os.path.join(out, "lora"))
    tokenizer.save_pretrained(os.path.join(out, "lora"))
    model.save_pretrained_merged(os.path.join(out, "merged"), tokenizer, save_method="merged_16bit")
    gguf = None
    if p["gguf"]:
        try:
            model.save_pretrained_gguf(os.path.join(out, "gguf"), tokenizer, quantization_method=p["gguf"])
            files = sorted(glob.glob(os.path.join(out, "**", "*.gguf"), recursive=True), key=os.path.getmtime)
            gguf = files[-1] if files else None
            modelfile = os.path.join(os.path.dirname(gguf), "Modelfile") if gguf else None
            if gguf and not os.path.exists(modelfile):
                with open(modelfile, "w") as f:
                    f.write(f"FROM ./{os.path.basename(gguf)}\n")
        except Exception as e:  # llama.cpp has to build; the merged model is still complete without it
            log(f"GGUF export failed: {e}")
    finish(p, score, "token_f1", model=os.path.join(out, "merged"), base_model=p["base_model"], train_rows=len(train),
           test_rows=len(f1), gguf=gguf)
