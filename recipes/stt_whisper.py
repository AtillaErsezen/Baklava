# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers>=4.45", "accelerate", "torch", "librosa", "soundfile", "ctranslate2"]
# ///
"""Fine-tune Whisper speech recognition on your recordings with Hugging Face Transformers, and
export it for faster-whisper.

Repo: https://github.com/huggingface/transformers (method: https://huggingface.co/blog/fine-tune-whisper)
Data: audio clips with transcripts: a folder with metadata.csv ("file|text" per line), a table
with audio and text columns, or an hf: audio dataset.
Score: word error rate on held-out clips (10%, at most 200; lower is better).
Output: outputs/model (Transformers) and outputs/faster-whisper (CTranslate2, for faster-whisper and WhisperX).
Benchmark (bench): word error rate on the Open ASR Leaderboard's English test sets, against the base model.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "stt",
    "title": "Speech-to-text fine-tuning (Whisper)",
    "repo": "https://github.com/huggingface/transformers",
    "license": "Apache-2.0 code, MIT Whisper weights",
    "gpu": "T4",
    "keys": [],
    "params": {"base_model": "openai/whisper-small", "language": None, "epochs": 3, "max_steps": None,
               "learning_rate": 1e-5, "batch_size": 16, "warmup_steps": 50, "ct2": True, "columns": None},
    "candidates": [{"base_model": "openai/whisper-base"}, {"base_model": "openai/whisper-small"}],
}


def main(p):
    import librosa
    import torch
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                              WhisperProcessor)

    train, test = split_rows(audio_rows(p))
    proc = WhisperProcessor.from_pretrained(p["base_model"], language=p["language"], task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(p["base_model"])
    model.generation_config.language, model.generation_config.task = p["language"], "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False  # needed with gradient checkpointing

    def features(paths):
        return proc.feature_extractor([librosa.load(a, sr=16000)[0] for a in paths], sampling_rate=16000,
                                      return_tensors="pt").input_features

    def collate(batch):
        labels = proc.tokenizer([t for _, t in batch], return_tensors="pt", padding=True, truncation=True, max_length=448)
        ids = labels["input_ids"].masked_fill(labels["attention_mask"] == 0, -100)
        if (ids[:, 0] == model.config.decoder_start_token_id).all():
            ids = ids[:, 1:]  # the model adds the start token itself
        return {"input_features": features([a for a, _ in batch]), "labels": ids}

    cuda, out = torch.cuda.is_available(), outdir(p)
    args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(out, "checkpoints"), per_device_train_batch_size=p["batch_size"],
        learning_rate=p["learning_rate"], warmup_steps=p["warmup_steps"], num_train_epochs=p["epochs"],
        max_steps=p["max_steps"] or -1, gradient_checkpointing=True, fp16=cuda and not bf16_ok(),
        bf16=cuda and bf16_ok(), logging_steps=25, save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=SEED)
    Seq2SeqTrainer(model=model, args=args, train_dataset=train, data_collator=collate).train()

    model.eval()
    model.config.use_cache = True
    device = "cuda" if cuda else "cpu"
    model.to(device)
    preds = []
    for i in range(0, len(test), p["batch_size"]):
        chunk = test[i:i + p["batch_size"]]
        with torch.no_grad():
            ids = model.generate(input_features=features([a for a, _ in chunk]).to(device, model.dtype), max_new_tokens=225)
        preds += proc.batch_decode(ids, skip_special_tokens=True)
    score = wer(preds, [t for _, t in test])
    with open(os.path.join(out, "test_transcripts.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"audio": a, "reference": t, "prediction": pr}, ensure_ascii=False) + "\n"
                     for (a, t), pr in zip(test, preds))

    model_dir = os.path.join(out, "model")
    model.save_pretrained(model_dir)
    proc.save_pretrained(model_dir)
    ct2 = None
    if p["ct2"]:
        try:
            run([tool("ct2-transformers-converter"), "--model", model_dir, "--output_dir", os.path.join(out, "faster-whisper"),
                 "--quantization", "float16", "--copy_files", "tokenizer.json", "preprocessor_config.json"])
            ct2 = os.path.join(out, "faster-whisper")
        except (OSError, subprocess.CalledProcessError) as e:
            log(f"faster-whisper export failed: {e}")
    finish(p, score, "wer", higher_is_better=False, model=model_dir, base_model=p["base_model"], train_clips=len(train),
           test_clips=len(test), faster_whisper=ct2)
