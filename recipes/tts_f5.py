# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Clone a voice by fine-tuning F5-TTS on recordings of it.

Repo: https://github.com/SWivid/F5-TTS
Data: one speaker's audio clips with transcripts: a folder with metadata.csv ("file|text" per
line), a table with audio and text columns, or an hf: audio dataset.
Score: word error rate of Whisper's transcripts of held-out sentences spoken by the new voice
(lower is better): it measures intelligibility, not likeness.
Output: outputs/model.* (checkpoint), outputs/vocab.txt, outputs/reference.wav, outputs/samples/.
Speak with: f5-tts_infer-cli --model F5TTS_v1_Base --ckpt_file <model> --vocab_file <vocab>
--ref_audio <reference.wav> --ref_text "<its transcript>" --gen_text "..."
License: code MIT; the pretrained F5-TTS weights are CC-BY-NC (non-commercial), and so is a fine-tune of them.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "tts",
    "title": "Voice cloning by fine-tuning (F5-TTS)",
    "repo": "https://github.com/SWivid/F5-TTS",
    "license": "MIT code, CC-BY-NC weights",
    "gpu": "L4",
    "keys": [],
    "params": {"epochs": 50, "learning_rate": 1e-5, "batch_size_per_gpu": 3200, "warmup_updates": 200,
               "save_per_updates": 1000, "test_clips": 10, "asr_model": "openai/whisper-small", "columns": None,
               "torch_index": "https://download.pytorch.org/whl/cu128"},
    "candidates": [{"learning_rate": 1e-5}, {"learning_rate": 5e-5}],
}


def main(p):
    train, test = split_rows(audio_rows(p), max_test=p["test_clips"])
    out = outdir(p)
    repo = clone("https://github.com/SWivid/F5-TTS")
    try:
        import torch  # noqa: F401  (keep a preinstalled torch)
    except ImportError:
        pip("torch", "torchaudio", "--index-url", p["torch_index"])
    pip("-e", repo)
    name = re.sub(r"\W", "_", p.get("name") or "voice")
    csv_path = os.path.join(out, "metadata.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("audio_file|text\n")
        f.writelines(f"{audio}|{text.replace('|', ' ')}\n" for audio, text in train)
    data = os.path.join(repo, "data", f"{name}_pinyin")
    run([sys.executable, os.path.join(repo, "src", "f5_tts", "train", "datasets", "prepare_csv_wavs.py"), csv_path, data])
    run([sys.executable, os.path.join(repo, "src", "f5_tts", "train", "finetune_cli.py"),
         "--exp_name", "F5TTS_v1_Base", "--dataset_name", name, "--finetune",
         "--learning_rate", p["learning_rate"], "--batch_size_per_gpu", p["batch_size_per_gpu"],
         "--batch_size_type", "frame", "--max_samples", "64", "--epochs", p["epochs"],
         "--num_warmup_updates", p["warmup_updates"], "--save_per_updates", p["save_per_updates"],
         "--last_per_updates", p["save_per_updates"], "--keep_last_n_checkpoints", "1"], cwd=repo)
    ckpts = [c for c in glob.glob(os.path.join(repo, "ckpts", name, "model_*")) if not os.path.basename(c).startswith("pretrained")]
    if not ckpts:
        raise SystemExit(f"No checkpoint in {os.path.join(repo, 'ckpts', name)}")
    ckpt = shutil.copy(max(ckpts, key=os.path.getmtime), os.path.join(out, "model" + os.path.splitext(ckpts[0])[1]))
    vocab = shutil.copy(os.path.join(data, "vocab.txt"), os.path.join(out, "vocab.txt"))
    ref_audio, ref_text = train[0]
    shutil.copy(ref_audio, os.path.join(out, "reference" + os.path.splitext(ref_audio)[1]))

    samples, wavs = os.path.join(out, "samples"), []
    for i, (_, text) in enumerate(test):
        wav = os.path.join(samples, f"{i:03d}.wav")
        try:
            run([tool("f5-tts_infer-cli"), "--model", "F5TTS_v1_Base", "--ckpt_file", ckpt, "--vocab_file", vocab,
                 "--ref_audio", ref_audio, "--ref_text", ref_text, "--gen_text", text,
                 "--output_dir", samples, "--output_file", os.path.basename(wav)])
        except subprocess.CalledProcessError as e:
            log(f"Sample {i} failed: {e}")
        wavs.append(wav)
    score = asr_wer(wavs, [t for _, t in test], p["asr_model"])
    finish(p, score, "wer", higher_is_better=False, checkpoint=ckpt, vocab=vocab, reference_text=ref_text,
           train_clips=len(train), test_clips=len(test))
