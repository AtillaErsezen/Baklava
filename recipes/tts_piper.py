# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub"]
# ///
"""Make a fast, CPU-friendly Piper voice by fine-tuning a Piper checkpoint on recordings of one
speaker. Piper voices run in real time on a laptop or a Raspberry Pi.

Repo: https://github.com/OHF-Voice/piper1-gpl (the maintained home of rhasspy/piper, archived in October 2025)
Data: one speaker's audio clips with transcripts (same sources as tts_f5).
Score: word error rate of Whisper's transcripts of held-out sentences spoken by the new voice (lower is better).
Output: outputs/<name>.onnx and outputs/<name>.onnx.json. Speak with:
`python -m piper_tts -m outputs/<name>.onnx -f out.wav -- "Hello"` (pip install piper-tts).
Benchmark (bench): the new voice speaks the 20 Harvard sentences; scored for intelligibility,
naturalness (UTMOS) and speaker similarity (WavLM), against real recordings.
License: GPL-3.0 code; the base checkpoint has its own licence (MODEL_CARD on rhasspy/piper-checkpoints).
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "tts",
    "title": "Fast local voices (Piper)",
    "repo": "https://github.com/OHF-Voice/piper1-gpl",
    "license": "GPL-3.0",
    "gpu": "T4",
    "keys": [],
    "params": {"base_ckpt": "en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt", "espeak_voice": "en-us",
               "sample_rate": 22050, "max_epochs": 1000, "batch_size": 16, "test_clips": 10,
               "asr_model": "openai/whisper-small", "columns": None},
    "candidates": [{}],
}


def main(p):
    hub = need("huggingface_hub")
    train, test = split_rows(audio_rows(p), max_test=p["test_clips"])
    out = outdir(p)
    repo = clone("https://github.com/OHF-Voice/piper1-gpl")
    pip("-e", f"{repo}[train]")
    run(["bash", "build_monotonic_align.sh"], cwd=repo)
    name = re.sub(r"\W", "_", p.get("name") or "voice")
    audio_dir = os.path.join(out, "voice", "wavs")
    os.makedirs(audio_dir, exist_ok=True)
    lines = []
    for i, (audio, text) in enumerate(train):
        clip = f"utt{i:05d}{os.path.splitext(audio)[1]}"
        shutil.copy(audio, os.path.join(audio_dir, clip))
        lines.append(f"{clip}|{text.replace('|', ' ')}\n")
    csv_path = os.path.join(out, "voice", "metadata.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    base = hub.hf_hub_download("rhasspy/piper-checkpoints", p["base_ckpt"], repo_type="dataset")
    config = os.path.join(out, f"{name}.onnx.json")
    run([sys.executable, "-m", "piper_tts.train", "fit", "--data.voice_name", name, "--data.csv_path", csv_path,
         "--data.audio_dir", audio_dir, "--model.sample_rate", p["sample_rate"], "--data.espeak_voice", p["espeak_voice"],
         "--data.cache_dir", os.path.join(out, "cache"), "--data.config_path", config,
         "--data.batch_size", p["batch_size"], "--model.warmstart_ckpt", base, "--trainer.max_epochs", p["max_epochs"],
         "--trainer.default_root_dir", os.path.join(out, "train")])
    ckpts = glob.glob(os.path.join(out, "train", "**", "*.ckpt"), recursive=True)
    if not ckpts:
        raise SystemExit("Training wrote no checkpoint.")
    onnx = os.path.join(out, f"{name}.onnx")
    run([sys.executable, "-m", "piper_tts.train.export_onnx", "--checkpoint", max(ckpts, key=os.path.getmtime),
         "--output-file", onnx])

    held_out = [(t, os.path.join(out, "samples", f"{i:03d}.wav")) for i, (_, t) in enumerate(test)]
    harvard = [(t, os.path.join(out, "bench", "harvard", f"{i:02d}.wav")) for i, t in enumerate(HARVARD)] if p.get("bench") else []
    for text, wav in held_out + harvard:
        os.makedirs(os.path.dirname(wav), exist_ok=True)
        try:
            run([sys.executable, "-m", "piper_tts", "-m", onnx, "-f", wav, "--", text])
        except subprocess.CalledProcessError as e:
            log(f"Could not speak {text!r}: {e}")
    score = asr_wer([w for _, w in held_out], [t for t, _ in held_out], p["asr_model"])
    reference = shutil.copy(train[0][0], os.path.join(out, "reference" + os.path.splitext(train[0][0])[1]))
    finish(p, score, "wer", higher_is_better=False, model=onnx, config=config, reference=reference,
           train_clips=len(train), test_clips=len(test), real_samples=[a for a, _ in test],
           bench_samples=[{"text": t, "wav": w} for t, w in harvard])
