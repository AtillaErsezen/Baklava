# /// script
# requires-python = ">=3.10"
# dependencies = ["elevenlabs>=2"]
# ///
"""Clone a voice instantly with ElevenLabs' API (no training on your side) and render a sample.

Repo: https://elevenlabs.io/docs/eleven-api/guides/how-to/voices/instant-voice-cloning (SDK: https://github.com/elevenlabs/elevenlabs-python)
Data: a few minutes of one speaker: audio files (a folder, an archive, metadata.csv or an hf:
dataset); transcripts are not needed.
Score: none. Output: the voice ID (in outputs/result.json) and outputs/sample.mp3. The voice lives
in your ElevenLabs account and cannot be downloaded.
Only clone a voice whose speaker has agreed to it. Needs ELEVENLABS_API_KEY; usage is billed.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "tts",
    "title": "Hosted instant voice cloning (ElevenLabs)",
    "repo": "https://elevenlabs.io/docs/eleven-api/guides/how-to/voices/instant-voice-cloning",
    "license": "ElevenLabs terms of service",
    "gpu": None,
    "keys": ["ELEVENLABS_API_KEY"],
    "hosted": True,
    "params": {"voice_name": "AI Factory voice", "max_files": 25, "remove_background_noise": False,
               "sample_text": "Hello! This is my cloned voice.", "tts_model": "eleven_multilingual_v2", "columns": None},
    "candidates": [{}],
}


def main(p):
    from elevenlabs.client import ElevenLabs

    client = ElevenLabs(api_key=secret("ELEVENLABS_API_KEY"))
    try:
        clips = [a for a, _ in audio_rows(p)]
    except SystemExit:  # no transcripts: any audio files will do
        root = fetch(p["data"])
        clips = sorted(f for f in glob.glob(os.path.join(root, "**", "*"), recursive=True) if f.lower().endswith(AUDIO))
    if not clips:
        raise SystemExit("No audio files found.")
    handles = [open(f, "rb") for f in clips[: p["max_files"]]]
    try:
        voice = client.voices.ivc.create(name=p["voice_name"], files=handles,
                                         remove_background_noise=p["remove_background_noise"])
    finally:
        for h in handles:
            h.close()
    sample = os.path.join(outdir(p), "sample.mp3")
    with open(sample, "wb") as f:
        for chunk in client.text_to_speech.convert(voice_id=voice.voice_id, text=p["sample_text"], model_id=p["tts_model"]):
            f.write(chunk)
    finish(p, None, None, voice_id=voice.voice_id, clips=len(handles), sample=sample)
