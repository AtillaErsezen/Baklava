# AI Factory

One place to train models with the open-source tools and hosted APIs that already do it well: tables, clustering,
image classification and detection, LLM fine-tuning and training from scratch, vision-language models, decision
models, image and video LoRAs, voices and speech recognition. It does not reimplement them; each recipe wraps one.
Run jobs on this machine, or export them as a script, a notebook (Colab, Kaggle) or a cloud job (SkyPilot, Modal,
Hugging Face Jobs). See [AI Factory](#ai-factory-one-access-point) below.

The tabular tool that started the project is still here and described first: give it a table and a target column,
and it finds the best model on your own machine, with a statistical comparison of the finalists.

What a tabular run does:

1. Holds back 20% of the rows as a hidden test set.
2. Profiles the data and drops leaky, id-like and constant columns.
3. Cross-validates a fixed portfolio of 15 configs: logistic/ridge regression, random forest, LightGBM, XGBoost, MLP.
4. The agent tunes the best families for up to two more rounds (hyperparameters, preprocessing, class weights).
5. Re-tests the top 3 with repeated CV and a significance test, then scores them once on the hidden set.
6. Fits the recommended model on all rows and saves it with a report.

## Run

```bash
uv sync
uv run make_demo_data.py   # optional: writes data/churn.csv and data/houses.csv
```

In the browser:

```bash
uv run ui.py
```

Then open http://127.0.0.1:8000, add your table, pick the column to predict and start the run. The page shows
every model as it finishes, the final three, and a download button for the winner.

From the terminal, with a local LLM ([Ollama](https://ollama.com), or any OpenAI-compatible server):

```bash
ollama pull qwen3:4b-instruct
OLLAMA_CONTEXT_LENGTH=16384 ollama serve   # skip if Ollama already runs as a service with a large enough context
uv run agent.py data/churn.csv --target Churn --goal "catch churners early; a missed churner costs more than a false alarm"
```

Choosing a model:

- It must support tool calling and should not be a "thinking" model. Thinking variants (plain `qwen3`, for example)
  spend hundreds of tokens before every step.
- The agent's prompt, the data profile and the leaderboards need about 8k tokens of context. Ollama's default can be
  smaller, and then the model silently forgets its instructions.
- Speed depends on your hardware. Without a GPU a 4B model manages a few tokens per second, so a run takes tens of
  minutes; on a thin laptop it can be slower still. `--no-llm` finishes in about a minute.

Without an LLM (fixed portfolio only: no tuning rounds, no written narrative):

```bash
uv run agent.py data/houses.csv --target SalePrice --no-llm
```

| Option | Meaning |
|---|---|
| `data` | CSV or Parquet file |
| `--target` | column to predict |
| `--task` | `classification` or `regression`; guessed if omitted |
| `--goal` | free text: what the model is for, constraints, which errors matter |
| `--no-llm` | skip the LLM |

| Env var | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` |
| `AGENT_MODEL` | `qwen3:4b-instruct` |
| `LLM_API_KEY` | not needed for local servers |

## Output

Everything lands in `runs/`:

- `<run_id>_model.joblib`: the winning model
- `<run_id>_report.md`: the report with the finalist table
- `<run_id>_results.json`, `<run_id>_events.jsonl`: every score and step

Use the model on new rows:

```bash
uv run predict.py runs/<run_id>_model.joblib new.csv predictions.csv
```

## AI Factory: one access point

`factory.py` is a hub over existing projects. Each file in `recipes/` wraps one of them, and the factory turns a recipe
plus your data into a single self-contained Python job (its dependencies are declared at the top, so `uv run job.py`
works anywhere). Run several candidates in parallel, and the one with the best score on held-out data wins.

> Status: the FLAML and scikit-learn recipes have been run end to end. Every other recipe renders into a job that
> compiles, and its integration follows the tool's current docs and API, but none has been run yet: they need an
> NVIDIA GPU or a paid API key. Expect fixes on the first real run of each.

```bash
uv run factory.py list                       # every recipe, by task
uv run factory.py show llm_unsloth           # what it wraps, its data format and parameters
uv run factory.py run tabular_flaml --data data/churn.csv --set target=Churn --set 'drop=["customer_id"]'
uv run factory.py run stt_whisper --data hf:org/speech --sweep base_model=openai/whisper-base,openai/whisper-small --target kaggle
uv run factory.py auto --data photos/ --goal "my dog's look for video clips" --no-llm --target modal
uv run factory.py compare runs/<run_id>     # leaderboard once cloud outputs are copied back
```

`auto` lets the crafter agent (the local LLM, as in the tabular tool) pick the task, recipes and candidates from the
data and the goal; with `--no-llm` it uses each task's default candidates. It never picks a paid hosted recipe
unless you pass `--allow-paid`; `run` with a hosted recipe is your consent to its charges.

### Recipes

| Task | Recipe | Wraps | Runs on | Score on held-out data |
|---|---|---|---|---|
| tables | `tabular_flaml` | [FLAML](https://github.com/microsoft/FLAML) | CPU | accuracy or R² |
| tables | `tabular_autogluon` | [AutoGluon](https://github.com/autogluon/autogluon) | CPU (GPU optional) | accuracy or R² |
| clustering | `cluster_sklearn` | [scikit-learn](https://github.com/scikit-learn/scikit-learn) | CPU | silhouette |
| images: classify, detect | `vision_yolo` | [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (AGPL-3.0) | GPU | top-1 accuracy or mAP50-95 |
| LLM fine-tuning | `llm_unsloth` | [Unsloth](https://github.com/unslothai/unsloth), GGUF for Ollama | GPU | answer F1 |
| LLM fine-tuning, SFT or DPO | `llm_llamafactory` | [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | GPU | answer F1 |
| LLM fine-tuning, hosted | `llm_together` | [Together AI](https://docs.together.ai/docs/fine-tuning-quickstart) (`TOGETHER_API_KEY`) | their GPUs | their validation loss |
| LLM from scratch | `llm_pretrain_litgpt` | [LitGPT](https://github.com/Lightning-AI/litgpt) | GPU | validation loss |
| vision-language | `vlm_unsloth` | [Unsloth](https://github.com/unslothai/unsloth) | GPU | answer F1 |
| decision models (Jev-style) | `decision_kev` | [Kev](https://github.com/jaredpalmer/kev) | GPU | Kev's benchmark objective |
| image LoRA | `diffusion_aitoolkit` | [AI Toolkit](https://github.com/ostris/ai-toolkit): Chroma, FLUX, Qwen-Image, SD 3.5 | GPU (24 GB) | none: samples |
| video LoRA | `diffusion_aitoolkit` | [AI Toolkit](https://github.com/ostris/ai-toolkit): Wan 2.1 / 2.2 (look and style, not motion) | GPU (24 GB) | none: samples |
| image LoRA, hosted | `image_fal`, `image_replicate` | [fal](https://fal.ai/models/fal-ai/flux-lora-fast-training) (`FAL_KEY`), [Replicate](https://replicate.com/replicate/fast-flux-trainer) (`REPLICATE_API_TOKEN`) | their GPUs | none |
| text-to-speech | `tts_f5` | [F5-TTS](https://github.com/SWivid/F5-TTS) (weights CC-BY-NC) | GPU | Whisper WER of its speech |
| text-to-speech | `tts_piper` | [Piper](https://github.com/OHF-Voice/piper1-gpl) (GPL-3.0), voices that run on a CPU | GPU to train | Whisper WER of its speech |
| voice cloning, hosted | `tts_elevenlabs` | [ElevenLabs](https://elevenlabs.io/docs/eleven-api/guides/how-to/voices/instant-voice-cloning) (`ELEVENLABS_API_KEY`) | their servers | none |
| speech-to-text | `stt_whisper` | [Whisper](https://huggingface.co/blog/fine-tune-whisper) via Transformers, exported for faster-whisper | GPU | word error rate |

Licences differ: check the recipe's line in `factory.py list` and the base model's licence before commercial use.
OpenAI's fine-tuning is not here: it stopped taking new jobs on 15 December 2026. Hugging Face AutoTrain is
unmaintained, so the recipes call LLaMA-Factory, Unsloth and Transformers directly.

### Data

`--data` takes a file (csv, tsv, parquet, json, jsonl, xlsx, txt), a folder, an archive (zip, tar), `hf:org/name[:config[:split]]`,
`kaggle:owner/dataset`, `openml:<id or name>` or an http(s) URL. `show <recipe>` describes the layout each recipe wants
(for example images with same-name `.txt` captions, or `metadata.csv` with `file|text` lines for speech).
Common column names are recognised; map others with `--set columns='{"prompt": "question", "response": "answer"}'`.

### Where it runs

| `--target` | Writes | Then |
|---|---|---|
| `local` (default) | `runs/<id>/<candidate>/job.py` and runs them, one per GPU | leaderboard and winner printed; model in `<candidate>/outputs` |
| `script` | the jobs only | `uv run job.py`, or install the listed dependencies and `python job.py` |
| `notebook` | `notebook.ipynb` (small data embedded) | open in Jupyter or upload to Colab |
| `kaggle` | the notebook and `kernel-metadata.json` (GPU T4 x2) | `kaggle kernels push -p runs/<id>` |
| `skypilot` | a `task.yaml` per candidate and `launch.sh` | runs on AWS, GCP, Azure, Kubernetes, RunPod, Lambda, Vast and more |
| `modal` | a `modal_job.py` per candidate and `launch.sh` | outputs in the Modal volume `ai-factory` |
| `hf-jobs` | `launch.sh` with `hf jobs uv run` commands | needs `--push-to-hub user/repo`; outputs go there |

`--launch` starts the exported jobs right away (this can cost money). Local runs refuse GPU recipes on a machine
without a GPU unless you pass `--force`. API keys are read from the environment (or notebook secrets) when a job
runs and are never written into the generated files.

### Benchmark, ship and report

Add `--bench` to train, then benchmark each trained model on its task's public benchmark, right after
training and on the same machine (so it works on Kaggle and cloud GPUs too). Add `--ship` to publish the winner.

```bash
uv run factory.py run llm_unsloth --data chats.jsonl --bench quick --ship hf:me/my-model --ship ollama:me/my-model
uv run factory.py bench --model Qwen/Qwen3-1.7B --task llm --suite math --target kaggle   # any model, any target
uv run factory.py bench --run runs/<run_id>                    # a finished run's winner, afterwards
uv run factory.py ship runs/<run_id> --to github:me/models --dry-run
uv run factory.py report runs/<run_id> --copy                  # REPORT.md, report.html, clipboard
```

| Task | Benchmark | Compared with |
|---|---|---|
| LLM | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness): `quick` (ARC-Easy, HellaSwag, WinoGrande), `knowledge` (MMLU), `math` (GSM8K), `instruct` (IFEval), `leaderboard` (Open LLM Leaderboard v2), or any of its task names | the base model |
| LLM from scratch | LitGPT evaluate (the same harness) | none |
| vision-language | [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) (MME by default) | the base model |
| speech-to-text | WER on the [Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard) test sets (LibriSpeech, TED-LIUM, VoxPopuli) | the base model |
| voices | the 20 Harvard sentences, scored like [Seed-TTS-eval](https://github.com/BytedanceSpeech/seed-tts-eval) (Whisper WER, WavLM speaker similarity) plus [UTMOS](https://github.com/tarepan/SpeechMOS) naturalness | your real recordings |
| image and video LoRA | [DreamBooth](https://github.com/google/dreambooth)'s 25 evaluation prompts scored with DINO, CLIP-I and CLIP-T; videos also get [VBench](https://github.com/Vchitect/VBench)'s frame consistency | the same prompts before training |
| image classification, detection | [Ultralytics benchmark mode](https://docs.ultralytics.com/modes/benchmark/): accuracy and speed after export | none |
| decision models | [Kev](https://github.com/jaredpalmer/kev)'s public transfer suite | the starting checkpoint |
| tables, clustering | (no public benchmark fits your own data) a constant guess and a linear model; Davies-Bouldin and Calinski-Harabasz | the baselines |

Shipping (private unless `--public`):

| Destination | What happens |
|---|---|
| `hf:<user>/<repo>` | uploads the model with a model card: held-out score, benchmark table (also as `model-index` metadata, which the Hub shows on the model page), usage, settings. GGUF models then run with `ollama run hf.co/<user>/<repo>` |
| `github:<owner>/<repo>` | a GitHub release (via `gh`) with the model zipped, `result.json`, and the report as release notes (files up to 2 GiB) |
| `ollama:<name>` | `ollama create` from the GGUF export; `ollama push` when the name is `<user>/<model>` |

Jobs on remote targets can push to the Hub themselves with `--push-to-hub`; GitHub and Ollama shipping runs here
once the outputs are back (`compare`, then `ship`).

Every run folder keeps a journal of what was done (train, launch, compare, bench, ship, with the exact commands)
and a report built from it: `REPORT.md`, and `report.html` with **Copy Markdown** and **Download .md** buttons.
The tabular web UI has **Copy report** and **Download report** buttons under the recommended model.

> Status: the benchmark step, the report and dry-run shipping are tested with real local runs. The GPU benchmarks
> (lm-eval, lmms-eval, ASR, voices, DreamBench, Ultralytics, Kev) and real uploads have not been run yet.

### Adding a tool

Copy a file in `recipes/`, change its `RECIPE` (task, title, repo, licence, GPU, keys, params, default candidates),
its dependency header and its `main(p)`: load the data with the helpers in `recipes/_common.py`, call the tool, and
end with `finish(p, score, metric)`. `factory.py list` picks it up; the tests check that it renders and compiles.

## Tests

```bash
uv run test_ml_factory.py
```
