"""Offline checks, no network: `uv run test_ml_factory.py`. Needs data/ (`uv run make_demo_data.py`).
The last check runs the full agent loop with --no-llm."""
import base64
import glob
import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

import agent
import stats
import train

churn = train.load_local("data/churn.csv")


def test_split():
    dev, hidden = agent.split_holdout(churn, "Churn", "classification")
    assert len(hidden) == 600 and len(dev) == 2400
    assert not set(dev.customer_id) & set(hidden.customer_id)
    assert abs((dev.Churn == "Yes").mean() - (hidden.Churn == "Yes").mean()) < 0.01

    t = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=100), "x": range(100), "y": [0, 1] * 50})
    col = agent.sorted_time_column(t, "y")
    dev, hidden = agent.split_holdout(t, "y", "classification", col)
    assert col == "when" and dev.when.max() < hidden.when.min() and len(hidden) == 20


def test_profile_flags():
    dev, _ = agent.split_holdout(churn, "Churn", "classification")
    flags = {c["name"]: c.get("flags", []) for c in agent.profile_data(dev, "Churn")["columns"]}
    assert "possible_leakage" in flags["refund_issued"] and "id_like" in flags["customer_id"]
    assert not flags["contract"] and not flags["monthly_charges"]

    rng = np.random.default_rng(0)
    y = rng.choice(["a", "b"], 1000)
    status = np.where(rng.random(1000) < 0.995, np.where(y == "a", "closed", "open"), "open")
    df = pd.DataFrame({"status": status, "noise": rng.choice(["p", "q", "r"], 1000), "y": y})
    flags = {c["name"]: c.get("flags", []) for c in agent.profile_data(df, "y")["columns"]}
    assert "possible_leakage" in flags["status"] and not flags["noise"]

    assert agent.cross_split_duplicates(churn, churn.head(5), "Churn") == 5


def test_stats():
    t, p = stats.nb_corrected_t([1, 2, 3, 4], [0, 0, 0, 0], 1.0)  # mean 2.5, var 5/3 → t = √3
    assert abs(t - 3 ** 0.5) < 1e-9 and 0.08 < p < 0.10
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    rng = np.random.default_rng(1)
    y = rng.normal(0, 5, 2000)
    out = stats.paired_bootstrap(y, {"a": y + rng.normal(0, 1, 2000), "b": y + rng.normal(0, 2, 2000)}, "rmse", "a",
                                 n_boot=500)
    lo, hi = out["b"]["diff_ci"]
    assert 0 < lo < 1 < hi, out["b"]  # true rmse diff ≈ 1, clearly above 0
    assert out["a"]["diff_ci"] == [0.0, 0.0]


def test_train_core():
    dev, hidden = agent.split_holdout(churn, "Churn", "classification")
    spec = {"name": "lr", "model": "logreg", "task": "classification", "target": "Churn", "cv": "kfold",
            "cv_folds": 2, "cv_repeats": 5, "drop_columns": ["customer_id", "refund_issued"]}
    r = train._train(dev, spec)
    assert r["ok"], r
    assert len(r["metrics"]["roc_auc"]["folds"]) == 10 and 0.6 < r["metrics"]["roc_auc"]["mean"] < 0.95
    h = train._predict_holdout(dev, hidden, spec)
    assert h["ok"] and len(h["y"]) == len(h["pred"]) == 600, h
    assert stats.score("roc_auc", h["y"], h["pred"]) > 0.6
    assert not train._train(dev, {**spec, "model": "nope"})["ok"]


def test_no_llm_loop():
    run = agent.FactoryRun("data/churn.csv", "Churn", no_llm=True)
    try:
        run.run()
        kinds = [e["kind"] for e in run.events]
        assert {"candidate", "leaderboard", "confirm", "hidden_test", "final_model", "report"} <= set(kinds), kinds
        assert set(run.specs["logreg_default"]["drop_columns"]) == {"customer_id", "refund_issued"}
        assert all(r["ok"] for r in run.results), [r.get("error") for r in run.results]
        tie = [f["name"] for f in run.finalists if f["tie_with_best"]]
        assert run.report["recommended"] in tie and "hidden" in run.finalists[0]
        assert "| model |" in run.report["markdown"]
        # a later round that leaves out drop_columns keeps the earlier drops (the leaky column stays out)
        out = run.tool_run_experiments({"rationale": "t", "task": "classification", "primary_metric": "roc_auc",
                                        "candidates": [{"name": "lr_again", "model": "logreg"}]})
        assert set(run.specs["lr_again"]["drop_columns"]) == {"customer_id", "refund_issued"}
        assert out["leaderboard"][0]["roc_auc"] < 0.95, out
        pred = train.predict(run.final["model_path"], churn.head(50).drop(columns="Churn"))
        assert len(pred) == 50 and set(pred) <= {"Yes", "No"}
    finally:
        for f in glob.glob(f"runs/{run.run_id}_*"):
            os.remove(f)


def test_script():
    import ast
    import subprocess
    import sys
    import tempfile

    spec = {"name": "lr", "model": "logreg", "task": "classification", "target": "Churn", "params": {"C": 0.5},
            "preprocessing": {"categorical": "ordinal"}, "drop_columns": ["customer_id", "refund_issued"]}
    with tempfile.TemporaryDirectory() as tmp:
        out = train.fit_final(churn, spec, f"{tmp}/m.joblib")
        with open(f"{tmp}/model.py", "w") as f:
            f.write(out["script"])
        data = os.path.abspath("data/churn.csv")
        subprocess.run([sys.executable, "model.py", data, data], cwd=tmp, check=True, capture_output=True)
        # the copied script, run on its own, predicts exactly what the saved model does
        assert pd.read_csv(f"{tmp}/predictions.csv")["prediction"].tolist() == train.predict(f"{tmp}/m.joblib", churn)

    # LLM-chosen names and params cannot inject code into the script
    evil = {**spec, "model": "lightgbm", "name": "x\nimport os", "params": {"a); import os  #": 1}}
    tree = ast.parse(train.script(evil, churn))
    assert "os" not in {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}


def test_ui_server():
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    import ui

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"

    def call(path, data=None, headers=None):
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers=headers or {})) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    ui.UPLOADS = "runs/_test_uploads"
    try:
        assert call("/events")[1] == {"events": [], "running": False, "error": None}
        assert call("/config", headers={"Host": "evil.example"})[0] == 403
        assert call("/stop", b"", {"Origin": "http://evil.example"})[0] == 403
        assert call("/upload", b"x", {"X-Filename": "notes.txt"})[0] == 400
        code, up = call("/upload", b"a,b,y\n1,2,0\n3,4,1\n", {"X-Filename": "../../tiny.csv"})
        assert code == 200 and up == {"file": "tiny.csv", "rows": 2, "columns": ["a", "b", "y"]}, up
        assert os.path.isfile("runs/_test_uploads/tiny.csv")  # path stripped, stays inside UPLOADS
        assert call("/run", json.dumps({"file": "missing.csv", "target": "y"}).encode())[0] == 400
    finally:
        srv.shutdown()
        for f in glob.glob("runs/_test_uploads/*"):
            os.remove(f)


def test_factory_registry():
    import factory

    registry = factory.recipes()
    assert len(registry) >= 15
    args = SimpleNamespace(data="data/churn.csv", push_to_hub=None, max_rows=None, allow_paid=True)
    for name, r in registry.items():
        assert set(r["tasks"]) <= set(factory.AUTO), name
        assert r["gpu"] in (None, *factory.GPUS) and r["title"] and r["repo"].startswith("http") and r["license"], name
        assert not r["hosted"] or r["keys"], f"{name}: a hosted recipe must name its API key"
        for cand in r["candidates"]:
            assert set(cand) <= set(r["params"]), f"{name}: candidate {cand} uses unknown params"
        for c in factory.plan(r["tasks"][-1], [(name, cand) for cand in r["candidates"]], args, registry):
            compile(factory.render(r, c["params"]), f"{name}.job.py", "exec")
    for task, names in factory.AUTO.items():
        assert all(task in registry[n]["tasks"] and not registry[n]["hosted"] for n in names), task
    try:
        factory.plan("llm", [("llm_together", {})], SimpleNamespace(**{**vars(args), "allow_paid": False}), registry)
        raise AssertionError("auto must not pick a paid recipe without --allow-paid")
    except ValueError:
        pass
    try:
        factory.make_params(registry["tabular_flaml"], "c1", "x.csv", "tabular", {"targett": "y"})
        raise AssertionError("a misspelt parameter must be refused")
    except SystemExit:
        pass


def test_factory_helpers():
    import tempfile
    import zipfile

    import factory

    c = factory.common

    assert c.token_f1("The cat sat.", "the cat sat") == 1.0 and c.token_f1("dog", "cat") == 0.0
    assert abs(c.token_f1("the cat", "the cat sat down") - 2 / 3) < 1e-9
    assert abs(c.wer(["the bat sat down"], ["the cat sat"]) - 2 / 3) < 1e-9  # 1 substitution + 1 insertion / 3
    rows = list(range(50))
    assert c.split_rows(rows) == c.split_rows(rows) and len(c.split_rows(rows)[1]) == 5
    ok = lambda name, score, metric="acc", hib=True: {"ok": True, "name": name, "score": score, "metric": metric,
                                                      "higher_is_better": hib}
    assert c.pick_winner([ok("a", 0.2), ok("b", 0.7), {"ok": False}])["name"] == "b"
    assert c.pick_winner([ok("a", 0.3, "wer", False), ok("b", 0.1, "wer", False)])["name"] == "b"
    assert c.pick_winner([ok("a", 0.3, "wer"), ok("b", 0.9, "accuracy")]) is None  # not comparable
    assert c.pick_winner([{**ok("a", None)}]) is None

    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, "data.zip")
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("../escape.txt", "x")
            z.writestr("inner/a.txt", "y")
        folder = c.extract(archive)
        assert not os.path.exists(os.path.join(tmp, "escape.txt"))  # nothing written outside the archive's folder
        assert os.path.commonpath([folder, tmp]) == tmp

        voice = os.path.join(tmp, "voice")
        os.makedirs(os.path.join(voice, "wavs"))
        for n in ("a", "b"):
            open(os.path.join(voice, "wavs", f"{n}.wav"), "wb").close()
        with open(os.path.join(voice, "metadata.csv"), "w") as f:
            f.write("a|hello there|Hello there.\nb|second line\nmissing|no audio\n")
        pairs = c.audio_rows({"data": voice})
        assert [t for _, t in pairs] == ["Hello there.", "second line"] and all(os.path.isabs(a) for a, _ in pairs)

        chats = os.path.join(tmp, "chats.jsonl")
        with open(chats, "w") as f:
            f.write(json.dumps({"instruction": "hi", "output": "hello"}) + "\n")
            f.write(json.dumps({"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]}) + "\n")
        msgs = [r["messages"] for r in c.chat_rows({"data": chats, "system": "Be brief."})]
        assert msgs[0] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"},
                           {"role": "assistant", "content": "hello"}]
        assert msgs[1][-1] == {"role": "assistant", "content": "a"}


def test_factory_profile():
    import tempfile

    import factory

    churn_profile = factory.profile("data/churn.csv")
    assert churn_profile["task"] == "tabular" and churn_profile["rows"] == 3000
    assert factory.choose_task(churn_profile, "segment our customers") == "clustering"
    with tempfile.TemporaryDirectory() as tmp:
        def folder(name, files):
            root = os.path.join(tmp, name)
            for f in files:
                os.makedirs(os.path.dirname(os.path.join(root, f)), exist_ok=True)
                open(os.path.join(root, f), "w").close()
            return root
        photos = factory.profile(folder("photos", ["1.jpg", "1.txt", "2.png", "2.txt"]))
        assert photos["task"] == "image" and factory.choose_task(photos, "a style for my videos") == "video"
        assert factory.profile(folder("classes", ["cat/1.jpg", "cat/2.jpg", "dog/1.jpg"]))["task"] == "vision"
        speech = factory.profile(folder("speech", ["a.wav", "metadata.csv"]))
        assert speech["task"] is None and factory.choose_task(speech, "transcribe calls") == "stt"
        assert factory.choose_task(speech, "read my book aloud in my voice") == "tts"
        chats = os.path.join(tmp, "chats.jsonl")
        pd.DataFrame({"prompt": ["a", "b"], "response": ["c", "d"]}).to_json(chats, orient="records", lines=True)
        assert factory.profile(chats)["task"] == "llm"
        tickets = os.path.join(tmp, "tickets.csv")
        pd.DataFrame({"text": [f"ticket {i} about a long enough billing or login problem" for i in range(40)],
                      "team": ["billing", "access"] * 20, "urgent": ["yes", "no"] * 20}).to_csv(tickets, index=False)
        assert factory.profile(tickets)["task"] == "decision"


def test_factory_exports():
    import ast
    import subprocess
    import tempfile

    import factory

    registry = factory.recipes()
    args = SimpleNamespace(data="data/churn.csv", push_to_hub="me/churn", max_rows=None, allow_paid=True,
                           kaggle_user="someone", launch=False, parallel=None, force=False)
    data = os.path.abspath("data/churn.csv")
    with tempfile.TemporaryDirectory() as tmp:
        def export(target):
            cands = factory.plan("llm", [("llm_unsloth", {"base_model": m}) for m in ("a/b", "c/d")], args, registry)
            run_dir = os.path.join(tmp, target)
            factory.execute(cands, target, args, run_dir)
            return run_dir

        nb_dir = export("kaggle")
        nb = json.load(open(os.path.join(nb_dir, "notebook.ipynb")))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code" and not cell["source"].startswith("%pip"):
                compile(cell["source"].split("\n", 1)[1] if cell["source"].startswith("%%writefile") else cell["source"], "cell", "exec")
        meta = json.load(open(os.path.join(nb_dir, "kernel-metadata.json")))
        assert meta["id"].startswith("someone/") and meta["id"].endswith(meta["title"]) and meta["enable_gpu"]
        payload = next(c["source"] for c in nb["cells"] if "b64decode" in c["source"])
        assert base64.b64decode(re.search(r'b64decode\("([^"]+)"\)', payload).group(1)) == open(data, "rb").read()

        sky = export("skypilot")
        task = open(os.path.join(sky, "c1-llm_unsloth", "task.yaml")).read()
        assert f'"/data/churn.csv": "{data}"' in task and "uv run job.py" in task
        job_params = ast.literal_eval(open(os.path.join(sky, "c1-llm_unsloth", "job.py")).read().split("PARAMS = ")[1].split("\n\n")[0])
        assert job_params["data"] == "/data/churn.csv" and job_params["push_to_hub"] == "me/churn-c1-llm_unsloth"
        modal_dir = export("modal")
        modal_src = open(os.path.join(modal_dir, "c2-llm_unsloth", "modal_job.py")).read()
        compile(modal_src, "modal_job.py", "exec")
        assert repr(data) in modal_src and "gpu='T4'" in modal_src
        hf = export("hf-jobs")
        launch = open(os.path.join(hf, "launch.sh")).read()
        assert f"-v {os.path.dirname(data)}:/data/data" in launch and "--flavor t4-small" in launch
        for d in (sky, modal_dir, hf):
            subprocess.run(["bash", "-n", os.path.join(d, "launch.sh")], check=True)
        try:
            factory.execute(factory.plan("llm", [("llm_unsloth", {})], SimpleNamespace(**{**vars(args), "push_to_hub": None}),
                                         registry), "hf-jobs", args, os.path.join(tmp, "nohub"))
            raise AssertionError("hf-jobs must refuse to run without a Hub repo for the outputs")
        except SystemExit:
            pass


def test_factory_local_run():
    """Real jobs: two tiny scripts through the parallel runner, then a real clustering recipe."""
    import tempfile

    import factory

    c = factory.common

    with tempfile.TemporaryDirectory() as tmp:
        folders = []
        for name, score in (("slow", 0.4), ("fast", 0.9)):
            folder = os.path.join(tmp, name)
            os.makedirs(folder)
            with open(os.path.join(folder, "job.py"), "w") as f:
                f.write("import json, os\nos.makedirs('outputs')\n"
                        f"json.dump({{'name': '{name}', 'score': {score}, 'metric': 'acc'}}, open('outputs/result.json', 'w'))\n")
            folders.append(folder)
        os.makedirs(os.path.join(tmp, "broken"))
        with open(os.path.join(tmp, "broken", "job.py"), "w") as f:
            f.write("raise SystemExit('no data')\n")
        results = c.run_jobs([*folders, os.path.join(tmp, "broken")], parallel=3)
        assert c.pick_winner(results)["name"] == "fast" and not results[2]["ok"] and "no data" in results[2]["error"]

        registry = factory.recipes()
        args = SimpleNamespace(data="data/churn.csv", push_to_hub=None, max_rows=None, allow_paid=False,
                               launch=False, parallel=None, force=False)
        cands = factory.plan("clustering", [("cluster_sklearn", {"drop": ["customer_id", "Churn"], "k_max": 4})], args, registry)
        results = factory.execute(cands, "local", args, os.path.join(tmp, "cluster"))
        assert results[0]["ok"] and results[0]["metric"] == "silhouette" and -1 <= results[0]["score"] <= 1, results
        assert os.path.exists(os.path.join(tmp, "cluster", "c1-cluster_sklearn", "outputs", "clusters.csv"))


def test_bench_ship_report():
    import shutil
    import tempfile

    import factory

    bl = factory.bench_lib
    registry = factory.recipes()
    with tempfile.TemporaryDirectory() as tmp:
        # lm-evaluation-harness results: one headline metric per task, stderr ignored
        os.makedirs(os.path.join(tmp, "lm", "model"))
        with open(os.path.join(tmp, "lm", "model", "results_2026.json"), "w") as f:
            json.dump({"results": {"hellaswag": {"alias": "hellaswag", "acc,none": 0.41, "acc_stderr,none": 0.01,
                                                 "acc_norm,none": 0.52}, "gsm8k": {"exact_match,strict-match": 0.3}}}, f)
        assert bl.harness_results(os.path.join(tmp, "lm")) == {"hellaswag": ("acc_norm", 0.52), "gsm8k": ("exact_match", 0.3)}

        # a finished two-candidate run with a benchmark, baselines and a winner
        run_dir = os.path.join(tmp, "run")
        args = SimpleNamespace(data="data/chats.jsonl", push_to_hub=None, max_rows=None, allow_paid=False, bench="quick")
        cands = factory.plan("llm", [("llm_unsloth", {"base_model": m}) for m in ("unsloth/Qwen3-1.7B", "x/y")], args, registry)
        factory.journal(run_dir, "train", target="local", data="data/chats.jsonl", task="llm", bench="quick",
                        candidates=[{"name": c["name"], "recipe": "llm_unsloth", "changed": factory._changed(c["recipe"], c["params"])}
                                    for c in cands])
        folders = factory.write_jobs(cands, run_dir, "data/chats.jsonl")
        job = open(os.path.join(folders[0], "job.py")).read()
        assert "after(PARAMS)" in job and "from _common import" not in job and "def ship_hub(" in job
        for folder, score in zip(folders, (0.61, 0.43)):
            os.makedirs(os.path.join(folder, "outputs", "merged"))
            open(os.path.join(folder, "outputs", "merged", "model.gguf"), "w").write("gguf")
            open(os.path.join(folder, "outputs", "merged", "Modelfile"), "w").write("FROM ./model.gguf\n")
            result = {"recipe": "llm_unsloth", "name": os.path.basename(folder), "score": score, "metric": "token_f1",
                      "higher_is_better": True, "model": os.path.join(folder, "outputs", "merged"),
                      "base_model": "unsloth/Qwen3-1.7B",
                      "bench": {"suite": "quick", "note": "lm-evaluation-harness", "rows": [
                          bl.bench_row("hellaswag", "acc_norm", 0.52, 0.55, "base model"),
                          bl.bench_row("arc_easy", "acc", 0.70, 0.66, "base model")]}}
            json.dump(result, open(os.path.join(folder, "outputs", "result.json"), "w"))
        open(os.path.join(folders[1], "job.log"), "w").write("boom </script><b>x</b>")
        os.remove(os.path.join(folders[1], "outputs", "result.json"))  # the second one failed
        md = factory.write_report(run_dir)
        assert "## What was done" in md and "## Benchmarks" in md and "| hellaswag | acc_norm | 0.5200 | base model | 0.5500 | -0.0300 (worse) |" in md
        assert "**Winner: c1-llm_unsloth**" in md and "## Use the model" in md and "## Licences" in md
        page = open(os.path.join(run_dir, "report.html")).read()
        assert "Copy Markdown" in page and "Download .md" in page and "</script><b>" not in page  # text cannot end the script

        # the model card carries the benchmarks as model-index metadata
        winner = factory.run_results(run_dir)[1]
        card = bl.model_card({**factory.job_params(folders[0]), "data": "hf:org/chats"}, winner, "me/model",
                             registry["llm_unsloth"], registry["llm_unsloth"]["doc"])
        assert 'base_model: "unsloth/Qwen3-1.7B"' in card and 'datasets: ["org/chats"]' in card
        assert 'task: {type: "text-generation"}' in card and "value: 0.52" in card and "## Use it" in card

        # shipping, dry run: the commands, recorded in the journal and the report; nothing changes
        shipped = factory.ship(run_dir, ["github:me/models", "ollama:me/chat", "hf:me/chat"], dry_run=True)
        assert shipped[0]["commands"][-1].startswith("gh release create c1-llm-unsloth-run ")
        assert "--notes-file" in shipped[0]["commands"][-1]
        assert shipped[1]["commands"] == [f"ollama create me/chat -f {os.path.join(folders[0], 'outputs', 'merged', 'Modelfile')}",
                                          "ollama push me/chat"]
        assert "shipped" not in json.load(open(os.path.join(folders[0], "outputs", "result.json")))
        assert "→ github:me/models: dry run, nothing sent" in open(os.path.join(run_dir, "REPORT.md")).read()
        try:
            factory.ship(run_dir, ["dropbox:me"], dry_run=True)
            raise AssertionError("an unknown destination must be refused")
        except SystemExit:
            pass

        path = os.environ["PATH"]
        os.environ["PATH"] = tmp  # no clipboard tool reachable
        try:
            assert factory.copy_to_clipboard("x") is None
        finally:
            os.environ["PATH"] = path
        shutil.rmtree(run_dir)

        # a real job with --bench: the step after training runs and the report shows the baselines
        args = SimpleNamespace(data="data/churn.csv", push_to_hub=None, max_rows=None, allow_paid=False, bench="quick",
                               launch=False, parallel=None, force=False)
        cands = factory.plan("tabular", [("tabular_flaml", {"target": "Churn", "drop": ["customer_id", "refund_issued"],
                                                            "time_budget": 5, "estimators": ["lgbm"]})], args, registry)
        results = factory.execute(cands, "local", args, os.path.join(tmp, "flaml"))
        assert results[0]["ok"] and set(results[0]["baselines"]) == {"constant guess", "linear model"}, results
        assert results[0]["bench"]["rows"] == [] and "baselines" in results[0]["bench"]["note"]
        report_md = open(os.path.join(tmp, "flaml", "REPORT.md")).read()
        assert "### Baselines for c1-tabular_flaml" in report_md and "| constant guess |" in report_md


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
