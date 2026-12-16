# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["autogluon.tabular[all]>=1.4", "pyarrow"]
# ///
"""Tabular classification or regression with AutoGluon: stacked ensembles of boosted trees,
neural networks and tabular foundation models. Usually the most accurate; heavier than FLAML.

Repo: https://github.com/autogluon/autogluon
Data: a table (csv, tsv, parquet, json, jsonl, xlsx; a file, hf:, openml:, kaggle: or a URL) with a target column; leave out
ID or leaky columns with drop=[...].
Score: accuracy (classification) or R² (regression) on a seeded 20% test split.
Output: outputs/model (TabularPredictor.load(path).predict(df)) and outputs/leaderboard.csv. Also scores a
constant guess and a linear model on the same split, for scale.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "tabular",
    "title": "AutoML for tables (AutoGluon)",
    "repo": "https://github.com/autogluon/autogluon",
    "license": "Apache-2.0",
    "gpu": None,
    "keys": [],
    "params": {"target": None, "drop": [], "kind": None, "presets": "medium_quality", "time_limit": 600},
    "candidates": [{}],
}


def main(p):
    from autogluon.tabular import TabularPredictor

    df = load_table(p["data"], p.get("max_rows"))
    target = p["target"] or df.columns[-1]
    df = df.dropna(subset=[target]).drop(columns=[c for c in p["drop"] if c in df]).reset_index(drop=True)
    kind = p["kind"] or guess_task(df[target])
    train, test = split_table(df, target, kind)
    out = outdir(p)
    predictor = TabularPredictor(label=target, path=os.path.join(out, "model"),
                                 problem_type="regression" if kind == "regression" else None)
    predictor.fit(train, presets=p["presets"], time_limit=p["time_limit"])
    score, metric, more = table_score(kind, test[target], predictor.predict(test.drop(columns=[target])))
    predictor.leaderboard(test, silent=True).to_csv(os.path.join(out, "leaderboard.csv"), index=False)
    finish(p, score, metric, model=os.path.join(out, "model"), target=target, kind=kind,
           best_model=getattr(predictor, "model_best", None), test_rows=len(test),
           baselines=table_baselines(kind, train, test, target), **more)
