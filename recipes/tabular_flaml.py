# /// script
# requires-python = ">=3.10"
# dependencies = ["flaml[automl]>=2.3", "pandas", "pyarrow", "scikit-learn"]
# ///
"""Tabular classification or regression with FLAML: fast, light AutoML that runs well on a CPU.

Repo: https://github.com/microsoft/FLAML
Data: a table (csv, tsv, parquet, json, jsonl, xlsx; a file, hf:, openml:, kaggle: or a URL) with a target column; leave out
ID or leaky columns with drop=[...].
Score: accuracy (classification) or R² (regression) on a seeded 20% test split.
Output: outputs/model.pkl (pickle.load(f).predict(new_rows_df)). Also scores a constant guess and a linear
model on the same split, for scale.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "tabular",
    "title": "AutoML for tables (FLAML)",
    "repo": "https://github.com/microsoft/FLAML",
    "license": "MIT",
    "gpu": None,
    "keys": [],
    "params": {"target": None, "drop": [], "kind": None, "time_budget": 120, "estimators": None},
    "candidates": [{}],
}


def main(p):
    import pickle

    df = load_table(p["data"], p.get("max_rows"))
    target = p["target"] or df.columns[-1]
    df = df.dropna(subset=[target]).drop(columns=[c for c in p["drop"] if c in df]).reset_index(drop=True)
    kind = p["kind"] or guess_task(df[target])
    train, test = split_table(df, target, kind)
    automl = need("flaml").AutoML()
    extra = {"estimator_list": p["estimators"]} if p["estimators"] else {}
    automl.fit(X_train=train.drop(columns=[target]), y_train=train[target], task=kind,
               time_budget=p["time_budget"], seed=SEED, verbose=1, **extra)
    score, metric, more = table_score(kind, test[target], automl.predict(test.drop(columns=[target])))
    model = os.path.join(outdir(p), "model.pkl")
    with open(model, "wb") as f:
        pickle.dump(automl, f)
    finish(p, score, metric, model=model, target=target, kind=kind, best_estimator=automl.best_estimator,
           best_config=automl.best_config, test_rows=len(test), baselines=table_baselines(kind, train, test, target), **more)
