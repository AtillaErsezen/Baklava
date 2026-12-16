# /// script
# requires-python = ">=3.10"
# dependencies = ["scikit-learn>=1.3", "pandas", "pyarrow"]
# ///
"""Clustering with scikit-learn: tries k-means, Gaussian mixtures, agglomerative clustering and
HDBSCAN over a range of cluster counts and keeps the one with the best silhouette score.

Repo: https://github.com/scikit-learn/scikit-learn
Data: a table. Uses `columns` (default: all columns except `drop` and ID-like ones); numbers are scaled,
categories one-hot encoded, and text-like columns with more than 50 values are left out.
Score: silhouette score on the scaled features (-1 to 1, higher is better); Davies-Bouldin and
Calinski-Harabasz indexes are reported too.
Output: outputs/clusters.csv (your rows plus a cluster column) and outputs/model.pkl
(the preprocessing and model; k-means and Gaussian mixtures can label new rows with .predict).
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "clustering",
    "title": "Clustering (scikit-learn)",
    "repo": "https://github.com/scikit-learn/scikit-learn",
    "license": "BSD-3-Clause",
    "gpu": None,
    "keys": [],
    "params": {"columns": None, "drop": [], "k_min": 2, "k_max": 10,
               "methods": ["kmeans", "gmm", "agglomerative", "hdbscan"], "sample": 5000},
    "candidates": [{}],
}


def main(p):
    import pickle

    import numpy as np
    from sklearn import cluster, mixture
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    pd = need("pandas")
    df = load_table(p["data"], p.get("max_rows"))
    X = df[p["columns"]] if p["columns"] else df.drop(columns=[c for c in p["drop"] if c in df])
    ids = [c for c in X if pd.api.types.is_integer_dtype(X[c]) and X[c].nunique() == len(X) > 50]
    if ids and not p["columns"]:
        log(f"Leaving out ID-like columns: {ids}")
        X = X.drop(columns=ids)
    text = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    wide = [c for c in text if X[c].nunique() > 50]
    if wide:
        log(f"Leaving out text-like columns: {wide}")
    X = X.drop(columns=wide).astype({c: object for c in text if c not in wide})  # one dtype for the encoder
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False)),
         make_column_selector(dtype_exclude="number")),
    ])
    Z = prep.fit_transform(X)
    idx = np.random.RandomState(SEED).choice(len(Z), min(len(Z), p["sample"]), replace=False)  # silhouette is O(n²)

    def silhouette(labels):
        keep = labels[idx] >= 0  # HDBSCAN marks noise as -1
        if len(set(labels[idx][keep])) < 2 or keep.mean() < 0.5:
            return None
        return float(silhouette_score(Z[idx][keep], labels[idx][keep]))

    tried = []
    for k in range(p["k_min"], p["k_max"] + 1):
        models = {"kmeans": cluster.KMeans(k, n_init="auto", random_state=SEED),
                  "gmm": mixture.GaussianMixture(k, random_state=SEED)}
        if len(Z) <= 20000:  # agglomerative clustering needs O(n²) memory
            models["agglomerative"] = cluster.AgglomerativeClustering(k)
        for method, model in models.items():
            if method in p["methods"]:
                labels = model.fit_predict(Z)
                tried.append({"method": method, "k": k, "silhouette": silhouette(labels), "model": model, "labels": labels})
    if "hdbscan" in p["methods"]:
        model = cluster.HDBSCAN(min_cluster_size=max(5, len(Z) // 100))
        labels = model.fit_predict(Z)
        tried.append({"method": "hdbscan", "k": int(labels.max() + 1), "silhouette": silhouette(labels),
                      "model": model, "labels": labels, "noise": float((labels < 0).mean())})
    usable = [t for t in tried if t["silhouette"] is not None]
    if not usable:
        raise SystemExit("No method found at least two clusters.")
    best = max(usable, key=lambda t: t["silhouette"])
    out = outdir(p)
    df.assign(cluster=best["labels"]).to_csv(os.path.join(out, "clusters.csv"), index=False)
    with open(os.path.join(out, "model.pkl"), "wb") as f:
        pickle.dump({"prep": prep, "model": best["model"]}, f)
    summary = [{k: v for k, v in t.items() if k not in ("model", "labels")} for t in tried]
    keep = best["labels"] >= 0
    finish(p, best["silhouette"], "silhouette", model=os.path.join(out, "model.pkl"), method=best["method"], k=best["k"],
           davies_bouldin=float(davies_bouldin_score(Z[keep], best["labels"][keep])),  # lower is better
           calinski_harabasz=float(calinski_harabasz_score(Z[keep], best["labels"][keep])),  # higher is better
           sizes={int(c): int(n) for c, n in zip(*np.unique(best["labels"], return_counts=True))}, tried=summary)
