#!/usr/bin/env python3
"""Independent CatBoost reanalysis of the Duman et al. benchmark (Figure 3, Table S4).

Run this script alongside data.csv. The four feature sets use the same 10
record-level random holdouts and 5 publication-grouped folds. Additional
grouped holdouts and paired source bootstrap intervals are reported in JSON.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import platform
from datetime import date

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data.csv"
OUT = HERE / "public_reanalysis_summary.json"
OOF_CSV = HERE / "oof_predictions.csv"

TARGET = "Main Peak (in water)"
NUM = ["citric acid", "urea", "ethylenediamine",
       "Reaction temperature (C)", "reaction time (min)"]
CAT = ["Reaction method", "Solvent", "pH", "purification method"]
PROD_NUM = ["particle size (TEM)", "absorption"]
PROD_CAT = ["Lattice observed or not"]
N_BOOT = 2000


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns={"Reaction temperatrue( C )": "Reaction temperature (C)",
                              "Lattice obrserved or not": "Lattice observed or not"})


def catboost_model():
    return CatBoostRegressor(n_estimators=100, random_state=42, verbose=0,
                             allow_writing_files=False)


def prep_clean(df, cols_num, cols_cat, tr_idx, te_idx):
    X = df[cols_num + cols_cat].copy()
    for c in cols_num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    tr, te = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
    # The first sorted training category is the reference in both sets.
    # Missing and previously unseen values have no active indicator.
    for c in cols_cat:
        levels = sorted(tr[c].dropna().unique())
        dtype = pd.CategoricalDtype(categories=levels)
        tr[c] = tr[c].astype(dtype)
        te[c] = te[c].where(te[c].isin(levels)).astype(dtype)
    tr = pd.get_dummies(tr, columns=cols_cat, drop_first=True)
    te = pd.get_dummies(te, columns=cols_cat, drop_first=True)
    assert tr.columns.equals(te.columns)
    mu, sd = tr[cols_num].mean(), tr[cols_num].std().replace(0, 1)
    tr[cols_num] = (tr[cols_num] - mu) / sd
    te[cols_num] = (te[cols_num] - mu) / sd
    return tr.to_numpy(float), te.to_numpy(float)


def metrics(y, p):
    return {"r2": float(r2_score(y, p)),
            "mae": float(mean_absolute_error(y, p)),
            "rmse": float(mean_squared_error(y, p) ** 0.5)}


def probe_split(df, y, cn, cc, tr, te):
    Xtr, Xte = prep_clean(df, cn, cc, tr, te)
    m = catboost_model(); m.fit(Xtr, y[tr])
    return metrics(y[te], m.predict(Xte))


def oof_catboost(df, y, groups, cn, cc):
    n = len(y)
    pred = np.full(n, np.nan)
    fold_of = np.full(n, -1)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(n), y, groups)):
        Xtr, Xte = prep_clean(df, cn, cc, tr, te)
        m = catboost_model(); m.fit(Xtr, y[tr])
        pred[te] = m.predict(Xte)
        fold_of[te] = k
    return pred, fold_of


def paired_delta_ci(y, pred_a, pred_b, groups, n_boot=N_BOOT, seed=0):
    """Paired 95% intervals for b minus a, resampled by source."""
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    d_r2, d_mae = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        yy = y[rows]
        d_r2.append(r2_score(yy, pred_b[rows]) - r2_score(yy, pred_a[rows]))
        d_mae.append(mean_absolute_error(yy, pred_b[rows]) - mean_absolute_error(yy, pred_a[rows]))
    return {"r2_ci95": [float(np.percentile(d_r2, 2.5)), float(np.percentile(d_r2, 97.5))],
            "mae_ci95": [float(np.percentile(d_mae, 2.5)), float(np.percentile(d_mae, 97.5))]}


def check_encoding(df):
    """Check that a known category does not disappear when test levels change."""
    mini = pd.DataFrame({"n": [1., 2., 3., 4.], "Solvent": ["DEF", "DMF", "DMF", "other"]})
    a, b = prep_clean(mini, ["n"], ["Solvent"], [0, 1], [2, 3])
    assert a[1, 1] == b[0, 1] == 1 and b[1, 1] == 0
    for tr, te in list(GroupKFold(5).split(df, groups=df.DOI)) + [
        train_test_split(np.arange(len(df)), test_size=.2, random_state=s) for s in range(10)
    ]:
        for name in CAT + PROD_CAT:
            a, b = prep_clean(df, NUM[:1], [name], tr, te)
            train = df[name].iloc[tr]
            test = df[name].iloc[te]
            levels = sorted(train.dropna().unique())
            for j, level in enumerate(levels[1:]):
                assert np.array_equal(a[:, 1+j], train.eq(level).fillna(False))
                assert np.array_equal(b[:, 1+j], test.eq(level).fillna(False))


def summarize(values):
    return {key: {label: float(op([x[key] for x in values]))
                  for label, op in (("mean", np.mean), ("sd", np.std),
                                    ("min", np.min), ("max", np.max))}
            for key in ("r2", "mae", "rmse")}


def main():
    df = load()
    y = pd.to_numeric(df[TARGET]).to_numpy(float)
    groups = df["DOI"].to_numpy()
    n = len(df)
    assert n == 423 and len(set(groups)) == 169
    check_encoding(df)
    combos = {
        "full": (NUM + PROD_NUM, CAT + PROD_CAT, "All available inputs"),
        "minus_absorption": (NUM + ["particle size (TEM)"], CAT + PROD_CAT, "All inputs except absorption peak"),
        "minus_TEM_lattice": (NUM + ["absorption"], CAT, "All inputs except TEM and lattice"),
        "synth_only": (NUM, CAT, "Synthesis-time inputs"),
    }
    out = {
        "date": date.today().isoformat(),
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "repo_commit": "43333e82fa7ce34892b573a28e2a3958c604d2c9",
        "env": {"python": platform.python_version(), "catboost": __import__("catboost").__version__,
                "sklearn": __import__("sklearn").__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "n_rows": n, "n_sources": len(set(groups)),
        "encoding": "Sorted levels from each training set; first level dropped; unknown or missing levels mapped to zero indicators.",
        "main_table": {}, "oof": {}, "ablation": {}, "bootstrap": {},
    }
    table, grouped, extras, predictions = [], [], [], {}
    for name, (cn, cc, desc) in combos.items():
        tag = "synth" if name == "synth_only" else name
        runs = [probe_split(df, y, cn, cc, *train_test_split(np.arange(n), test_size=.2, random_state=s))
                for s in range(10)]
        rr = summarize(runs)
        out["main_table"][tag+"_random"] = rr
        if tag in ("full", "synth"):
            g = [probe_split(df, y, cn, cc, *next(GroupShuffleSplit(n_splits=1, test_size=.2,
                 random_state=s).split(df, y, groups))) for s in range(10)]
            out["main_table"][tag+"_group20"] = summarize(g)
        pred, fold = oof_catboost(df, y, groups, cn, cc)
        if not predictions:
            assigned = fold.copy()
        assert np.array_equal(assigned, fold) and np.isfinite(pred).all()
        predictions[tag] = pred
        score = metrics(y, pred)
        out["oof"][tag] = score
        out["ablation"][name] = {"random20_r2_mean": rr["r2"]["mean"], "group5fold_oof": score}
        table.append([desc, rr["r2"]["mean"], score["r2"], score["mae"]])
        grouped.append(["DOI-grouped 5-fold OOF", desc, n, len(set(groups)), score["r2"], None, score["mae"], None])
        extras.append(["Random 20% holdout, 10 seeds", desc, n, len(set(groups)), rr["r2"]["mean"],
                       rr["r2"]["sd"], rr["mae"]["mean"], rr["mae"]["sd"]])
        print(name, "random:", rr["r2"], rr["mae"], "grouped:", score, flush=True)
    oof = pd.DataFrame({"row": np.arange(n), "DOI": groups, "target_nm": y,
                        **{"pred_cb_"+k: v for k,v in predictions.items()}, "fold": assigned})
    oof.to_csv(OOF_CSV, index=False)
    for name in list(combos)[1:]:
        tag = "synth" if name == "synth_only" else name
        out["ablation"]["delta_"+name+"_minus_full"] = paired_delta_ci(y, predictions["full"], predictions[tag], groups)
    out["bootstrap"]["delta_synth_vs_full"] = out["ablation"]["delta_synth_only_minus_full"]
    # Use identical source resamples for both models.
    sources = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in sources]
    rng = np.random.default_rng(0)
    samples = {"full": [], "synth": []}
    for _ in range(N_BOOT):
        ix = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        for key in samples:
            err = y[ix] - predictions[key][ix]
            samples[key].append([1 - (err**2).mean()/y[ix].var(), np.abs(err).mean()])
    for key, vals in samples.items():
        out["bootstrap"]["cb_"+key] = {
            label: np.percentile(np.asarray(vals)[:, i], [2.5, 97.5]).tolist()
            for i, label in enumerate(("r2_ci95", "mae_ci95"))}
    b = pd.to_numeric(df["absorption"], errors="coerce")
    out["absorption_correlation"] = {"n_complete": int(b.notna().sum()),
        "pearson": float(b.corr(pd.Series(y))), "spearman": float(b.corr(pd.Series(y), method="spearman"))}
    OUT.write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    pd.DataFrame(table, columns=["input_set","random20_r2_mean_10_seeds","doi_grouped_5fold_oof_r2",
             "doi_grouped_5fold_oof_mae_nm"]).to_csv(HERE/"public_reanalysis_ablation.csv",index=False)
    pd.DataFrame(extras+grouped, columns=["split","input_set","n_records","n_sources","r2_mean","r2_sd",
             "mae_nm_mean","mae_nm_sd"]).to_csv(HERE/"public_reanalysis_metrics.csv",index=False)


if __name__ == "__main__":
    main()

