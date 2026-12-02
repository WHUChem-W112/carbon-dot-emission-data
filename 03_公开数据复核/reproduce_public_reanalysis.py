#!/usr/bin/env python3
"""文献[66]公开数据独立重新评估 —— v2（投稿前四项检查版）。

定位：基于其公开仓库数据的独立评估协议分析，不用于直接修正或比较原论文报告的预测性能。

四组主对照（同一 423 行、同一模型 CatBoost(100,42)、同一干净预处理（折内拟合），只变一个因素）：
  random  划分 × full   特征（含吸收/TEM/晶格）
  random  划分 × synth  特征（仅合成前）
  group   划分 × full   （按 DOI 来源分组）
  group   划分 × synth
随机与来源分组各 10 种子（成对种子序列 0–9）；五折来源分组用拼接后的折外预测（OOF）。
群级 bootstrap（按 DOI 重采样，2000 次）给 full 与 synth 的 R²/MAE 及配对差 Δ 的 95% 区间。
另录：本文三成员集成在同 OOF 折上的结果与配对差；单项消融；absorption 与目标的相关。

存档：results.json、oof_predictions.csv（逐条折外预测）、仓库 commit / 数据哈希 / 环境版本。

用法：.venv/bin/python harness/_external_duman/run_external_review.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data.csv"
OUT = HERE / "results.json"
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


def blend3_models():
    def hgb():
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                                             min_samples_leaf=12, l2_regularization=0.1,
                                             random_state=0)
    return [hgb(),
            make_pipeline(SimpleImputer(strategy="median"),
                          ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2,
                                              random_state=0, n_jobs=-1)),
            BaggingRegressor(estimator=hgb(), n_estimators=10, max_samples=0.8,
                             max_features=0.7, random_state=0, n_jobs=-1)]


def prep_clean(df, cols_num, cols_cat, tr_idx, te_idx):
    X = df[cols_num + cols_cat].copy()
    for c in cols_num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    tr = pd.get_dummies(X.iloc[tr_idx], columns=cols_cat, drop_first=True)
    te = pd.get_dummies(X.iloc[te_idx], columns=cols_cat, drop_first=True)
    te = te.reindex(columns=tr.columns, fill_value=0)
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


def oof_blend3(df, y, groups, cn, cc):
    n = len(y)
    pred = np.full(n, np.nan)
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(n), y, groups):
        Xtr, Xte = prep_clean(df, cn, cc, tr, te)
        ps = []
        for m in blend3_models():
            m.fit(Xtr, y[tr]); ps.append(np.asarray(m.predict(Xte), float))
        pred[te] = np.mean(ps, axis=0)
    return pred


def paired_delta_ci(y, pred_a, pred_b, groups, n_boot=N_BOOT, seed=0):
    """配对（同折外记录、同重采样）的 ΔR²/ΔMAE 95% 区间，b 相对 a。"""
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


def cluster_bootstrap(d, groups, n_boot=N_BOOT, seed=0):
    """按来源(DOI)重采样的配对 bootstrap，返回各指标与配对差的 95% 区间。"""
    y = d["y"]
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    names = ["cb_full", "cb_synth", "blend_synth"]
    acc = {k: {"r2": [], "mae": []} for k in names}
    d_r2_synth, d_mae_synth, d_r2_blend, d_mae_blend = [], [], [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        yy = y[rows]
        for k in names:
            pp = d[k][rows]
            acc[k]["r2"].append(r2_score(yy, pp))
            acc[k]["mae"].append(mean_absolute_error(yy, pp))
        d_r2_synth.append(acc["cb_synth"]["r2"][-1] - acc["cb_full"]["r2"][-1])
        d_mae_synth.append(acc["cb_synth"]["mae"][-1] - acc["cb_full"]["mae"][-1])
        d_r2_blend.append(acc["blend_synth"]["r2"][-1] - acc["cb_synth"]["r2"][-1])
        d_mae_blend.append(acc["blend_synth"]["mae"][-1] - acc["cb_synth"]["mae"][-1])
    out = {k: {"r2_ci95": [float(np.percentile(v["r2"], 2.5)), float(np.percentile(v["r2"], 97.5))],
               "mae_ci95": [float(np.percentile(v["mae"], 2.5)), float(np.percentile(v["mae"], 97.5))]}
           for k, v in acc.items()}
    out["delta_synth_vs_full"] = {
        "r2_ci95": [float(np.percentile(d_r2_synth, 2.5)), float(np.percentile(d_r2_synth, 97.5))],
        "mae_ci95": [float(np.percentile(d_mae_synth, 2.5)), float(np.percentile(d_mae_synth, 97.5))]}
    out["delta_blend_vs_cb_synth"] = {
        "r2_ci95": [float(np.percentile(d_r2_blend, 2.5)), float(np.percentile(d_r2_blend, 97.5))],
        "mae_ci95": [float(np.percentile(d_mae_blend, 2.5)), float(np.percentile(d_mae_blend, 97.5))]}
    return out


def main() -> int:
    t0 = time.time()
    df = load()
    y = pd.to_numeric(df[TARGET]).to_numpy(float)
    groups = df["DOI"].to_numpy()
    n = len(df)
    print(f"数据 {n} 行 / {len(set(groups))} 个来源")

    res = {
        "date": "2026-10-09",
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "repo_commit": "43333e82fa7ce34892b573a28e2a3958c604d2c9",
        "env": {"python": platform.python_version(),
                "catboost": __import__("catboost").__version__,
                "sklearn": __import__("sklearn").__version__,
                "pandas": pd.__version__, "numpy": np.__version__},
        "n_rows": n, "n_sources": int(len(set(groups))),
    }

    feat_sets = {"full": (NUM + PROD_NUM, CAT + PROD_CAT), "synth": (NUM, CAT)}

    # ② 四组主对照（多种子；成对种子序列 0–9）
    main_tab = {}
    for fname, (cn, cc) in feat_sets.items():
        # 随机 20%
        rr = [probe_split(df, y, cn, cc,
                          *train_test_split(np.arange(n), test_size=0.2, random_state=s))
              for s in range(10)]
        # 来源分组 20%
        gg = []
        for s in range(10):
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=s)
            tr, te = next(gss.split(np.zeros(n), y, groups))
            gg.append(probe_split(df, y, cn, cc, tr, te))
        main_tab[f"{fname}_random"] = {
            k: {"mean": float(np.mean([m[k] for m in rr])),
                "sd": float(np.std([m[k] for m in rr])),
                "min": float(np.min([m[k] for m in rr])),
                "max": float(np.max([m[k] for m in rr]))}
            for k in ("r2", "mae", "rmse")}
        main_tab[f"{fname}_group20"] = {
            k: {"mean": float(np.mean([m[k] for m in gg])),
                "sd": float(np.std([m[k] for m in gg])),
                "min": float(np.min([m[k] for m in gg])),
                "max": float(np.max([m[k] for m in gg]))}
            for k in ("r2", "mae", "rmse")}
        print(f"[{fname:5s}] random×10 R²={main_tab[f'{fname}_random']['r2']['mean']:.3f}"
              f"±{main_tab[f'{fname}_random']['r2']['sd']:.3f} | group20×10 "
              f"R²={main_tab[f'{fname}_group20']['r2']['mean']:.3f}"
              f"±{main_tab[f'{fname}_group20']['r2']['sd']:.3f}")

    # ③ 五折 OOF（拼接折外预测）+ 群级 bootstrap
    pred_full, fold_of = oof_catboost(df, y, groups, *feat_sets["full"])
    pred_synth, _ = oof_catboost(df, y, groups, *feat_sets["synth"])
    pred_blend = oof_blend3(df, y, groups, *feat_sets["synth"])
    oof_tab = {"full": metrics(y, pred_full), "synth": metrics(y, pred_synth),
               "blend_synth": metrics(y, pred_blend)}
    for k, v in oof_tab.items():
        print(f"[OOF {k:11s}] R²={v['r2']:.3f} MAE={v['mae']:.1f} RMSE={v['rmse']:.1f}")
    boot = cluster_bootstrap({"y": y, "cb_full": pred_full, "cb_synth": pred_synth,
                              "blend_synth": pred_blend}, groups)
    print(f"[bootstrap] ΔR²(synth−full) CI={boot['delta_synth_vs_full']['r2_ci95']}")
    print(f"[bootstrap] ΔMAE(synth−full) CI={boot['delta_synth_vs_full']['mae_ci95']}")
    print(f"[bootstrap] ΔR²(blend−cb) CI={boot['delta_blend_vs_cb_synth']['r2_ci95']}")
    print(f"[bootstrap] ΔMAE(blend−cb) CI={boot['delta_blend_vs_cb_synth']['mae_ci95']}")

    # 保存逐条折外预测
    with OOF_CSV.open("w", encoding="utf-8", newline="") as fh:
        import csv as _csv
        w = _csv.writer(fh)
        w.writerow(["row", "DOI", "target_nm", "pred_cb_full", "pred_cb_synth",
                    "pred_blend_synth", "fold"])
        for i in range(n):
            w.writerow([i, groups[i], y[i], f"{pred_full[i]:.4f}", f"{pred_synth[i]:.4f}",
                        f"{pred_blend[i]:.4f}", fold_of[i]])

    # ⑥ 单项消融（CatBoost，随机×10 与 OOF；配对 bootstrap 差值区间）
    abl_combos = {
        "full": (NUM + PROD_NUM, CAT + PROD_CAT),
        "minus_absorption": (NUM + ["particle size (TEM)"], CAT + PROD_CAT),
        "minus_TEM_lattice": (NUM + ["absorption"], CAT),
        "synth_only": (NUM, CAT),
    }
    ablation = {}
    abl_preds = {}
    for name, (cn, cc) in abl_combos.items():
        r2_rand = []
        for s in range(10):
            tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=s)
            r2_rand.append(probe_split(df, y, cn, cc, tr, te)["r2"])
        oof_p, _ = oof_catboost(df, y, groups, cn, cc)
        abl_preds[name] = oof_p
        ablation[name] = {"random20_r2_mean": float(np.mean(r2_rand)),
                          "group5fold_oof": metrics(y, oof_p)}
        print(f"[消融 {name:18s}] 随机×10 R²={np.mean(r2_rand):.3f} | OOF "
              f"R²={ablation[name]['group5fold_oof']['r2']:.3f}")
    for other in ("minus_absorption", "minus_TEM_lattice", "synth_only"):
        ci = paired_delta_ci(y, abl_preds["full"], abl_preds[other], groups)
        ablation[f"delta_{other}_minus_full"] = ci
        print(f"[消融Δ] {other} − full: ΔR² CI={[round(x, 3) for x in ci['r2_ci95']]} "
              f"ΔMAE CI={[round(x, 1) for x in ci['mae_ci95']]}")

    # ⑦ absorption 与目标的相关（用完整对）
    b = pd.to_numeric(df["absorption"], errors="coerce")
    mask = b.notna().to_numpy()
    corr = {
        "n_complete": int(mask.sum()),
        "pearson": float(np.corrcoef(b.to_numpy()[mask], y[mask])[0, 1]),
        "spearman": float(pd.Series(b.to_numpy()[mask]).corr(pd.Series(y[mask]), method="spearman")),
    }
    print(f"[相关] absorption vs target（n={corr['n_complete']}）: "
          f"Pearson={corr['pearson']:.3f} Spearman={corr['spearman']:.3f}")

    res.update({"main_table": main_tab, "oof": oof_tab, "bootstrap": boot,
                "ablation": ablation, "absorption_correlation": corr})
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n已写 {OUT.name} 与 {OOF_CSV.name}（{time.time() - t0:.0f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
