"""Reproduce SI Table S13 from published inputs and out-of-fold predictions.

From the package root: python 03_model_comparison/applicability.py .
No regressor is trained. Distances are computed from presynthesis inputs only.
For a new formulation, use the functions fit_domain and score_domain with
the full training matrix and the same ordered feature columns.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

K = 5
QUANTILE = 0.95


def distances(z, ref, papers, exclude=None):
    # Columns are sorted by publication. Each publication contributes only
    # its closest record. Reference scores exclude the query's entire paper.
    order = np.argsort(papers, kind="stable")
    sources, starts = np.unique(papers[order], return_index=True)
    dist = cdist(z, ref[order], metric="euclidean")
    near = np.minimum.reduceat(dist, starts, axis=1)
    if exclude is not None:
        near[exclude[:, None] == sources[None, :]] = np.inf
    return np.sort(near, axis=1)[:, :K].mean(axis=1)


def fit_domain(inputs, paper_ids):
    """Training data only; inputs is a DataFrame of 183 ordered features."""
    sd = inputs.std(ddof=1)
    kept = sd.index[sd.notna() & (sd > 0)]
    mean = inputs[kept].mean()
    median = inputs[kept].median()
    scale = sd[kept]
    z = ((inputs[kept].fillna(median) - mean) / scale).to_numpy(float)
    papers = np.asarray(paper_ids, dtype=str)
    threshold = np.quantile(distances(z, z, papers, papers), QUANTILE, method="linear")
    return mean, median, scale, z, papers, threshold


def score_domain(model, query):
    """Return mean distance and outside-domain flag, without using outcomes."""
    mean, median, scale, ref, papers, cutoff = model
    z = ((query[mean.index].fillna(median) - mean) / scale).to_numpy(float)
    d = distances(z, ref, papers)
    return d, d > cutoff


def main(root):
    out = root / "03_model_comparison"
    table = pd.read_csv(root / "01_literature_data/training_data_1096_183.csv")
    cols = list(table.columns[4:])
    assert len(cols) == 183 and not set(cols).intersection(["paper_id","target_nm","sample_id","row_id"])
    assert table.row_id.is_unique and len(table) == 1096
    ref = pd.read_csv(out / "reference_grouped_oof.csv").set_index("row_id").loc[table.row_id].reset_index()
    ridge = pd.read_csv(out / "ridge_grouped_oof.csv").set_index("row_id").loc[table.row_id].reset_index()
    for other in (ref, ridge):
        assert other.paper_id.equals(table.paper_id)
        np.testing.assert_allclose(other.target_nm, table.target_nm)
    assert ref.groupby("paper_id").fold.nunique().max() == 1 and ref.fold.nunique() == 5
    assert np.array_equal(ridge.fold, ref.fold)
    x = table[cols]
    n = len(table)
    d = np.full(n, np.nan)
    cuts = np.full(n, np.nan)
    folds = []
    for f in sorted(ref.fold.unique()):
        test = ref.fold.eq(f).to_numpy()
        train = ~test
        assert not set(table.paper_id[train]).intersection(table.paper_id[test])
        model = fit_domain(x[train], table.paper_id[train])
        d[test], outside = score_domain(model, x[test])
        cuts[test] = model[-1]
        folds.append([str(f), train.sum(), len(model[0]), model[-1], test.sum(), outside.sum()])
    assert np.isfinite(d).all() and (cuts > 0).all()
    full = fit_domain(x, table.paper_id)
    folds.append(["Full", n, len(full[0]), full[-1], None, None])
    pd.DataFrame(folds,columns=["fold","train_records","features_used","p95_distance","held_out","outside"]).to_csv(
        out / "ad_thresholds.csv",index=False)
    pred = ref.pred_nm.to_numpy()
    y = table.target_nm.to_numpy()
    ae = np.abs(y - pred)
    np.testing.assert_allclose(ae,ref.abs_error_nm,atol=1e-8)
    outside = d > cuts
    in_window = (pred >= 440) & (pred <= 630)
    observed_window = (y >= 440) & (y <= 630)
    assert observed_window.sum() == 832 and round(ae[observed_window].mean(),2)==37.26
    assert round(ae.mean(),2)==45.29
    detail=ref[["row_id","paper_id","fold","target_nm","pred_nm","abs_error_nm"]].copy()
    detail["mean_distance"]=d
    detail["training_p95"]=cuts
    detail["distance_ratio"]=d/cuts
    detail["outside"]=outside
    detail["predicted_440_630"]=in_window
    detail["observed_440_630"]=observed_window
    detail.to_csv(out/"ad_predictions.csv",index=False)
    summary=[]
    def record(kind, label, mask):
        vals=ae[mask]
        summary.append([kind,label,len(vals),table.paper_id[mask].nunique(),
            vals.mean() if len(vals) else np.nan,np.median(vals) if len(vals) else np.nan,
            int((observed_window & mask).sum()),int(((y>630)&mask).sum())])
    record("distance","Within",~outside)
    record("distance","Outside",outside)
    for lab,mask in [("<440",pred<440),("440-630",in_window),(">630",pred>630)]:
        record("predicted_nm",lab,mask)
    for lab,mask in [("Within",~outside),("Outside",outside)]:
        record("predicted_440_630",lab,mask & in_window)
    for lab,mask in [("<400",pred<400),("[400,440)",(pred>=400)&(pred<440)),
        ("[440,500)",(pred>=440)&(pred<500)),("[500,600)",(pred>=500)&(pred<600)),
        ("[600,630]",(pred>=600)&(pred<=630)),(">630",pred>630)]:
        record("predicted_detail_nm",lab,mask)
    stats=pd.DataFrame(summary,columns=["stratum","class","n","papers","mae_nm","medae_nm","observed_440_630","observed_gt630"])
    stats.to_csv(out/"ad_summary.csv",index=False)
    print(stats.round(3).to_string(index=False))
    err = (ridge.pred_nm.to_numpy() - y)**2
    worst = int(err.argmax())
    diag = dict(n=n, k=K, training_quantile=QUANTILE,
        spearman_ratio_abs_error=float(spearmanr(d/cuts,ae).statistic),
        observed_gt630=int((y>630).sum()),gt630_predicted_in_window=int(((y>630)&in_window).sum()),
        gt630_inside_ad=int(((y>630)&~outside).sum()),
        ridge_max_error_row=table.row_id.iloc[worst],ridge_measured_nm=float(y[worst]),
        ridge_predicted_nm=float(ridge.pred_nm.iloc[worst]),ridge_fraction_sse=float(err[worst]/err.sum()),
        ridge_rmse_nm=float(np.sqrt(err.mean())),ridge_r2=float(1-err.sum()/np.sum((y-y.mean())**2)))
    print(diag)
    pd.DataFrame([diag]).to_csv(out/"ad_diagnostics.csv",index=False)


if __name__=="__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "."))

