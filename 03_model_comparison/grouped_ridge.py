"""Reproduce the grouped nested ridge baseline with the published outer folds."""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


def transform(training, validation):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nan_to_num(np.nanmean(training, axis=0))
        sd = np.nanstd(training, axis=0, ddof=1)
        scale = np.where(np.isfinite(sd) & (sd > 0), sd, 1)
        train = (training - mean) / scale
        median = np.nan_to_num(np.nanmedian(train, axis=0))
    test = (validation - mean) / scale
    return np.where(np.isfinite(train), train, median), np.where(np.isfinite(test), test, median)


def scores(y, predictions):
    return dict(MAE=mean_absolute_error(y, predictions), MedAE=median_absolute_error(y, predictions),
                RMSE=root_mean_squared_error(y, predictions), R2=r2_score(y, predictions))


def run(root, output):
    table = pd.read_csv(root / '01_literature_data/training_data_1096_183.csv')
    ref = pd.read_csv(root / '03_model_comparison/reference_grouped_oof.csv').set_index('row_id').loc[table.row_id]
    folds = ref.fold.to_numpy()
    X, y, groups = table.iloc[:, 4:].to_numpy(float), table.target_nm.to_numpy(), table.paper_id.to_numpy()
    assert X.shape == (1096, 183) and np.isfinite(y).all() and set(folds) == set(range(5))
    grid = 10.0 ** np.arange(-2, 5)
    oof = np.full(len(y), np.nan)
    selections, foldmetrics = [], []
    for k in range(5):
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        assert not set(groups[tr]).intersection(groups[te])
        losses = np.zeros(len(grid))
        for a, b in GroupKFold(5).split(X[tr], y[tr], groups[tr]):
            a, b = tr[a], tr[b]
            assert not set(groups[a]).intersection(groups[b])
            Xt, Xv = transform(X[a], X[b])
            for j, alpha in enumerate(grid):
                losses[j] += np.abs(Ridge(alpha=alpha).fit(Xt, y[a]).predict(Xv) - y[b]).sum()
        alpha = grid[losses.argmin()]
        selections.extend(dict(fold=k, alpha=value, inner_MAE=loss/len(tr), selected=value==alpha)
                          for value, loss in zip(grid, losses))
        Xt, Xv = transform(X[tr], X[te]); oof[te] = Ridge(alpha=alpha).fit(Xt, y[tr]).predict(Xv)
        foldmetrics.append(dict(model='Ridge (grouped CV)', fold=k, n=len(te), **scores(y[te], oof[te])))
    assert np.isfinite(oof).all()
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selections).to_csv(output/'ridge_inner_grid.csv', index=False)
    pd.DataFrame(foldmetrics).to_csv(output/'ridge_fold_metrics.csv', index=False)
    pd.DataFrame(dict(row_id=table.row_id, paper_id=groups, fold=folds, target_nm=y, pred_nm=oof)).to_csv(output/'ridge_grouped_oof.csv', index=False)
    summary = dict(model='Ridge (grouped CV)', **scores(y, oof))
    pd.DataFrame([summary]).to_csv(output/'ridge_summary.csv', index=False)
    print(summary, [s['alpha'] for s in selections if s['selected']]); return oof, foldmetrics


if __name__ == '__main__':
    root = Path(sys.argv[1]); run(root, Path(sys.argv[2]) if len(sys.argv) > 2 else root/'03_model_comparison')
