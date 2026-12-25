# Carbon dot photoluminescence: data and analysis scripts

**Data-Driven Prediction of Carbon Dot Photoluminescence: Presynthesis Descriptors, Cross-Source Generalization, and Applicability Domain**

Hao Cui, Ping Zhang, and Xiao-Feng Guo

College of Chemistry and Molecular Sciences, Wuhan University, Wuhan 430072, China

[Version 1.0.2](https://github.com/WHUChem-W112/carbon-dot-emission-data/tree/v1.0.2) contains the results for 1,096 measurements from 778 papers and 25 laboratory formulations (31 specimens). A separate benchmark uses 423 records from 169 sources published by Duman et al. The two datasets are evaluated separately.

## Reproduce Figure 3 and Table S4

The benchmark compares four feature sets on the same records and splits. Each training set determines the categorical levels and reference categories used for both training and testing. The first sorted category is the reference. Missing and previously unseen levels have no active indicators for that variable.

| Inputs | Mean R², random holdouts | Pooled R², held-out sources | MAE, held-out sources (nm) |
| --- | ---: | ---: | ---: |
| All fields | 0.647 | 0.381 | 31.41 |
| Without absorption | 0.575 | 0.282 | 34.56 |
| Without TEM and lattice data | 0.636 | 0.421 | 29.86 |
| Presynthesis only | 0.560 | 0.232 | 34.71 |

Random results are means over 10 record-level 80/20 splits (seeds 0–9). Grouped results pool one out-of-fold prediction per record across 5 folds. Removing product measurements and changing the split reduces R² by 0.415 (0.647 → 0.560 → 0.232).

The benchmark input belongs to [Duman et al., ACS Omega (2026)](https://doi.org/10.1021/acsomega.5c13154). Download the [source CSV at the specified commit](https://github.com/duman-math/CD_ML/blob/43333e82fa7ce34892b573a28e2a3958c604d2c9/ML_CD_database_test1_test2_csv.csv) using the commands below; it is not redistributed in this repository. From a working copy of this release, use Python 3.14.7 and run:

```sh
python -m pip install -r 03_model_comparison/requirements.txt
curl -fL --retry 3 -H 'Accept: application/vnd.github.raw+json' 'https://api.github.com/repos/duman-math/CD_ML/contents/ML_CD_database_test1_test2_csv.csv?ref=43333e82fa7ce34892b573a28e2a3958c604d2c9' -o 02_benchmark_and_pca/data.csv
python -c "import hashlib, pathlib; assert hashlib.sha256(pathlib.Path('02_benchmark_and_pca/data.csv').read_bytes()).hexdigest() == '9b87abe6564e6fd0f09fa86be312f0a93b988b7dcec5dbd26af960baef66d108'"
python 02_benchmark_and_pca/reproduce_public_reanalysis.py
python 02_benchmark_and_pca/plot_figure3.py
```

The reanalysis writes the summary, metrics, ablation table, and record-level predictions in `02_benchmark_and_pca/`. The summary records the run date and software versions. The plotting script reads the ablation table.

## Files

| Directory | Contents |
| --- | --- |
| `01_literature_data/` | Feature matrix, 183 feature definitions, publication years, and a public index of evidence locations. Consult the source papers for the original passages. |
| `02_benchmark_and_pca/` | Public benchmark reanalysis, chemical space projection, and evaluation of the 1,096-record literature dataset. |
| `03_model_comparison/` | Saved folds, model comparisons, input-space diagnostics, ridge regression with grouped inner validation, external predictions, and SHAP contributions. |
| `04_experimental_spectra/` | Formulation and specimen tables, instrument exports, pointwise spectra, and Figure S1. |
| `05_sensitivity_analysis/` | Tree count, solvent representation, band-specific errors, and apparent bandwidths. |

`MANIFEST.csv` lists files and SHA-256 checksums, excluding the manifest and this page. Wavelengths are in nm. A residual is the predicted minus the measured wavelength. The seven F1 replicates contribute one formulation mean. The recorded excitation wavelengths for F1-6, F1-7, and F4 are 254, 255, and 380 nm, respectively; the measured emission maxima are unchanged.

To reproduce the other analyses from the provided features, run these commands from the same working copy:

```sh
python 03_model_comparison/evaluate.py .
python 05_sensitivity_analysis/rebuild_blocks.py .
python 05_sensitivity_analysis/sensitivity.py .
```

## Reproduce Table S13 and the ridge error analysis

From the root of an extracted working copy, run:

    python 03_model_comparison/applicability.py .

The script reads the 183 presynthesis features and saved publication-grouped predictions. It does not fit a regression model. The predicted-wavelength strata use the 100-tree model's out-of-fold predictions, not observed peaks. The 440–630 nm interval includes both endpoints. Each fold uses only its training publications to define distances and their 95th percentile. Within each training publication only the closest record contributes. Training queries exclude the entire source paper.

The files in 03_model_comparison/ include ad_predictions.csv (one row per held-out record), ad_thresholds.csv (zero-based training folds and the full-data threshold), ad_summary.csv (Table S13 plus finer wavelength bins), and ad_diagnostics.csv (descriptive Spearman correlation, long-wavelength counts and the largest ridge residual's share of total squared error). Distances are unitless; wavelengths and absolute errors are in nm. The three groupings in Table S13 overlap and should not be summed.

For a new formulation, use fit_domain on the full 183-column literature feature matrix with the corresponding paper identifiers, then use score_domain with the same ordered features for the new formulation. The input screen does not require its emission wavelength. The distance cutoff is exploratory, not an error bound.

## License and citation

Copyright © 2026 the respective rights holders. Original analysis code is licensed under the [Apache License 2.0](LICENSE) (Apache-2.0). Original data, including the authors' experimental spectra, feature compilations, and analysis results, are licensed under [Creative Commons Attribution 4.0 International](LICENSE-DATA) (CC BY 4.0) to the extent the authors hold rights in them.

For attribution, credit Hao Cui, Ping Zhang, and Xiao-Feng Guo, *Data-Driven Prediction of Carbon Dot Photoluminescence: Presynthesis Descriptors, Cross-Source Generalization, and Applicability Domain*, [version 1.0.2](https://github.com/WHUChem-W112/carbon-dot-emission-data/tree/v1.0.2), link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and indicate any changes. The manuscript, Supporting Information text, third-party publications and excerpts, the source data of Duman et al., and third-party software are not licensed under these grants. Their respective terms apply.

For work using the public benchmark, also cite Duman et al.
