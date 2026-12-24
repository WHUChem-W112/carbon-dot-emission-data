# Carbon dot photoluminescence: data and analysis scripts

**Data-Driven Prediction of Carbon Dot Photoluminescence: Presynthesis Descriptors, Cross-Source Generalization, and Applicability Domain**

Hao Cui, Ping Zhang, and Xiao-Feng Guo

College of Chemistry and Molecular Sciences, Wuhan University, Wuhan 430072, China

[Version 1.0.1](https://github.com/WHUChem-W112/carbon-dot-emission-data/tree/v1.0.1) contains the results for 1,096 measurements from 778 papers and 25 laboratory formulations (31 specimens). A separate benchmark uses 423 records from 169 sources published by Duman et al. The two datasets are evaluated separately.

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
| `03_model_comparison/` | Saved folds, model comparisons, ridge regression with grouped inner validation, external predictions, and SHAP contributions. |
| `04_experimental_spectra/` | Formulation and specimen tables, instrument exports, pointwise spectra, and Figure S1. |
| `05_sensitivity_analysis/` | Tree count, solvent representation, band-specific errors, and apparent bandwidths. |

`MANIFEST.csv` lists files and SHA-256 checksums, excluding the manifest and this page. Wavelengths are in nm. A residual is the predicted minus the measured wavelength. The seven F1 replicates contribute one formulation mean. The recorded excitation wavelengths for F1-6, F1-7, and F4 are 254, 255, and 380 nm, respectively; the measured emission maxima are unchanged.

To reproduce the other analyses from the provided features, run these commands from the same working copy:

```sh
python 03_model_comparison/evaluate.py .
python 05_sensitivity_analysis/rebuild_blocks.py .
python 05_sensitivity_analysis/sensitivity.py .
```

## License and citation

The [MITNC-1.0 license](LICENSE) applies only to original code and data that the authors have the right to license. It does not apply to third-party publications or quotations, the benchmark data from Duman et al., or third-party software. Those materials retain their respective rights and terms. See the [license source](https://github.com/the-shop/mitnc/blob/main/LICENSE).

Please cite the title and authors above, version 1.0.1, and the version-specific repository URL. For work using the public benchmark, also cite Duman et al.
