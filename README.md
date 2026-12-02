# Carbon dot emission wavelength prediction

Data and reproduction scripts for *Presynthesis Prediction of Carbon Dot Emission Wavelengths from Curated Literature Formulations with Source-Grouped and Experimental Validation* by Hao Cui, Ping Zhang, Xiao-Feng Guo, and Hong Wang (Wuhan University). This repository contains 1,096 literature records from 778 papers, 183 presynthesis model features, and spectra for 25 laboratory formulations (31 specimen records).

| Directory | Contents |
| --- | --- |
| `01_文献数据与特征` | Literature records, feature matrix and dictionary, and evidence locators keyed to source articles and samples |
| `02_基准评估` | Random-holdout and paper-grouped evaluation results |
| `03_公开数据复核` | Public benchmark reanalysis, predictions, and PCA inputs and results |
| `07_跨来源模型比较` | Fold assignments, model comparisons, external predictions, SHAP results, and reproduction script |
| `08_统一实验` | Formulations, specimen index, measured and predicted peaks, pointwise spectra, instrument exports, and Figure S1 |
| `09_模型敏感性` | Tree-count and solvent-encoding comparisons, per-formulation predictions, and reproduction scripts |

`MANIFEST.csv` lists the data and script files with SHA-256 checksums. Wavelengths in the laboratory tables are in nm. Experimental residuals are predicted minus observed. Seven specimens of formulation F1 are averaged at formulation level.

## Reproduction

From the repository root, install dependencies in a Python 3.14.7 environment and run the supplied scripts as needed.

```sh
python -m pip install -r 07_跨来源模型比较/requirements.txt
python 07_跨来源模型比较/evaluate.py .
python 09_模型敏感性/rebuild_blocks.py .
python 09_模型敏感性/sensitivity.py .
```

For the public benchmark reanalysis, download the original CSV from [Duman et al.'s repository at commit `43333e82`](https://github.com/duman-math/CD_ML/blob/43333e82fa7ce34892b573a28e2a3958c604d2c9/ML_CD_database_test1_test2_csv.csv). The source publication is [Duman et al., ACS Omega (2026)](https://doi.org/10.1021/acsomega.5c13154).

```sh
curl -fL 'https://raw.githubusercontent.com/duman-math/CD_ML/43333e82fa7ce34892b573a28e2a3958c604d2c9/ML_CD_database_test1_test2_csv.csv' -o 03_公开数据复核/data.csv
python -c "import hashlib, pathlib; assert hashlib.sha256(pathlib.Path('03_公开数据复核/data.csv').read_bytes()).hexdigest() == '9b87abe6564e6fd0f09fa86be312f0a93b988b7dcec5dbd26af960baef66d108'"
python 03_公开数据复核/reproduce_public_reanalysis.py
```

For citation, use the manuscript title and author list above with the GitHub commit URL for the version used.
