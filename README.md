# LC3-ML-VS-workflow

Machine-learning virtual screening workflow for LC3 and GPCR ligands: RDKit descriptors combined with a RECAP fragment fingerprint, four classifiers (SVM, MLP, RF, XGBoost) evaluated by nested 5-fold cross-validation, and application of the trained models to a compound library.

This repository accompanies the manuscript "A label-free screening and machine learning pipeline for protein ligand discovery".

This repository is provided for **reproducibility purposes only**. It is not production software and comes with no warranty. See `LICENSE`.

---

## Contents

| Path | Description |
| --- | --- |
| `src/S1_train_5fold_validation.py` | Feature construction (RDKit descriptors + RECAP fragment fingerprint), nested 5-fold cross-validation with grid search, and ROC/PR figure generation |
| `src/S2_virtual_screening.py` | Applies the trained models to a compound library in chunks |
| `models/` | Trained model files (SVM, MLP, RF, XGBoost) and the feature-engineering parameters |
| `data/` | Demonstration screening library; see `data/README.md` |
| `DATA_ACCESS.md` | What is and is not available, and how to request access |
| `requirements.txt`, `environment.yml` | Python dependencies |

## Data

The experimental dataset used to train the models was generated in-house and is subject to confidentiality restrictions; it is therefore not publicly available. See [`DATA_ACCESS.md`](DATA_ACCESS.md) for what is available and how to request access.

`data/example_library.csv` is a demonstration screening library of publicly available compounds (columns: `SMILES`, `PubChem_cid`). It is intended only to show that `S2` runs end to end, and not to reproduce the screening results reported in the paper.

## Installation

With conda (recommended):

```bash
conda env create -f environment.yml
conda activate vs-repo
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Screen the demonstration library with the released models:

```bash
python src/S2_virtual_screening.py
```

The library is processed in chunks and the results are appended to `outputs/screened.csv`; rename or delete that file between runs, otherwise results accumulate.

`S1_train_5fold_validation.py` requires the proprietary training table, which is not distributed, and therefore cannot be run as-is. It is included so that the feature construction, the cross-validation scheme and the hyperparameter grids are fully documented.

## Outputs

- `S2`: `outputs/screened.csv`, containing the original columns (`SMILES`, `PubChem_cid`) plus `<MODEL>_pred` and `<MODEL>_proba` for each of the four models.
- `S1` (with the training table present):
  - `models/20251020_feature_engineering_params.pkl` — descriptor column list, scaling statistics and the fragment list
  - `models/20251214_best_model_<MODEL>.pkl` (XGBoost: `.json`)
  - `ROC_PR_5fold_1215.pdf`, `.tif`, `_new.png` — 600 dpi, 17.1 cm double-column width
  - `cv_result_5fold.pkl` — per-fold predictions and scores

## Notes

- All paths are resolved relative to each script, so the repository can be cloned anywhere.
- `models/20251214_best_model_XGBoost.json` stores the classifier only; it must be used together with `20251020_feature_engineering_params.pkl`, which holds the descriptor column list, the scaling statistics and the fragment list.
- The `.pkl` model files for SVM, MLP and RF already contain their preprocessing pipeline; pass raw features to `.predict_proba()` and do not rescale them manually.
- Software versions used in this study are those pinned in `requirements.txt` / `environment.yml` and are listed in the Methods section of the paper.

## Citation

See `CITATION.cff`, or cite the accompanying article.

## Contact

['Haina Zhang'], ['Fudan University'], ['23210720013@m.fudan.edu.cn']

