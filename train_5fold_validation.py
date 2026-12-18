#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nested 5-fold cross-validation and grid search for the LC3 ligand prediction
models (RF, SVM, MLP, XGBoost), with ROC/PR curve plotting.

Input:  training dataset (SMILES + binder/non-binder labels)
Output: feature-engineering parameters, tuned final models, CV scores and
        ROC/PR figures.

Paths are relative to the working directory; adjust DATA_FILE and OUT_DIR as
needed.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import pickle

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             make_scorer, precision_recall_curve, roc_curve)
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

import matplotlib.pyplot as plt


# =====================
# Paths (relative)
# =====================
DATA_FILE = Path("data/train_dataset_OIRD.xlsx")
OUT_DIR = Path("outputs")
FIG_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =====================
# SMILES standardization
# =====================
def standardize_smiles(smiles, stereo=False, canon_tautomer=False,
                       add_hydrogens=True):
    """Standardize a SMILES string: cleanup, fragment parent, uncharge,
    optional tautomer canonicalization and hydrogen addition.

    Parameters
    ----------
    stereo : bool
        Keep stereochemistry if True; ignore it if False.
    canon_tautomer : bool
        Canonicalize tautomer if True.
    add_hydrogens : bool
        Add explicit hydrogens if True.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)

        clean_mol = rdMolStandardize.Cleanup(mol)
        clean_mol = rdMolStandardize.FragmentParent(clean_mol)

        uncharger = rdMolStandardize.Uncharger()
        clean_mol = uncharger.uncharge(clean_mol)

        if canon_tautomer:
            te = rdMolStandardize.TautomerEnumerator()
            clean_mol = te.Canonicalize(clean_mol)

        if add_hydrogens:
            clean_mol = Chem.AddHs(clean_mol)
            Chem.SanitizeMol(clean_mol)

        return Chem.MolToSmiles(clean_mol, isomericSmiles=stereo)

    except Exception as e:
        print(f"Error processing SMILES {smiles}: {e}")
        return None


# =====================
# Data loading and preprocessing
# =====================
dataset = pd.read_excel(DATA_FILE, header=0)
dataset = dataset.rename(columns={'canonical_smiles': 'smiles',
                                   'activity': 'labels'})

dataset['standardized_smiles'] = dataset['smiles'].apply(
    standardize_smiles, args=(False, False, True))
dataset = dataset.dropna(subset=['standardized_smiles']).reset_index(drop=True)

# SMILES -> mol
dataset['mol'] = dataset['standardized_smiles'].apply(Chem.MolFromSmiles)
dataset = dataset[dataset['mol'].notna()].reset_index(drop=True)


# =====================
# 2D molecular descriptors
# =====================
def calc_desc_dict(mol):
    if mol is None:
        return {}
    return Descriptors.CalcMolDescriptors(mol)


desc_dicts = dataset['mol'].apply(calc_desc_dict)
desc_df = pd.DataFrame(desc_dicts.tolist())

# Drop columns that are entirely empty or constant (all zero)
desc_df = desc_df.dropna(axis=1, how='all').loc[:, (desc_df != 0).any(axis=0)]

X_desc = desc_df.values

# Low-variance filter and standardization
vt = VarianceThreshold()
X_desc = vt.fit_transform(X_desc)
scaler = StandardScaler()
X_desc = scaler.fit_transform(X_desc)


# =====================
# Persist feature-engineering parameters for virtual screening
# =====================
selected_desc_cols = desc_df.columns[vt.get_support()].tolist()
scaler_params = (scaler.mean_, scaler.var_ ** 0.5)

with open(OUT_DIR / "feature_engineering_params.pkl", "wb") as f:
    pickle.dump({
        "selected_desc_cols": selected_desc_cols,
        "scaler_params": scaler_params,
    }, f)


# =====================
# Feature matrix and labels
# =====================
X = X_desc
y = dataset['labels'].values


# =====================
# Model grids and pipelines
# =====================
rf_param = {
    'clf__n_estimators': [200, 400, 600, 800],
    'clf__max_depth': [6, 10, 14, 18, None],
    'clf__min_samples_split': [2, 5, 10],
    'clf__min_samples_leaf': [1, 2, 4],
    'clf__max_features': ['sqrt', 'log2', 0.6, 0.8],
}
RF = {'pipe': Pipeline([('scaler', StandardScaler()),
                        ('clf', RandomForestClassifier(random_state=42))]),
      'grid': rf_param}

svm_param = {
    'clf__C': [0.1, 1, 10, 100],
    'clf__gamma': ['scale', 'auto', 0.01, 0.1, 1],
    'clf__class_weight': [None, 'balanced'],
}
SVM = {'pipe': Pipeline([('scaler', StandardScaler()),
                         ('clf', svm.SVC(kernel='rbf', probability=True,
                                         random_state=42))]),
       'grid': svm_param}

mlp_param = {
    'clf__hidden_layer_sizes': [(64,), (128,), (64, 64), (128, 64)],
    'clf__activation': ['relu', 'tanh'],
    'clf__alpha': [1e-4, 1e-3, 1e-2],
    'clf__learning_rate_init': [0.001, 0.0001],
}
MLP = {'pipe': Pipeline([('scaler', StandardScaler()),
                         ('clf', MLPClassifier(max_iter=500,
                                               early_stopping=True,
                                               random_state=42))]),
       'grid': mlp_param}

XGBoost_param = {
    'clf__max_depth': [4, 6, 8],
    'clf__learning_rate': [0.05, 0.1, 0.2],
    'clf__n_estimators': [200, 300, 500],
    'clf__subsample': [0.7, 0.8, 1.0],
    'clf__colsample_bytree': [0.7, 0.8, 1.0],
    'clf__reg_alpha': [0, 0.1, 1],
    'clf__reg_lambda': [0, 0.1, 1],
}
XGBoost = {'pipe': Pipeline([('scaler', StandardScaler()),
                             ('clf', XGBClassifier(random_state=42,
                                                    eval_metric='logloss'))]),
           'grid': XGBoost_param}

PARAM_DICT = {'RF': RF, 'SVM': SVM, 'MLP': MLP, 'XGBoost': XGBoost}


# =====================
# Nested 5-fold CV + grid search
# =====================
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scorer = make_scorer(average_precision_score)

scores = {m: {'auprc': [], 'AUC': [], 'best_params': []}
          for m in PARAM_DICT}

cv_data = {m: {'y_true': [], 'y_prob': []} for m in PARAM_DICT}

for model_name in ['SVM', 'MLP', 'RF', 'XGBoost']:
    print(f'\n===== {model_name} validation =====')

    for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X, y), 1):
        print(f'\n===== Outer Fold {fold}/5 =====')
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        inner_cv = StratifiedKFold(n_splits=5, shuffle=True,
                                   random_state=fold)

        grid = GridSearchCV(
            PARAM_DICT[model_name]['pipe'],
            PARAM_DICT[model_name]['grid'],
            cv=inner_cv,
            scoring=scorer,
            n_jobs=-1,
            verbose=1,
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        prob_val = best_model.predict_proba(X_val)[:, 1]
        auprc = average_precision_score(y_val, prob_val)
        AUC = roc_auc_score(y_val, prob_val)

        scores[model_name]['auprc'].append(auprc)
        scores[model_name]['AUC'].append(AUC)
        scores[model_name]['best_params'].append(grid.best_params_)

        cv_data[model_name]['y_true'].append(y_val)
        cv_data[model_name]['y_prob'].append(prob_val)

        print(f'Fold {fold}  best AUPRC = {auprc:.4f}')
        print(f'Fold {fold}  ROC-AUC = {AUC:.4f}')
        print(f'Fold {fold}  best params = {grid.best_params_}')

    print(f'\n===== {model_name} nested CV results =====')
    print(f"Mean AUPRC = {np.mean(scores[model_name]['auprc']):.4f} "
          f"± {np.std(scores[model_name]['auprc']):.4f}")
    print(f"Mean AUC = {np.mean(scores[model_name]['AUC']):.4f} "
          f"± {np.std(scores[model_name]['AUC']):.4f}")

    # Final grid search on the complete dataset
    final_grid = GridSearchCV(PARAM_DICT[model_name]['pipe'],
                              PARAM_DICT[model_name]['grid'],
                              cv=5, scoring=scorer, n_jobs=-1)
    final_grid.fit(X, y)
    print('Final best parameters:', final_grid.best_params_)
    final_model = final_grid.best_estimator_

    if model_name == 'XGBoost':
        xgb_final = final_model.named_steps['clf']
        xgb_final.save_model(OUT_DIR / f"best_model_{model_name}.json")
    else:
        joblib.dump(final_model,
                    OUT_DIR / f"best_model_{model_name}.pkl")


# =====================
# ROC and PR curves
# =====================
color_map = {
    "SVM": "#1f77b4",
    "MLP": "#ff7f0e",
    "RF": "#2ca02c",
    "XGBoost": "#d62728",
}

mean_auc = {m: np.mean(scores[m]["AUC"]) for m in scores}
mean_auprc = {m: np.mean(scores[m]["auprc"]) for m in scores}

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

W_CM, H_CM = 17.1, 7.5
DPI = 600

fig, (ax1, ax2) = plt.subplots(1, 2,
                               figsize=(W_CM / 2.54, H_CM / 2.54))

# ---------- (a) ROC ----------
ax1.plot([0, 1], [0, 1], "k--", lw=0.6, zorder=0)
h_roc, lab_roc = [], []
for m in ["SVM", "MLP", "RF", "XGBoost"]:
    y_true = np.concatenate(cv_data[m]["y_true"])
    y_prob = np.concatenate(cv_data[m]["y_prob"])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    l, = ax1.plot(fpr, tpr, color=color_map[m], lw=0.8)
    h_roc.append(l)
    lab_roc.append(f"{m} (AUC={mean_auc[m]:.4f})")

ax1.set_title("5-Fold CV ROC Curves")
ax1.set_xlabel("False Positive Rate (1 - Specificity)")
ax1.set_ylabel("True Positive Rate (Sensitivity)")
ax1.set_xlim(-0.001, 1.001)
ax1.set_ylim(-0.001, 1.001)
leg1 = ax1.legend(h_roc, lab_roc, loc="lower right", handlelength=1.6,
                   borderpad=0.3, labelspacing=0.25, frameon=True,
                   framealpha=1.0, edgecolor="0.7")
leg1.get_frame().set_linewidth(0.5)
ax1.text(-0.13, 1.02, "(a)", transform=ax1.transAxes, fontsize=8,
         fontweight="bold", ha="left", va="bottom")

# ---------- (b) PRC ----------
h_pr, lab_pr, all_labels = [], [], []
for m in ["SVM", "MLP", "RF", "XGBoost"]:
    y_true = np.concatenate(cv_data[m]["y_true"])
    y_prob = np.concatenate(cv_data[m]["y_prob"])
    all_labels.append(y_true)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    l, = ax2.plot(rec, prec, color=color_map[m], lw=0.8)
    h_pr.append(l)
    lab_pr.append(f"{m} (AUPRC={mean_auprc[m]:.4f})")

rand_pr = np.mean(np.concatenate(all_labels))
lr = ax2.axhline(y=rand_pr, linestyle="--", c="#888888", lw=0.6)
h_pr.append(lr)
lab_pr.append(f"Random (AUPRC={rand_pr:.4f})")

ax2.set_title("5-Fold CV Precision-Recall Curves")
ax2.set_xlabel("Recall (Sensitivity)")
ax2.set_ylabel("Precision")
ax2.set_xlim(-0.001, 1.001)
ax2.set_ylim(-0.001, 1.001)
leg2 = ax2.legend(h_pr, lab_pr, loc="upper right", handlelength=1.6,
                  borderpad=0.3, labelspacing=0.25, frameon=True,
                  framealpha=1.0, edgecolor="0.7")
leg2.get_frame().set_linewidth(0.5)
ax2.text(-0.13, 1.02, "(b)", transform=ax2.transAxes, fontsize=8,
         fontweight="bold", ha="left", va="bottom")

plt.tight_layout()

fig.savefig(FIG_DIR / "ROC_PR_5fold.pdf", dpi=DPI,
            facecolor="white", bbox_inches="tight")
fig.savefig(FIG_DIR / "ROC_PR_5fold.tif", dpi=DPI,
            facecolor="white", bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(FIG_DIR / "ROC_PR_5fold.png", dpi=DPI,
            facecolor="white", bbox_inches="tight")
plt.close(fig)


# =====================
# Save CV results
# =====================
save_dict = {"cv_data": cv_data, "scores": scores}
with open(OUT_DIR / "cv_result_5fold.pkl", "wb") as f:
    pickle.dump(save_dict, f)

np.savez(OUT_DIR / "cv_result_5fold.npz",
         cv_data=cv_data, scores=scores)
print("Cross-validation results saved.")


