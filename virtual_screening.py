#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Large-scale virtual screening with the four trained LC3 ligand models.

Input : compound library CSV (SMILES + PubChem CID)
Output: per-compound predictions and probabilities for each model

Paths are relative to the working directory; adjust DATA_FILE, MODEL_DIR and
OUT_FILE as needed.
"""

import os
import gc
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import pickle
from multiprocessing import Pool, cpu_count

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from xgboost import XGBClassifier


# =====================
# Paths (relative)
# =====================
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "cid-smiles.csv"
MODEL_DIR = BASE_DIR / "models"
OUT_FILE = BASE_DIR / "outputs" / "screening_results.csv"
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)


# =====================
# SMILES standardization
# =====================
def standardize_smiles(smiles, stereo=False, canon_tautomer=False,
                       add_hydrogens=True):
    """Standardize a SMILES string: cleanup, fragment parent, uncharge,
    optional tautomer canonicalization and hydrogen addition.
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
# Descriptor calculation
# =====================
def calc_desc_dict(mol):
    if mol is None:
        return {}
    return Descriptors.CalcMolDescriptors(mol)


# =====================
# Invalid-row checks
# =====================
def remove_invalid_rows_inf(arr):
    """Return a mask of rows containing inf or values outside float32."""
    if not isinstance(arr, np.ndarray):
        raise ValueError("Input must be a NumPy array")
    if arr.ndim != 2:
        raise ValueError("Array must be 2-dimensional")

    float32_min = np.finfo(np.float32).min
    float32_max = np.finfo(np.float32).max

    mask_inf = np.isinf(arr).any(axis=1)
    mask_range = (np.any(arr < float32_min, axis=1) |
                  np.any(arr > float32_max, axis=1))

    return mask_inf | mask_range


# =====================
# Parallel processing
# =====================
def parallel_mol_from_smiles(smiles_batch):
    return [Chem.MolFromSmiles(smiles) for smiles in smiles_batch]


def parallel_calc_desc(mols_batch):
    return [Descriptors.CalcMolDescriptors(mol) for mol in mols_batch]


def process_chunk(chunk, desc_dicts):
    """Align descriptors to the training-set columns, standardize with the
    training-set scaler, drop invalid rows, and run model prediction."""
    desc_df = pd.DataFrame(desc_dicts, columns=selected_desc_cols)

    # Standardize with training-set mean and standard deviation
    X_desc = (desc_df.values - scaler_mean) / scaler_std
    X = X_desc

    # Invalid-value handling
    mask_nan = np.isnan(X).any(axis=1)
    mask_inf = remove_invalid_rows_inf(X)
    valid_mask = ~(mask_nan | mask_inf)

    if not np.any(valid_mask):
        return None

    X = X[valid_mask]
    chunk = chunk[valid_mask].copy()

    for model_name, model in models.items():
        predictions = model.predict(X)
        probability = model.predict_proba(X)[:, 1]
        chunk[f'{model_name}_pred'] = predictions
        chunk[f'{model_name}_proba'] = probability

    return chunk


def parallel_process_chunk(chunk):
    # Parallel molecule parsing
    smiles_chunks = np.array_split(chunk['SMILES'].values,
                                   min(cpu_count(), len(chunk)))
    with Pool(cpu_count()) as pool:
        mol_chunks = pool.map(parallel_mol_from_smiles, smiles_chunks)

    mols_flat = [mol for batch in mol_chunks for mol in batch]
    chunk = chunk.iloc[:len(mols_flat)].copy()
    chunk['mol'] = mols_flat

    valid_mask = chunk['mol'].notna()
    chunk = chunk[valid_mask]
    if len(chunk) == 0:
        return None

    mols_list = chunk['mol'].tolist()

    # Parallel descriptor calculation
    mol_chunks = np.array_split(mols_list, min(cpu_count(), len(mols_list)))
    with Pool(cpu_count()) as pool:
        desc_chunks = pool.map(parallel_calc_desc, mol_chunks)

    desc_dicts = [desc for batch in desc_chunks for desc in batch]

    return process_chunk(chunk, desc_dicts)


# =====================
# Load models and parameters, run screening
# =====================
if __name__ == "__main__":

    # Feature-engineering parameters from training
    with open(MODEL_DIR / "feature_engineering_params.pkl", "rb") as f:
        params = pickle.load(f)
        selected_desc_cols = params["selected_desc_cols"]
        scaler_mean, scaler_std = params["scaler_params"]

    # Trained models
    model_MLP = joblib.load(MODEL_DIR / "best_model_MLP.pkl")
    model_RF = joblib.load(MODEL_DIR / "best_model_RF.pkl")
    model_SVM = joblib.load(MODEL_DIR / "best_model_SVM.pkl")
    model_XGB = XGBClassifier()
    model_XGB.load_model(str(MODEL_DIR / "best_model_XGBoost.json"))

    models = {
        'MLP': model_MLP,
        'RF': model_RF,
        'SVM': model_SVM,
        'XGBoost': model_XGB,
    }

    chunk_size = 100000
    batch_size = 10000

    for chunk in pd.read_csv(DATA_FILE, header=0, chunksize=chunk_size,
                             usecols=['SMILES', 'PubChem_cid']):
        results = []

        for i in range(0, len(chunk), batch_size):
            sub_chunk = chunk.iloc[i: i + batch_size].copy()
            processed = parallel_process_chunk(sub_chunk)
            if processed is not None:
                results.append(processed)
            del sub_chunk

        if results:
            final_chunk = pd.concat(results, ignore_index=True)
            final_chunk.to_csv(
                OUT_FILE, mode='a', index=False,
                header=not os.path.exists(OUT_FILE))
            del final_chunk, results
            gc.collect()



