from pathlib import Path
import os
import h5py
import numpy as np
import pandas as pd

def extract_ecg_id_set(meta_csv_path):
    df = pd.read_csv(meta_csv_path)

    if "filename_lr" in df.columns:
        return set(df["filename_lr"].astype(str).apply(lambda x: os.path.basename(x).strip()))
    elif "ecg_id" in df.columns:
        sample_val = str(df["ecg_id"].iloc[0])
        if sample_val.endswith("_lr"):
            return set(df["ecg_id"].astype(str).str.strip())
        else:
            return set(df["ecg_id"].astype(int).apply(lambda x: f"{x:05d}_lr"))
    else:
        raise ValueError(
            f"Nie znaleziono kolumny filename_lr ani ecg_id w {meta_csv_path}. Dostępne: {list(df.columns)}")

def load_and_split_variant(tensor_filename, exclude_ids={"19299_lr"}):
    base_dir = Path(__file__).resolve().parent.parent
    tensor_path = base_dir / 'data' / 'processed' / tensor_filename

    with h5py.File(tensor_path, "r") as f:
        X = f["X"][:]
        y = f["y"][:]
        ecg_ids = np.char.strip(f["ecg_id"][:].astype(str))

    train_ids = extract_ecg_id_set(base_dir / 'data' / 'processed' / 'train_meta.csv') - exclude_ids
    val_ids = extract_ecg_id_set(base_dir / 'data' / 'processed' / 'val_meta.csv') - exclude_ids
    test_ids = extract_ecg_id_set(base_dir / 'data' / 'processed' / 'test_meta.csv') - exclude_ids

    train_mask = np.isin(ecg_ids, list(train_ids))
    val_mask = np.isin(ecg_ids, list(val_ids))
    test_mask = np.isin(ecg_ids, list(test_ids))

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    mean = X_train.mean(axis=(0, 1, 2), keepdims=True)
    std = X_train.std(axis=(0, 1, 2), keepdims=True) + 1e-8

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    print(f"[{tensor_filename}] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

if __name__ == "__main__":
    load_and_split_variant("tensor_mp_25.h5")
    load_and_split_variant("tensor_mp_50.h5")
    load_and_split_variant("tensor_omp_25.h5")
    load_and_split_variant("tensor_omp_50.h5")