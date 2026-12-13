from pathlib import Path
import os
import h5py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def normalize_ecg_id_series(df, source_name=""):
    if "filename_lr" in df.columns:
        return df["filename_lr"].astype(str).apply(lambda x: os.path.basename(x).strip())
    elif "ecg_id" in df.columns:
        sample_val = str(df["ecg_id"].iloc[0]).strip()
        if sample_val.endswith("_lr"):
            return df["ecg_id"].astype(str).str.strip()
        else:
            return df["ecg_id"].astype(int).apply(lambda x: f"{x:05d}_lr")
    else:
        raise ValueError(
            f"Nie znaleziono kolumny filename_lr ani ecg_id w {source_name}. Dostępne: {list(df.columns)}"
        )

def load_meta_lookup(meta_csv_path):
    df = pd.read_csv(meta_csv_path, low_memory=False)
    df["ecg_id_key"] = normalize_ecg_id_series(df, str(meta_csv_path))
    df = df.drop_duplicates(subset=["ecg_id_key"]).set_index("ecg_id_key")
    return df[["age", "sex"]].copy()

def clean_age_series(series):
    age = pd.to_numeric(series, errors="coerce").astype(np.float64)
    age = age.mask(age <= 0, np.nan)
    age = age.mask(age >= 100, 90.0)
    return age

def extract_aligned_meta(meta_df, target_ecg_ids, split_name):
    missing = [eid for eid in target_ecg_ids if eid not in meta_df.index]
    if missing:
        raise KeyError(
            f"Brak {len(missing)} rekordów z tensora w {split_name}_meta.csv (np. {missing[:5]})."
        )
    return meta_df.loc[target_ecg_ids].copy()

def load_and_split_multimodal_variant(tensor_filename, exclude_ids={"19299_lr"}):
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data" / "processed"
    tensor_path = data_dir / tensor_filename

    with h5py.File(tensor_path, "r") as f:
        X = f["X"][:]
        y = f["y"][:]
        ecg_ids = np.char.strip(f["ecg_id"][:].astype(str))

    train_meta_df = load_meta_lookup(data_dir / "train_meta.csv")
    val_meta_df = load_meta_lookup(data_dir / "val_meta.csv")
    test_meta_df = load_meta_lookup(data_dir / "test_meta.csv")

    train_ids = set(train_meta_df.index) - exclude_ids
    val_ids = set(val_meta_df.index) - exclude_ids
    test_ids = set(test_meta_df.index) - exclude_ids

    train_mask = np.isin(ecg_ids, list(train_ids))
    val_mask = np.isin(ecg_ids, list(val_ids))
    test_mask = np.isin(ecg_ids, list(test_ids))

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    mean = X_train.mean(axis=(0, 1, 2), keepdims=True)
    std = X_train.std(axis=(0, 1, 2), keepdims=True) + 1e-8

    X_train = ((X_train - mean) / std).astype(np.float32)
    X_val = ((X_val - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)

    meta_tr = extract_aligned_meta(train_meta_df, ecg_ids[train_mask], "train")
    meta_va = extract_aligned_meta(val_meta_df, ecg_ids[val_mask], "val")
    meta_te = extract_aligned_meta(test_meta_df, ecg_ids[test_mask], "test")

    age_tr = clean_age_series(meta_tr["age"])
    age_va = clean_age_series(meta_va["age"])
    age_te = clean_age_series(meta_te["age"])

    age_median = float(age_tr.median())
    age_tr = age_tr.fillna(age_median)
    age_va = age_va.fillna(age_median)
    age_te = age_te.fillna(age_median)

    age_scaler = StandardScaler()
    age_tr_sc = age_scaler.fit_transform(age_tr.values.reshape(-1, 1)).astype(np.float32)
    age_va_sc = age_scaler.transform(age_va.values.reshape(-1, 1)).astype(np.float32)
    age_te_sc = age_scaler.transform(age_te.values.reshape(-1, 1)).astype(np.float32)

    sex_tr = pd.to_numeric(meta_tr["sex"], errors="coerce")
    sex_va = pd.to_numeric(meta_va["sex"], errors="coerce")
    sex_te = pd.to_numeric(meta_te["sex"], errors="coerce")

    sex_mode = float(sex_tr.mode().iloc[0])
    sex_tr_arr = sex_tr.fillna(sex_mode).values.reshape(-1, 1).astype(np.float32)
    sex_va_arr = sex_va.fillna(sex_mode).values.reshape(-1, 1).astype(np.float32)
    sex_te_arr = sex_te.fillna(sex_mode).values.reshape(-1, 1).astype(np.float32)

    X_meta_train = np.hstack([age_tr_sc, sex_tr_arr])
    X_meta_val = np.hstack([age_va_sc, sex_va_arr])
    X_meta_test = np.hstack([age_te_sc, sex_te_arr])

    print(
        f"[{tensor_filename}] "
        f"Train: X={X_train.shape}, meta={X_meta_train.shape} | "
        f"Val: X={X_val.shape}, meta={X_meta_val.shape} | "
        f"Test: X={X_test.shape}, meta={X_meta_test.shape} | "
        f"Age(train) mean={age_scaler.mean_[0]:.2f}, std={age_scaler.scale_[0]:.2f}"
    )

    return (
        ((X_train, X_meta_train), y_train),
        ((X_val, X_meta_val), y_val),
        ((X_test, X_meta_test), y_test),
    )


def verify_label_order(tensor_filename="tensor_mp_25.h5"):
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data" / "processed"

    with h5py.File(data_dir / tensor_filename, "r") as f:
        y_h5 = f["y"][:].astype(int)
        ecg_ids = np.char.strip(f["ecg_id"][:].astype(str))

    df_lbl = pd.read_csv(data_dir / "etykiety_multilabel_clean.csv", low_memory=False)
    df_lbl["ecg_id_key"] = normalize_ecg_id_series(df_lbl, "etykiety_multilabel_clean.csv")
    df_lbl = df_lbl.drop_duplicates(subset=["ecg_id_key"]).set_index("ecg_id_key").loc[ecg_ids]

    candidates = {
        "CSV_ORDER [NORM, MI, STTC, CD, HYP]": ["NORM", "MI", "STTC", "CD", "HYP"],
        "ALPHA_ORDER [CD, HYP, MI, NORM, STTC]": ["CD", "HYP", "MI", "NORM", "STTC"],
    }

    print(f"\n[WERYFIKACJA KOLEJNOŚCI ETYKIET w {tensor_filename}]")
    for label, cols in candidates.items():
        y_csv = df_lbl[cols].values.astype(int)
        exact_match = np.array_equal(y_h5, y_csv)
        acc = float(np.mean(y_h5 == y_csv)) * 100.0
        print(f"  {label}: 100% zgodności = {exact_match} (zgodność bitowa: {acc:.2f}%)")

if __name__ == "__main__":
    load_and_split_multimodal_variant("tensor_mp_25.h5")
    load_and_split_multimodal_variant("tensor_omp_25.h5")
    verify_label_order("tensor_mp_25.h5")
    verify_label_order("tensor_omp_25.h5")
