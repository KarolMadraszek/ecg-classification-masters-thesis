import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

EXPECTED_SHAPES = {
    "train": 17082,
    "val": 2146,
    "test": 2158,
}

def inspect_raw_split(df, name):
    age_num = pd.to_numeric(df["age"], errors="coerce")
    sex_num = pd.to_numeric(df["sex"], errors="coerce")

    n_rows = len(df)
    age_nan = int(age_num.isna().sum())
    age_hipaa = int((age_num >= 100).sum())
    age_nonpos = int((age_num <= 0).sum())
    sex_nan = int(sex_num.isna().sum())
    sex_vals = sorted(sex_num.dropna().unique().tolist())

    print(f"\n[{name.upper()}] Liczba wierszy: {n_rows} (oczekiwano: {EXPECTED_SHAPES[name]})")
    print(
        f"  age -> NaN: {age_nan} | >=100 (HIPAA/outlier): {age_hipaa} | <=0: {age_nonpos} | "
        f"min: {age_num.min()} | max: {age_num.max()}"
    )
    print(f"  sex -> NaN: {sex_nan} | unikalne wartości: {sex_vals}")

    return {
        "n_rows": n_rows,
        "matches_expected_rows": n_rows == EXPECTED_SHAPES[name],
        "age_nan": age_nan,
        "age_hipaa_ge_100": age_hipaa,
        "age_nonpos": age_nonpos,
        "age_raw_min": float(age_num.min()) if not age_num.isna().all() else None,
        "age_raw_max": float(age_num.max()) if not age_num.isna().all() else None,
        "sex_nan": sex_nan,
        "sex_unique_values": [float(v) for v in sex_vals],
    }


def check_alignment_with_main_csv(df_train, df_val, df_test):
    main_csv = DATA_DIR / "etykiety_multilabel_clean.csv"
    if not main_csv.exists():
        print("\n[INFO] Brak pliku etykiety_multilabel_clean.csv — pominięto test zgodności ecg_id.")
        return None

    df_all = pd.read_csv(main_csv, low_memory=False)
    print(f"\n[WERYFIKACJA ZGODNOŚCI] etykiety_multilabel_clean.csv: {len(df_all)} wierszy")

    if "strat_fold" in df_all.columns and "ecg_id" in df_all.columns and "ecg_id" in df_train.columns:
        tr_all = df_all[df_all["strat_fold"].isin(range(1, 9))]["ecg_id"].values
        va_all = df_all[df_all["strat_fold"] == 9]["ecg_id"].values
        te_all = df_all[df_all["strat_fold"] == 10]["ecg_id"].values

        tr_ok = len(tr_all) == len(df_train) and np.array_equal(tr_all, df_train["ecg_id"].values)
        va_ok = len(va_all) == len(df_val) and np.array_equal(va_all, df_val["ecg_id"].values)
        te_ok = len(te_all) == len(df_test) and np.array_equal(te_all, df_test["ecg_id"].values)

        print(f"  Zgodność kolejności ecg_id (train / val / test): {tr_ok} / {va_ok} / {te_ok}")
        return {"train_ecg_id_exact": bool(tr_ok), "val_ecg_id_exact": bool(va_ok), "test_ecg_id_exact": bool(te_ok)}

    print("  [UWAGA] Brak kolumny strat_fold lub ecg_id — sprawdź ręcznie kolejność w split_and_scale_mp.py.")
    return None


def clean_age_series(series):
    age = pd.to_numeric(series, errors="coerce").astype(np.float64)
    age = age.mask(age <= 0, np.nan)
    age = age.mask(age >= 100, 90.0)
    return age

def main():
    train_path = DATA_DIR / "train_meta.csv"
    val_path = DATA_DIR / "val_meta.csv"
    test_path = DATA_DIR / "test_meta.csv"

    df_train = pd.read_csv(train_path, low_memory=False)
    df_val = pd.read_csv(val_path, low_memory=False)
    df_test = pd.read_csv(test_path, low_memory=False)

    print("=" * 70)
    print("DIAGNOSTYKA SUROWYCH METADANYCH (age, sex) — ITERACJA 4")
    print("=" * 70)

    report = {
        "raw_stats": {
            "train": inspect_raw_split(df_train, "train"),
            "val": inspect_raw_split(df_val, "val"),
            "test": inspect_raw_split(df_test, "test"),
        }
    }

    report["alignment_check"] = check_alignment_with_main_csv(df_train, df_val, df_test)

    for name, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        if len(df) != EXPECTED_SHAPES[name]:
            raise ValueError(
                f"Niezgodność liczby wierszy w {name}_meta.csv ({len(df)}) "
                f"względem tensora ({EXPECTED_SHAPES[name]})! "
                "Sprawdź sposób podziału w src/split_and_scale_mp.py."
            )

    age_train = clean_age_series(df_train["age"])
    age_val = clean_age_series(df_val["age"])
    age_test = clean_age_series(df_test["age"])

    train_age_median = float(age_train.median())
    age_train = age_train.fillna(train_age_median)
    age_val = age_val.fillna(train_age_median)
    age_test = age_test.fillna(train_age_median)

    scaler = StandardScaler()
    age_train_sc = scaler.fit_transform(age_train.values.reshape(-1, 1)).astype(np.float32)
    age_val_sc = scaler.transform(age_val.values.reshape(-1, 1)).astype(np.float32)
    age_test_sc = scaler.transform(age_test.values.reshape(-1, 1)).astype(np.float32)

    sex_train = pd.to_numeric(df_train["sex"], errors="coerce")
    sex_val = pd.to_numeric(df_val["sex"], errors="coerce")
    sex_test = pd.to_numeric(df_test["sex"], errors="coerce")

    train_sex_mode = float(sex_train.mode().iloc[0])
    sex_train = sex_train.fillna(train_sex_mode).values.reshape(-1, 1).astype(np.float32)
    sex_val = sex_val.fillna(train_sex_mode).values.reshape(-1, 1).astype(np.float32)
    sex_test = sex_test.fillna(train_sex_mode).values.reshape(-1, 1).astype(np.float32)

    X_meta_train = np.hstack([age_train_sc, sex_train])
    X_meta_val = np.hstack([age_val_sc, sex_val])
    X_meta_test = np.hstack([age_test_sc, sex_test])

    np.save(DATA_DIR / "meta_train_v4.npy", X_meta_train)
    np.save(DATA_DIR / "meta_val_v4.npy", X_meta_val)
    np.save(DATA_DIR / "meta_test_v4.npy", X_meta_test)

    report["preprocessing_params"] = {
        "train_age_median_imputed": round(train_age_median, 2),
        "age_scaler_mean": round(float(scaler.mean_[0]), 4),
        "age_scaler_std": round(float(scaler.scale_[0]), 4),
        "train_sex_mode_imputed": train_sex_mode,
        "output_shapes": {
            "train": list(X_meta_train.shape),
            "val": list(X_meta_val.shape),
            "test": list(X_meta_test.shape),
        },
        "nan_after_cleaning": {
            "train": int(np.isnan(X_meta_train).sum()),
            "val": int(np.isnan(X_meta_val).sum()),
            "test": int(np.isnan(X_meta_test).sum()),
        },
    }

    report_path = DATA_DIR / "meta_cleaning_report_v4.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print("PODSUMOWANIE PO CZYSZCZENIU I SKALOWANIU")
    print("=" * 70)
    print(f"Mediana wieku (train): {train_age_median:.1f} lat")
    print(f"StandardScaler (train): mean = {scaler.mean_[0]:.2f}, std = {scaler.scale_[0]:.2f}")
    print(f"Zapisano tablice: meta_train_v4.npy {X_meta_train.shape}, meta_val_v4.npy {X_meta_val.shape}, meta_test_v4.npy {X_meta_test.shape}")
    print(f"Zapisano raport JSON: {report_path}")

if __name__ == "__main__":
    main()
