from pathlib import Path
import h5py
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
TENSOR_PATH = BASE_DIR / "data" / "processed" / "tensor_omp_25.h5"
EXCLUDE_IDS = {"19299_lr"}
CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
ARTIFACT_COLS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]

def find_ptbxl_database():
    candidates = [
        BASE_DIR / "data" / "raw" / "ptbxl_database.csv",
        BASE_DIR / "data" / "processed" / "ptbxl_database.csv",
        BASE_DIR / "data" / "ptbxl_database.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    found = list(BASE_DIR.rglob("ptbxl_database.csv"))
    if found:
        return found[0]
    raise FileNotFoundError(
        "Nie znaleziono pliku ptbxl_database.csv w katalogu projektu. "
        "Umieść go w data/raw/ptbxl_database.csv lub podaj ścieżkę ręcznie."
    )

def summarize_group(df, col_name, top_n=15):
    rows = []
    total = len(df)
    for val, sub in df.groupby(col_name, dropna=False):
        label = "BRAK (NaN)" if pd.isna(val) else str(val)
        row = {
            col_name: label,
            "n_records": len(sub),
            "pct_total": round(100.0 * len(sub) / total, 2),
            "n_patients": sub["patient_id"].nunique(),
        }
        for c in CLASS_NAMES:
            row[c] = int(sub[c].sum())
        rows.append(row)
    res = pd.DataFrame(rows).sort_values("n_records", ascending=False)
    return res.head(top_n)

def main():
    db_path = find_ptbxl_database()
    print(f"Wczytano bazę metadanych: {db_path}")

    with h5py.File(TENSOR_PATH, "r") as f:
        tensor_ids = np.char.strip(f["ecg_id"][:].astype(str))
        y_all = f["y"][:]

    keep_mask = ~np.isin(tensor_ids, list(EXCLUDE_IDS))
    tensor_ids = tensor_ids[keep_mask]
    y_all = y_all[keep_mask]

    df_tensor = pd.DataFrame({"ecg_id_str": tensor_ids})
    for i, cls in enumerate(CLASS_NAMES):
        df_tensor[cls] = y_all[:, i].astype(int)

    df_db = pd.read_csv(db_path)
    df_db["ecg_id_str"] = df_db["ecg_id"].astype(int).astype(str).str.zfill(5) + "_lr"

    df = df_tensor.merge(df_db, on="ecg_id_str", how="left")
    missing_meta = df["patient_id"].isna().sum()
    print(f"Połączono rekordy: {len(df)} | Brak dopasowania w ptbxl_database.csv: {missing_meta}\n")

    print("=" * 85)
    print("1. ROZKŁAD APARATÓW EKG (device) — potencjalny podział Leave-Device-Out")
    print("=" * 85)
    print(summarize_group(df, "device", top_n=20).to_string(index=False))

    multi_dev_pat = (df.groupby("patient_id")["device"].nunique() > 1).sum()
    print(f"\nPacjenci z nagraniami na >1 aparacie: {multi_dev_pat} (na {df['patient_id'].nunique()} pacjentów)")

    print("\n" + "=" * 85)
    print("2. ROZKŁAD PLACÓWEK (site, top 20) — potencjalny podział Leave-Site-Out")
    print("=" * 85)
    print(f"Łączna liczba unikalnych placówek (site): {df['site'].nunique(dropna=True)}")
    print(summarize_group(df, "site", top_n=20).to_string(index=False))

    multi_site_pat = (df.groupby("patient_id")["site"].nunique() > 1).sum()
    print(f"\nPacjenci z nagraniami w >1 placówce: {multi_site_pat} (na {df['patient_id'].nunique()} pacjentów)")

    df_f10 = df[df["strat_fold"] == 10].copy()
    print("\n" + "=" * 85)
    print(f"3. ARTEFAKTY SYGNAŁOWE W FOLDZIE 10 (N = {len(df_f10)}) — pod Audyt 5A")
    print("=" * 85)
    any_art = pd.Series(False, index=df_f10.index)
    for col in ARTIFACT_COLS:
        if col in df_f10.columns:
            has_art = df_f10[col].notna() & (df_f10[col].astype(str).str.strip() != "")
            any_art = any_art | has_art
            print(f"  {col:22s}: {int(has_art.sum()):4d} ({100.0 * has_art.mean():.1f}%)")
    print(f"  {'DOWOLNY ARTEFAKT':22s}: {int(any_art.sum()):4d} ({100.0 * any_art.mean():.1f}%)")
    print(f"  {'CZYSTE SYGNAŁY':22s}: {int((~any_art).sum()):4d} ({100.0 * (~any_art).mean():.1f}%)")

    print("\n" + "=" * 85)
    print(f"4. GRUPY WIEKOWE I PŁEĆ W FOLDZIE 10 (N = {len(df_f10)}) — pod Audyt 5A")
    print("=" * 85)
    ages = pd.to_numeric(df_f10["age"], errors="coerce")
    ages = ages.where((ages >= 1) & (ages <= 120), np.nan)
    df_f10["age_group"] = pd.cut(
        ages,
        bins=[0, 44.9, 59.9, 74.9, 120],
        labels=["<45 lat", "45-59 lat", "60-74 lat", ">=75 lat"],
    )
    print(summarize_group(df_f10, "age_group", top_n=10).to_string(index=False))
    print("\nRozkład płci w Foldzie 10:")
    print(summarize_group(df_f10, "sex", top_n=5).to_string(index=False))

if __name__ == "__main__":
    main()
