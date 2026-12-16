from pathlib import Path
import h5py
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
TENSOR_PATH = DATA_DIR / "tensor_omp_25.h5"
EXCLUDE_IDS = {"19299_lr"}
CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]

def main():
    with h5py.File(TENSOR_PATH, "r") as f:
        ids_raw = np.char.strip(f["ecg_id"][:].astype(str))
        y_raw = f["y"][:]

    keep_mask = ~np.isin(ids_raw, list(EXCLUDE_IDS))
    ids_clean = ids_raw[keep_mask]
    y_clean = y_raw[keep_mask]

    df_y = pd.DataFrame(y_clean.astype(int), columns=CLASS_NAMES)
    df_y["ecg_id"] = ids_clean

    splits = {}
    for split_name, fname in [
        ("Train (foldy 1–8)", "train_meta.csv"),
        ("Val (fold 9)", "val_meta.csv"),
        ("Test (fold 10)", "test_meta.csv"),
    ]:
        df_m = pd.read_csv(DATA_DIR / fname, low_memory=False)
        formatted_ids = df_m["ecg_id"].astype(int).astype(str).str.zfill(5) + "_lr"
        splits[split_name] = set(formatted_ids) - EXCLUDE_IDS

    rows = []
    total_n = len(ids_clean)

    for split_name, s_ids in splits.items():
        sub = df_y[df_y["ecg_id"].isin(s_ids)]
        n = len(sub)
        row = {
            "Podzbiór": split_name,
            "Liczba badań": n,
            "Udział [%]": round(100.0 * n / total_n, 1),
        }
        for cls in CLASS_NAMES:
            cnt = int(sub[cls].sum())
            row[cls] = f"{cnt} ({100.0 * cnt / n:.1f}%)" if n > 0 else "0 (0.0%)"
        rows.append(row)

    tot_row = {
        "Podzbiór": "Razem (po czyszczeniu)",
        "Liczba badań": total_n,
        "Udział [%]": 100.0,
    }
    for cls in CLASS_NAMES:
        cnt = int(df_y[cls].sum())
        tot_row[cls] = f"{cnt} ({100.0 * cnt / total_n:.1f}%)"
    rows.append(tot_row)

    df_out = pd.DataFrame(rows)
    out_csv = DATA_DIR / "dataset_summary_mp25.csv"
    df_out.to_csv(out_csv, index=False)

    print("\n--- Charakterystyka zbioru po czyszczeniu i podziale ---")
    print(df_out.to_string(index=False))
    print(f"\nZapisano tabelę do: {out_csv}")

if __name__ == "__main__":
    main()
