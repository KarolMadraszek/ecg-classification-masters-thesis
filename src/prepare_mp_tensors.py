from pathlib import Path
import os
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

FEATURE_COLS = [
    "position",
    "frequency",
    "scale",
    "energy",
    "phase_sin",
    "phase_cos",
]
LABEL_COLS = ["NORM", "MI", "STTC", "CD", "HYP"]

WARIANTY = [
    ("mp_25atoms.h5", 25, "tensor_mp_25.h5"),
    ("mp_50atoms.h5", 50, "tensor_mp_50.h5"),
    ("omp_25atoms.h5", 25, "tensor_omp_25.h5"),
    ("omp_50atoms.h5", 50, "tensor_omp_50.h5"),
]

def load_h5_columns(h5_path):
    cols_to_load = ["ecg_id", "channel_id", "atom_number"] + FEATURE_COLS
    data = {}

    with h5py.File(h5_path, "r") as f:
        root_key = list(f.keys())[0]
        obj = f[root_key]

        for col in tqdm(cols_to_load, desc="  ↳ Wczytywanie kolumn H5", leave=False):
            if isinstance(obj, h5py.Group):
                data[col] = obj[col][:]
            elif isinstance(obj, h5py.Dataset):
                data[col] = obj[col]
            else:
                raise ValueError(f"Nieznany format obiektu HDF5: {type(obj)}")

    if data["ecg_id"].dtype.kind in ("S", "O", "U"):
        data["ecg_id"] = np.char.strip(data["ecg_id"].astype(str))

    return data

def process_variant(raw_filename, n_atoms, out_filename, df_labels):
    base_dir = Path(__file__).resolve().parent.parent
    in_path = base_dir / 'data' / 'raw' / "mp_omp" / raw_filename
    out_path = base_dir / 'data' / 'processed' / out_filename

    if os.path.exists(out_path):
        tqdm.write(f"⏭ [JUŻ ISTNIEJE] Pominięto gotowy plik: {out_path}")
        return

    if not os.path.exists(in_path):
        print(f"[POMINIĘTO] Brak pliku: {in_path}")
        return

    with tqdm(total=5, desc=f"Przetwarzanie {raw_filename}", leave=False) as step_bar:
        step_bar.set_postfix_str("Wczytywanie H5...")
        data = load_h5_columns(in_path)
        total_rows = len(data["ecg_id"])
        rows_per_ecg = 12 * n_atoms
        n_records = total_rows // rows_per_ecg
        step_bar.update(1)

        step_bar.set_postfix_str("Budowa tensora...")
        features_flat = np.column_stack(
            [data[col].astype(np.float32) for col in FEATURE_COLS]
        )

        if total_rows % rows_per_ecg != 0:
            unique_ids, counts = np.unique(data["ecg_id"], return_counts=True)
            incomplete_ids = unique_ids[counts != rows_per_ecg]
            tqdm.write(
                f"Wykryto niepełne zapisy w {raw_filename}: {incomplete_ids} "
                f"(liczba wierszy: {counts[counts != rows_per_ecg]} zamiast {rows_per_ecg}). Odrzucam je."
            )
            complete_mask = ~np.isin(data["ecg_id"], incomplete_ids)
            features_flat = features_flat[complete_mask]
            ecg_id_clean = data["ecg_id"][complete_mask]
        else:
            ecg_id_clean = data["ecg_id"]

        n_records = len(ecg_id_clean) // rows_per_ecg
        ecg_ids_block = ecg_id_clean[0::rows_per_ecg]
        X_all = features_flat.reshape(n_records, 12, n_atoms, 6)
        step_bar.update(1)

        step_bar.set_postfix_str("Sortowanie atomów...")
        sort_idx = np.argsort(X_all[:, :, :, 0], axis=2)
        X_sorted = np.take_along_axis(X_all, sort_idx[:, :, :, np.newaxis], axis=2)
        step_bar.update(1)

        step_bar.set_postfix_str("Łączenie z etykietami...")
        label_map = df_labels.set_index("ecg_id")[LABEL_COLS]
        valid_mask = np.isin(ecg_ids_block, label_map.index)

        X_final = X_sorted[valid_mask]
        ecg_ids_final = ecg_ids_block[valid_mask]
        y_final = label_map.loc[ecg_ids_final].values.astype(np.float32)
        step_bar.update(1)

        step_bar.set_postfix_str("Zapisywanie pliku H5...")
        with h5py.File(out_path, "w") as f_out:
            f_out.create_dataset("X", data=X_final, compression="gzip")
            f_out.create_dataset("y", data=y_final)
            f_out.create_dataset("ecg_id", data=ecg_ids_final.astype("S16"))
        step_bar.update(1)

    tqdm.write(
        f"{raw_filename}: zapisano {out_path} | Kształt X: {X_final.shape}, y: {y_final.shape}"
    )

if __name__ == "__main__":
  base_dir = Path(__file__).resolve().parent.parent
  labels_path = base_dir / 'data' / 'processed' / "etykiety_multilabel_clean.csv"
  df_labels = pd.read_csv(labels_path, dtype={"ecg_id": str})
  df_labels["ecg_id"] = df_labels["ecg_id"].str.strip()

  for raw_file, n_atoms, out_file in tqdm(WARIANTY, desc="Ogólny postęp (4 warianty)"):
      process_variant(raw_file, n_atoms, out_file, df_labels)