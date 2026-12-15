import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_auc_score, f1_score, recall_score

from src.split_and_scale_multimodal import (
    load_and_split_multimodal_variant,
    load_meta_lookup,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_V5_ROOT = BASE_DIR / "models" / "mp_omp5"
RESULTS_V6_DIR = BASE_DIR / "results" / "mp_omp5_v6"
AUDIT_DIR = RESULTS_V6_DIR / "audit_5a"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_JSON = RESULTS_V6_DIR / "final_v5_v6_config_and_thresholds.json"
OOD_SPLIT_CSV = DATA_DIR / "ood_split_device_at6_6.csv"

EXCLUDE_IDS = {"19299_lr"}
CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
ARTIFACT_COLS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
TARGET_OOD_DEVICE = "AT-6 6"
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
BATCH_SIZE = 64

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
    raise FileNotFoundError("Nie znaleziono pliku ptbxl_database.csv.")

def normalize_spaces(val):
    if pd.isna(val):
        return "MISSING"
    return " ".join(str(val).split())

def get_test_ecg_ids(tensor_filename):
    with h5py.File(DATA_DIR / tensor_filename, "r") as f:
        ecg_ids = np.char.strip(f["ecg_id"][:].astype(str))
    test_ids = set(load_meta_lookup(DATA_DIR / "test_meta.csv").index) - EXCLUDE_IDS
    return ecg_ids[np.isin(ecg_ids, list(test_ids))]

def format_ci(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

def eval_subgroup(y_true, y_prob, thr_vec, group_type, group_name, n_boot=1000, seed=42):
    n = len(y_true)
    yb_full = (y_prob >= thr_vec).astype(int)

    valid_cls = [i for i in range(len(CLASS_NAMES)) if 0 < y_true[:, i].sum() < n]
    point_pc_auc = {}
    for i, c in enumerate(CLASS_NAMES):
        if i in valid_cls:
            point_pc_auc[c] = round(float(roc_auc_score(y_true[:, i], y_prob[:, i])), 4)
        else:
            point_pc_auc[c] = np.nan

    rng = np.random.default_rng(seed)
    m_aucs, m_f1s, m_recs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        yb = yb_full[idx]

        if any(yt[:, i].sum() == 0 or yt[:, i].sum() == n for i in valid_cls):
            continue

        c_aucs = [roc_auc_score(yt[:, i], yp[:, i]) for i in valid_cls]
        c_f1s = f1_score(yt, yb, average=None, zero_division=0)
        c_recs = recall_score(yt, yb, average=None, zero_division=0)

        m_aucs.append(float(np.mean(c_aucs)))
        m_f1s.append(float(np.mean([c_f1s[i] for i in valid_cls])))
        m_recs.append(float(np.mean([c_recs[i] for i in valid_cls])))

    auc_m, auc_lo, auc_hi = format_ci(m_aucs)
    f1_m, f1_lo, f1_hi = format_ci(m_f1s)
    rec_m, rec_lo, rec_hi = format_ci(m_recs)

    row = {
        "category": group_type,
        "subgroup": group_name,
        "n_records": n,
        "macro_auc_mean": round(auc_m, 4),
        "macro_auc_lo": round(auc_lo, 4),
        "macro_auc_hi": round(auc_hi, 4),
        "macro_auc_ci95": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
        "macro_f1_mean": round(f1_m, 4),
        "macro_f1_ci95": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
        "macro_recall_mean": round(rec_m, 4),
        "macro_recall_ci95": f"[{rec_lo:.4f}, {rec_hi:.4f}]",
    }
    for c in CLASS_NAMES:
        row[f"auc_{c}"] = point_pc_auc[c]
    return row

def plot_audit_results(df_audit, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=200, sharey=True)
    fig.suptitle(
        "Audyt odporności finalnego zespołu v6 (0,46 MP_25 + 0,54 OMP_25) — Fold 10 (N = 2158)",
        fontsize=12.5,
        fontweight="bold",
    )

    panels = [
        (axes[0], ["Wiek", "Płeć"], "Podgrupy demograficzne (wiek i płeć)"),
        (axes[1], ["Artefakty"], "Odporność na zakłócenia i artefakty sygnałowe"),
    ]

    ref_auc = float(df_audit.loc[df_audit["category"] == "Całość", "macro_auc_mean"].iloc[0])

    for ax, cats, title in panels:
        sub = df_audit[df_audit["category"].isin(cats)].copy()
        labels = [f"{r['subgroup']}\n(n={r['n_records']})" for _, r in sub.iterrows()]
        means = sub["macro_auc_mean"].values
        err_lo = means - sub["macro_auc_lo"].values
        err_hi = sub["macro_auc_hi"].values - means
        colors = ["#2ca02c" if c == "Wiek" else ("#9467bd" if c == "Płeć" else "#1f77b4") for c in sub["category"]]

        x = np.arange(len(sub))
        bars = ax.bar(x, means, width=0.58, yerr=[err_lo, err_hi], capsize=4, color=colors, alpha=0.9)
        ax.axhline(ref_auc, color="#d62728", linestyle="--", linewidth=1.4, label=f"Cały Fold 10 (AUC = {ref_auc:.4f})")

        for bar, m, hi in zip(bars, means, err_hi):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m + hi + 0.008,
                f"{m:.4f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold"
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(0.60, 0.90)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", framealpha=0.95)

    axes[0].set_ylabel("Macro AUC (95% CI bootstrap)")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def prepare_ood_split(df_db):
    print("\n" + "=" * 82)
    print(f"PRZYGOTOWANIE PODZIAŁU: LEAVE-DEVICE-OUT (APARAT: '{TARGET_OOD_DEVICE}')")
    print("=" * 82)

    with h5py.File(DATA_DIR / "tensor_omp_25.h5", "r") as f:
        tensor_ids = np.char.strip(f["ecg_id"][:].astype(str))
        y_all = f["y"][:]

    keep_mask = ~np.isin(tensor_ids, list(EXCLUDE_IDS))
    tensor_ids = tensor_ids[keep_mask]
    y_all = y_all[keep_mask]

    df_t = pd.DataFrame({"ecg_id": tensor_ids})
    for i, cls in enumerate(CLASS_NAMES):
        df_t[cls] = y_all[:, i].astype(int)

    df_merged = df_t.merge(df_db, left_on="ecg_id", right_on="ecg_id_str", how="left")
    assert df_merged["patient_id"].isna().sum() == 0, "Brakujące patient_id po złączeniu!"

    df_merged["device_norm"] = df_merged["device"].apply(normalize_spaces)
    test_mask = df_merged["device_norm"] == TARGET_OOD_DEVICE
    test_patients = set(df_merged.loc[test_mask, "patient_id"].unique())

    overlap_mask = (~test_mask) & (df_merged["patient_id"].isin(test_patients))
    n_overlap = int(overlap_mask.sum())

    df_clean = df_merged[~overlap_mask].copy()
    is_test = df_clean["device_norm"] == TARGET_OOD_DEVICE
    is_val = (~is_test) & (df_clean["strat_fold"] == 9)
    is_train = (~is_test) & (~is_val)

    df_clean["split"] = np.where(is_test, "test_ood", np.where(is_val, "val_ood", "train_ood"))

    p_tr = set(df_clean.loc[df_clean["split"] == "train_ood", "patient_id"])
    p_va = set(df_clean.loc[df_clean["split"] == "val_ood", "patient_id"])
    p_te = set(df_clean.loc[df_clean["split"] == "test_ood", "patient_id"])
    assert p_tr.isdisjoint(p_va) and p_tr.isdisjoint(p_te) and p_va.isdisjoint(p_te), "WYCIEK PACJENTÓW!"

    age_num = pd.to_numeric(df_clean["age"], errors="coerce")
    df_clean["age_clean"] = age_num.where((age_num >= 1) & (age_num <= 120), np.nan)

    out_cols = ["ecg_id_str", "split", "patient_id", "age_clean", "sex", "device_norm"]
    df_clean[out_cols].rename(columns={"ecg_id_str": "ecg_id", "age_clean": "age"}).to_csv(OOD_SPLIT_CSV, index=False)

    print(f"Wykluczono rekordów przez współdzielonych pacjentów z '{TARGET_OOD_DEVICE}': {n_overlap}")
    print("[OK] Zweryfikowano 0% wycieku patient_id między train_ood, val_ood i test_ood.\n")
    for sp in ["train_ood", "val_ood", "test_ood"]:
        sub = df_clean[df_clean["split"] == sp]
        cls_str = " | ".join(f"{c}:{int(sub[c].sum())}" for c in CLASS_NAMES)
        print(f"  {sp:10s}: {len(sub):5d} nagrań ({100.0*len(sub)/len(df_clean):5.1f}%) | {sub['patient_id'].nunique():5d} pacjentów | {cls_str}")

    print(f"\nZapisano plik podziału OOD -> {OOD_SPLIT_CSV}")

def main():
    if not CONFIG_JSON.exists():
        raise FileNotFoundError(f"Brak pliku konfiguracji zespołu: {CONFIG_JSON}")

    with open(CONFIG_JSON, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    w_mp = float(cfg["w_mp_25"])
    w_omp = float(cfg["w_omp_25"])
    thr_dict = cfg["thresholds"]["v6_ensemble_mp_omp_25"]["opt_youden"]
    thr_vec = np.array([thr_dict[c] for c in CLASS_NAMES], dtype=np.float32)

    print("=" * 82)
    print(f"AUDYT ODPORNOŚCI ZESPOŁU v6 ({w_mp:.2f} MP + {w_omp:.2f} OMP) NA FOLDZIE 10")
    print("=" * 82)

    _, _, ((X_te_omp, M_te_omp), y_test) = load_and_split_multimodal_variant("tensor_omp_25.h5")
    _, _, ((X_te_mp, M_te_mp), y_test_mp) = load_and_split_multimodal_variant("tensor_mp_25.h5")
    assert np.array_equal(y_test, y_test_mp), "Niezgodne etykiety y_test"

    test_ids_omp = get_test_ecg_ids("tensor_omp_25.h5")
    test_ids_mp = get_test_ecg_ids("tensor_mp_25.h5")
    assert np.array_equal(test_ids_omp, test_ids_mp) and len(test_ids_omp) == len(y_test)

    tf.keras.backend.clear_session()
    m_omp = tf.keras.models.load_model(str(MODELS_V5_ROOT / "omp_25" / "best_baseline_optuna_v5.keras"), compile=False)
    m_mp = tf.keras.models.load_model(str(MODELS_V5_ROOT / "mp_25" / "best_baseline_optuna_v5.keras"), compile=False)

    prob_omp = m_omp.predict([X_te_omp, M_te_omp], batch_size=BATCH_SIZE, verbose=0)
    prob_mp = m_mp.predict([X_te_mp, M_te_mp], batch_size=BATCH_SIZE, verbose=0)
    prob_ens = w_mp * prob_mp + w_omp * prob_omp

    db_path = find_ptbxl_database()
    df_db = pd.read_csv(db_path)
    df_db["ecg_id_str"] = df_db["ecg_id"].astype(int).astype(str).str.zfill(5) + "_lr"

    df_f10 = pd.DataFrame({"ecg_id_str": test_ids_omp}).merge(df_db, on="ecg_id_str", how="left")
    assert len(df_f10) == len(y_test)

    ages = pd.to_numeric(df_f10["age"], errors="coerce")
    ages = ages.where((ages >= 1) & (ages <= 120), np.nan)
    age_grp = pd.cut(ages, bins=[0, 44.9, 59.9, 74.9, 120], labels=["<45 lat", "45-59 lat", "60-74 lat", ">=75 lat"])

    has_drift = df_f10["baseline_drift"].notna() & (df_f10["baseline_drift"].astype(str).str.strip() != "")
    has_static = df_f10["static_noise"].notna() & (df_f10["static_noise"].astype(str).str.strip() != "")
    any_art = pd.Series(False, index=df_f10.index)
    for col in ARTIFACT_COLS:
        if col in df_f10.columns:
            any_art = any_art | (df_f10[col].notna() & (df_f10[col].astype(str).str.strip() != ""))

    subgroups = [
        ("Całość", "Cały Fold 10", np.ones(len(y_test), dtype=bool)),
        ("Wiek", "<45 lat", (age_grp == "<45 lat").values),
        ("Wiek", "45-59 lat", (age_grp == "45-59 lat").values),
        ("Wiek", "60-74 lat", (age_grp == "60-74 lat").values),
        ("Wiek", ">=75 lat", (age_grp == ">=75 lat").values),
        ("Płeć", "Płeć 0 (M)", (df_f10["sex"] == 0).values),
        ("Płeć", "Płeć 1 (K)", (df_f10["sex"] == 1).values),
        ("Artefakty", "Czyste sygnały", (~any_art).values),
        ("Artefakty", "Dowolny artefakt", any_art.values),
        ("Artefakty", "Dryft linii (baseline_drift)", has_drift.values),
        ("Artefakty", "Szum statyczny (static_noise)", has_static.values),
    ]

    rows = []
    for g_type, g_name, mask in subgroups:
        rows.append(
            eval_subgroup(
                y_test[mask], prob_ens[mask], thr_vec, g_type, g_name,
                n_boot=N_BOOTSTRAP, seed=RANDOM_SEED
            )
        )

    df_audit = pd.DataFrame(rows)
    out_csv = AUDIT_DIR / "audit_subgroups_and_artifacts_v6.csv"
    out_png = AUDIT_DIR / "audit_robustness_v6.png"
    df_audit.to_csv(out_csv, index=False)
    plot_audit_results(df_audit, out_png)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    cols_show = ["category", "subgroup", "n_records", "macro_auc_mean", "macro_auc_ci95", "macro_f1_mean", "macro_recall_mean"] + [f"auc_{c}" for c in CLASS_NAMES]
    print(df_audit[cols_show].to_string(index=False))
    print(f"\nZapisano wyniki audytu -> {out_csv}\n                          -> {out_png}")

    prepare_ood_split(df_db)

if __name__ == "__main__":
    main()
