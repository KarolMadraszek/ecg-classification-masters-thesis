import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    accuracy_score,
)

from src.split_and_scale_multimodal import load_and_split_multimodal_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp4"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp4"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_mp_25.h5", "mp_25"),
]

ARCHITECTURES = [
    "baseline",
    "densenet121",
]

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
BATCH_SIZE = 64

def find_optimal_thresholds_fbeta(y_true, y_prob, beta=1.0):
    grid = np.arange(0.05, 0.955, 0.005)
    thresholds = {}
    for idx, cls_name in enumerate(CLASS_NAMES):
        yt = y_true[:, idx]
        yp = y_prob[:, idx]
        best_thr, best_score = 0.5, -1.0
        for thr in grid:
            score = fbeta_score(yt, (yp >= thr).astype(int), beta=beta, zero_division=0)
            if score > best_score:
                best_score = score
                best_thr = float(thr)
        thresholds[cls_name] = round(best_thr, 4)
    return thresholds

def find_optimal_thresholds_youden(y_true, y_prob):
    thresholds = {}
    for idx, cls_name in enumerate(CLASS_NAMES):
        yt = y_true[:, idx]
        yp = y_prob[:, idx]
        fpr, tpr, thr = roc_curve(yt, yp)
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        best_thr = float(np.clip(thr[best_idx], 0.05, 0.95))
        thresholds[cls_name] = round(best_thr, 4)
    return thresholds

def evaluate_predictions(y_true, y_prob, thr_dict):
    thr_vec = np.array([thr_dict[c] for c in CLASS_NAMES], dtype=np.float32)
    y_pred = (y_prob >= thr_vec).astype(int)

    per_class_auc = roc_auc_score(y_true, y_prob, average=None)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, zero_division=0)

    metrics = {
        "macro_auc": round(float(np.mean(per_class_auc)), 4),
        "micro_auc": round(float(roc_auc_score(y_true, y_prob, average="micro")), 4),
        "macro_f1": round(float(np.mean(per_class_f1)), 4),
        "macro_f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, average="macro", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(np.mean(per_class_rec)), 4),
        "exact_match_acc": round(float(accuracy_score(y_true, y_pred)), 4),
    }

    for idx, cls_name in enumerate(CLASS_NAMES):
        cls_low = cls_name.lower()
        metrics[f"{cls_low}_recall"] = round(float(per_class_rec[idx]), 4)
        metrics[f"{cls_low}_f1"] = round(float(per_class_f1[idx]), 4)
        metrics[f"auc_{cls_name}"] = round(float(per_class_auc[idx]), 4)

    return metrics

def main():
    summary_rows = []
    all_thresholds = {}

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*75}\nEWALUACJA (ITERACJA 4 - FUZJA MULTIMODALNA) | WARIANT: {variant_name.upper()}\n{'='*75}")
        _, ((X_val, X_meta_val), y_val), ((X_test, X_meta_test), y_test) = (
            load_and_split_multimodal_variant(tensor_file)
        )
        model_dir = MODELS_ROOT / variant_name

        for arch in ARCHITECTURES:
            model_path = model_dir / f"best_{arch}_v4.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            print(f"\n--- Model: {arch.upper()} ({variant_name.upper()}) ---")
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(str(model_path), compile=False)

            y_val_prob = model.predict([X_val, X_meta_val], batch_size=BATCH_SIZE, verbose=0)
            y_test_prob = model.predict([X_test, X_meta_test], batch_size=BATCH_SIZE, verbose=0)

            strategies = {
                "fixed_0.5": {c: 0.5 for c in CLASS_NAMES},
                "opt_f1": find_optimal_thresholds_fbeta(y_val, y_val_prob, beta=1.0),
                "opt_f2": find_optimal_thresholds_fbeta(y_val, y_val_prob, beta=2.0),
                "opt_youden": find_optimal_thresholds_youden(y_val, y_val_prob),
            }

            key = f"{variant_name}_{arch}"
            all_thresholds[key] = strategies

            macro_auc = roc_auc_score(y_test, y_test_prob, average="macro")
            micro_auc = roc_auc_score(y_test, y_test_prob, average="micro")
            print(f"Macro AUC: {macro_auc:.4f} | Micro AUC: {micro_auc:.4f}")
            print(f"Wyznaczone progi (F2):     {strategies['opt_f2']}")
            print(f"Wyznaczone progi (Youden): {strategies['opt_youden']}")

            for strat_name, thr_dict in strategies.items():
                m = evaluate_predictions(y_test, y_test_prob, thr_dict)
                row = {
                    "variant": variant_name,
                    "architecture": arch,
                    "threshold_strategy": strat_name,
                    **m,
                }
                summary_rows.append(row)

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        out_csv = RESULTS_DIR / "evaluation_summary_v4.csv"
        out_json = RESULTS_DIR / "optimal_thresholds_v4.json"

        df_summary.to_csv(out_csv, index=False)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(all_thresholds, f, indent=2)

        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1000)

        print(f"\n{'='*75}\nPODSUMOWANIE ITERACJI 4 -> {out_csv}\n{'='*75}")
        print(df_summary.to_string(index=False))

if __name__ == "__main__":
    main()
