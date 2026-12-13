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
    accuracy_score
)

from src.split_and_scale_mp import load_and_split_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp3"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp3"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_mp_25.h5", "mp_25"),
]

ARCHITECTURES = [
    "baseline",
    "densenet121",
    "mobilenetv2",
]

CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]
BATCH_SIZE = 64


def find_optimal_thresholds(y_val, y_val_prob):
    grid = np.linspace(0.05, 0.95, 181)
    n_classes = y_val.shape[1]

    thr_f1 = np.full(n_classes, 0.5)
    thr_f2 = np.full(n_classes, 0.5)
    thr_youden = np.full(n_classes, 0.5)

    for c in range(n_classes):
        yt = y_val[:, c]
        yp = y_val_prob[:, c]

        best_f1, best_f1_t = -1.0, 0.5
        best_f2, best_f2_t = -1.0, 0.5

        for t in grid:
            pred_bin = (yp >= t).astype(int)
            s_f1 = f1_score(yt, pred_bin, zero_division=0)
            s_f2 = fbeta_score(yt, pred_bin, beta=2.0, zero_division=0)

            if s_f1 > best_f1:
                best_f1, best_f1_t = s_f1, t
            if s_f2 > best_f2:
                best_f2, best_f2_t = s_f2, t

        thr_f1[c] = best_f1_t
        thr_f2[c] = best_f2_t

        fpr, tpr, roc_thresholds = roc_curve(yt, yp)
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        thr_youden[c] = float(np.clip(roc_thresholds[best_idx], 0.05, 0.95))

    return {
        "fixed_0.5": np.full(n_classes, 0.5),
        "opt_f1": thr_f1,
        "opt_f2": thr_f2,
        "opt_youden": thr_youden,
    }


def evaluate_all_models():
    summary_rows = []
    saved_thresholds = {}

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*70}\nEWALUACJA (ITERACJA 3 - FOCAL LOSS) | WARIANT: {variant_name.upper()}\n{'='*70}")
        _, (X_val, y_val), (X_test, y_test) = load_and_split_variant(tensor_file)
        model_dir = MODELS_ROOT / variant_name

        for arch in ARCHITECTURES:
            model_path = model_dir / f"best_{arch}_v3.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            print(f"\n--- Model: {arch.upper()} ({variant_name.upper()}) ---")
            tf.keras.backend.clear_session()

            model = tf.keras.models.load_model(str(model_path), compile=False)

            y_val_prob = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
            y_test_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)

            macro_auc = roc_auc_score(y_test, y_test_prob, average="macro")
            micro_auc = roc_auc_score(y_test, y_test_prob, average="micro")
            per_class_auc = roc_auc_score(y_test, y_test_prob, average=None)

            thresholds_dict = find_optimal_thresholds(y_val, y_val_prob)
            key = f"{variant_name}_{arch}"
            saved_thresholds[key] = {
                strat: {cls: round(float(val), 4) for cls, val in zip(CLASS_NAMES, thr_vec)}
                for strat, thr_vec in thresholds_dict.items()
            }

            for strat_name, thr_vec in thresholds_dict.items():
                y_pred_bin = (y_test_prob >= thr_vec).astype(int)

                macro_f1 = f1_score(y_test, y_pred_bin, average="macro", zero_division=0)
                macro_f2 = fbeta_score(y_test, y_pred_bin, beta=2.0, average="macro", zero_division=0)
                macro_prec = precision_score(y_test, y_pred_bin, average="macro", zero_division=0)
                macro_rec = recall_score(y_test, y_pred_bin, average="macro", zero_division=0)
                exact_acc = accuracy_score(y_test, y_pred_bin)
                sttc_rec = recall_score(y_test[:, 4], y_pred_bin[:, 4], zero_division=0)
                sttc_f1 = f1_score(y_test[:, 4], y_pred_bin[:, 4], zero_division=0)

                row = {
                    "variant": variant_name,
                    "architecture": arch,
                    "threshold_strategy": strat_name,
                    "macro_auc": round(float(macro_auc), 4),
                    "micro_auc": round(float(micro_auc), 4),
                    "macro_f1": round(float(macro_f1), 4),
                    "macro_f2": round(float(macro_f2), 4),
                    "macro_precision": round(float(macro_prec), 4),
                    "macro_recall": round(float(macro_rec), 4),
                    "exact_match_acc": round(float(exact_acc), 4),
                    "sttc_recall": round(float(sttc_rec), 4),
                    "sttc_f1": round(float(sttc_f1), 4),
                    "auc_STTC": round(float(per_class_auc[4]), 4),
                }
                summary_rows.append(row)

            print(f"Macro AUC: {macro_auc:.4f} | Micro AUC: {micro_auc:.4f}")
            print("Wyznaczone progi (F2):", saved_thresholds[key]["opt_f2"])
            print("Wyznaczone progi (Youden):", saved_thresholds[key]["opt_youden"])

    if summary_rows:
        df_res = pd.DataFrame(summary_rows)
        csv_path = RESULTS_DIR / "evaluation_summary_v3.csv"
        df_res.to_csv(csv_path, index=False)

        json_path = RESULTS_DIR / "optimal_thresholds_v3.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(saved_thresholds, f, indent=2)

        print(f"\n{'='*70}\nPODSUMOWANIE ITERACJI 3 -> {csv_path}\n{'='*70}")
        print(df_res.to_string(index=False))
        print(f"\nZapisano progi decyzyjne w: {json_path}")


if __name__ == "__main__":
    evaluate_all_models()
