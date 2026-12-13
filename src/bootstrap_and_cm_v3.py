import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    multilabel_confusion_matrix
)

from src.split_and_scale_mp import load_and_split_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp3"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp3"
CM_DIR = RESULTS_DIR / "confusion_matrices"
CM_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS_JSON = RESULTS_DIR / "optimal_thresholds_v3.json"

THRESHOLD_STRATEGY = "opt_youden"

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
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
BATCH_SIZE = 64


def format_ci(values):
    mean = float(np.mean(values))
    low = float(np.percentile(values, 2.5))
    high = float(np.percentile(values, 97.5))
    return mean, low, high


def run_bootstrap(y_true, y_prob, thresholds, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n_samples, n_classes = y_true.shape
    y_pred_bin_full = (y_prob >= thresholds).astype(int)

    macro_aucs, micro_aucs = [], []
    macro_f1s, macro_precs, macro_recalls = [], [], []
    exact_accs = []

    per_class_aucs = []
    per_class_f1s = []
    per_class_precs = []
    per_class_recalls = []

    for _ in range(n_boot):
        idx = rng.integers(0, n_samples, size=n_samples)
        yt = y_true[idx]
        yp = y_prob[idx]
        yb = y_pred_bin_full[idx]

        pos_counts = yt.sum(axis=0)
        if np.any(pos_counts == 0) or np.any(pos_counts == n_samples):
            continue

        c_auc = roc_auc_score(yt, yp, average=None)
        c_f1 = f1_score(yt, yb, average=None, zero_division=0)
        c_prec = precision_score(yt, yb, average=None, zero_division=0)
        c_rec = recall_score(yt, yb, average=None, zero_division=0)

        per_class_aucs.append(c_auc)
        per_class_f1s.append(c_f1)
        per_class_precs.append(c_prec)
        per_class_recalls.append(c_rec)

        macro_aucs.append(float(np.mean(c_auc)))
        micro_aucs.append(float(roc_auc_score(yt, yp, average="micro")))
        macro_f1s.append(float(np.mean(c_f1)))
        macro_precs.append(float(np.mean(c_prec)))
        macro_recalls.append(float(np.mean(c_rec)))
        exact_accs.append(float(accuracy_score(yt, yb)))

    per_class_aucs = np.asarray(per_class_aucs)
    per_class_f1s = np.asarray(per_class_f1s)
    per_class_precs = np.asarray(per_class_precs)
    per_class_recalls = np.asarray(per_class_recalls)

    per_class_summary = {}
    for c_idx, cls_name in enumerate(CLASS_NAMES):
        per_class_summary[cls_name] = {
            "auc": format_ci(per_class_aucs[:, c_idx]),
            "f1": format_ci(per_class_f1s[:, c_idx]),
            "precision": format_ci(per_class_precs[:, c_idx]),
            "recall": format_ci(per_class_recalls[:, c_idx]),
        }

    return {
        "macro_auc": format_ci(macro_aucs),
        "micro_auc": format_ci(micro_aucs),
        "macro_f1": format_ci(macro_f1s),
        "macro_precision": format_ci(macro_precs),
        "macro_recall": format_ci(macro_recalls),
        "exact_match_acc": format_ci(exact_accs),
        "per_class": per_class_summary,
        "valid_iterations": len(macro_aucs),
    }


def plot_confusion_matrices(y_true, y_pred_bin, thresholds, variant, arch, strategy, out_path):
    cms = multilabel_confusion_matrix(y_true, y_pred_bin)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), dpi=200)
    fig.suptitle(
        f"Macierze pomyłek (Iteracja 3 — Focal Loss | Próg: {strategy}) | {arch.upper()} — {variant.upper()}",
        fontsize=13,
        fontweight="bold"
    )

    cell_labels = [["TN", "FP"], ["FN", "TP"]]

    for idx, (ax, cls_name) in enumerate(zip(axes, CLASS_NAMES)):
        cm = cms[idx]
        total = cm.sum()
        ax.imshow(cm, interpolation="nearest", cmap="Blues")

        ax.set_title(f"{cls_name}\n(próg = {thresholds[idx]:.3f})", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=9)
        ax.set_yticklabels(["Prawda 0", "Prawda 1"], fontsize=9)

        thresh_color = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = 100.0 * val / total if total > 0 else 0.0
                color = "white" if val > thresh_color else "black"
                ax.text(
                    j, i,
                    f"{cell_labels[i][j]}\n{val}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color=color, fontsize=9, fontweight="bold"
                )

        if idx == 0:
            ax.set_ylabel("Klasa rzeczywista", fontsize=10)
        ax.set_xlabel("Klasa przewidziana", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    if not THRESHOLDS_JSON.exists():
        raise FileNotFoundError(
            f"Nie znaleziono pliku progów: {THRESHOLDS_JSON}. Uruchom najpierw python -m src.evaluate_mp_v3"
        )

    with open(THRESHOLDS_JSON, "r", encoding="utf-8") as f:
        all_thresholds = json.load(f)

    summary_rows = []
    per_class_rows = []

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*75}\nBOOTSTRAPPING + MACIERZE POMYŁEK (ITERACJA 3) | {variant_name.upper()}\n{'='*75}")
        _, _, (X_test, y_test) = load_and_split_variant(tensor_file)
        model_dir = MODELS_ROOT / variant_name

        for arch in ARCHITECTURES:
            model_path = model_dir / f"best_{arch}_v3.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            key = f"{variant_name}_{arch}"
            thr_dict = all_thresholds[key][THRESHOLD_STRATEGY]
            thr_vec = np.array([thr_dict[c] for c in CLASS_NAMES], dtype=np.float32)

            print(f"\n--- {arch.upper()} ({variant_name.upper()}) | Strategia: {THRESHOLD_STRATEGY} ---")
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(str(model_path), compile=False)

            y_test_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
            y_pred_bin = (y_test_prob >= thr_vec).astype(int)

            cm_path = CM_DIR / f"cm_{variant_name}_{arch}_{THRESHOLD_STRATEGY}_v3.png"
            plot_confusion_matrices(
                y_test, y_pred_bin, thr_vec, variant_name, arch, THRESHOLD_STRATEGY, cm_path
            )
            print(f"Zapisano macierze pomyłek: {cm_path}")

            boot = run_bootstrap(y_test, y_test_prob, thr_vec, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED)

            row = {
                "variant": variant_name,
                "architecture": arch,
                "threshold_strategy": THRESHOLD_STRATEGY,
                "macro_auc_mean": round(boot["macro_auc"][0], 4),
                "macro_auc_ci95": f"[{boot['macro_auc'][1]:.4f}, {boot['macro_auc'][2]:.4f}]",
                "micro_auc_mean": round(boot["micro_auc"][0], 4),
                "micro_auc_ci95": f"[{boot['micro_auc'][1]:.4f}, {boot['micro_auc'][2]:.4f}]",
                "macro_f1_mean": round(boot["macro_f1"][0], 4),
                "macro_f1_ci95": f"[{boot['macro_f1'][1]:.4f}, {boot['macro_f1'][2]:.4f}]",
                "macro_precision_mean": round(boot["macro_precision"][0], 4),
                "macro_precision_ci95": f"[{boot['macro_precision'][1]:.4f}, {boot['macro_precision'][2]:.4f}]",
                "macro_recall_mean": round(boot["macro_recall"][0], 4),
                "macro_recall_ci95": f"[{boot['macro_recall'][1]:.4f}, {boot['macro_recall'][2]:.4f}]",
                "exact_match_mean": round(boot["exact_match_acc"][0], 4),
                "exact_match_ci95": f"[{boot['exact_match_acc'][1]:.4f}, {boot['exact_match_acc'][2]:.4f}]",
            }

            for cls_name in CLASS_NAMES:
                cls_low = cls_name.lower()
                c_stats = boot["per_class"][cls_name]

                row[f"{cls_low}_auc_mean"] = round(c_stats["auc"][0], 4)
                row[f"{cls_low}_auc_ci95"] = f"[{c_stats['auc'][1]:.4f}, {c_stats['auc'][2]:.4f}]"
                row[f"{cls_low}_f1_mean"] = round(c_stats["f1"][0], 4)
                row[f"{cls_low}_f1_ci95"] = f"[{c_stats['f1'][1]:.4f}, {c_stats['f1'][2]:.4f}]"
                row[f"{cls_low}_recall_mean"] = round(c_stats["recall"][0], 4)
                row[f"{cls_low}_recall_ci95"] = f"[{c_stats['recall'][1]:.4f}, {c_stats['recall'][2]:.4f}]"

                per_class_rows.append({
                    "variant": variant_name,
                    "architecture": arch,
                    "threshold_strategy": THRESHOLD_STRATEGY,
                    "class": cls_name,
                    "threshold": round(float(thr_dict[cls_name]), 4),
                    "auc_mean": round(c_stats["auc"][0], 4),
                    "auc_ci95": f"[{c_stats['auc'][1]:.4f}, {c_stats['auc'][2]:.4f}]",
                    "f1_mean": round(c_stats["f1"][0], 4),
                    "f1_ci95": f"[{c_stats['f1'][1]:.4f}, {c_stats['f1'][2]:.4f}]",
                    "precision_mean": round(c_stats["precision"][0], 4),
                    "precision_ci95": f"[{c_stats['precision'][1]:.4f}, {c_stats['precision'][2]:.4f}]",
                    "recall_mean": round(c_stats["recall"][0], 4),
                    "recall_ci95": f"[{c_stats['recall'][1]:.4f}, {c_stats['recall'][2]:.4f}]",
                })

            summary_rows.append(row)

            print(
                f"Macro AUC: {row['macro_auc_mean']:.4f} {row['macro_auc_ci95']} | "
                f"Macro F1: {row['macro_f1_mean']:.4f} {row['macro_f1_ci95']} | "
                f"Exact Match: {row['exact_match_mean']:.4f} {row['exact_match_ci95']}"
            )

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        out_summary_csv = RESULTS_DIR / f"bootstrap_summary_{THRESHOLD_STRATEGY}_v3.csv"
        df_summary.to_csv(out_summary_csv, index=False)

        df_per_class = pd.DataFrame(per_class_rows)
        out_per_class_csv = RESULTS_DIR / f"bootstrap_per_class_{THRESHOLD_STRATEGY}_v3.csv"
        df_per_class.to_csv(out_per_class_csv, index=False)

        print(f"\n{'='*75}\nZAPISANO PEŁNE PODSUMOWANIE -> {out_summary_csv}")
        print(f"ZAPISANO TABELĘ PER-KLASA   -> {out_per_class_csv}\n{'='*75}")

        core_cols = [
            "variant", "architecture", "macro_auc_mean", "macro_auc_ci95",
            "micro_auc_mean", "macro_f1_mean", "macro_f1_ci95", "exact_match_mean"
        ]
        print("\n--- Metryki globalne ---")
        print(df_summary[core_cols].to_string(index=False))

        print("\n--- Metryki dla poszczególnych klas (CD, HYP, MI, NORM, STTC) ---")
        print(df_per_class.to_string(index=False))


if __name__ == "__main__":
    main()
