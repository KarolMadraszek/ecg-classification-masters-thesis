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
    roc_curve,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    accuracy_score,
    multilabel_confusion_matrix,
)

from src.split_and_scale_multimodal import load_and_split_multimodal_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_V4_ROOT = BASE_DIR / "models" / "mp_omp4"
MODELS_V3_ROOT = BASE_DIR / "models" / "mp_omp3"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp4"
CM_DIR = RESULTS_DIR / "confusion_matrices"
CM_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS_V4_JSON = RESULTS_DIR / "optimal_thresholds_v4.json"

THRESHOLD_STRATEGY = "opt_youden"

DATASETS = [
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_mp_25.h5", "mp_25"),
]

ARCHITECTURES = [
    "baseline",
    "densenet121",
]

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
BATCH_SIZE = 64

def format_ci(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

def format_paired_delta(deltas):
    arr = np.asarray(deltas, dtype=np.float64)
    mean_d = float(np.mean(arr))
    low_d = float(np.percentile(arr, 2.5))
    high_d = float(np.percentile(arr, 97.5))
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    significant = (low_d > 0.0) or (high_d < 0.0)
    return mean_d, low_d, high_d, p_val, significant

def compute_thresholds_for_strategy(y_val, y_val_prob, strategy):
    if strategy == "fixed_0.5":
        return np.full(len(CLASS_NAMES), 0.5, dtype=np.float32)

    if strategy == "opt_youden":
        thrs = []
        for idx in range(len(CLASS_NAMES)):
            fpr, tpr, thr = roc_curve(y_val[:, idx], y_val_prob[:, idx])
            best_thr = float(np.clip(thr[int(np.argmax(tpr - fpr))], 0.05, 0.95))
            thrs.append(best_thr)
        return np.array(thrs, dtype=np.float32)

    beta = 1.0 if strategy == "opt_f1" else 2.0
    grid = np.arange(0.05, 0.955, 0.005)
    thrs = []
    for idx in range(len(CLASS_NAMES)):
        yt = y_val[:, idx]
        yp = y_val_prob[:, idx]
        best_thr, best_score = 0.5, -1.0
        for thr in grid:
            score = fbeta_score(yt, (yp >= thr).astype(int), beta=beta, zero_division=0)
            if score > best_score:
                best_score = score
                best_thr = float(thr)
        thrs.append(best_thr)
    return np.array(thrs, dtype=np.float32)

def run_bootstrap_v4_and_paired(
    y_true,
    y_prob_v4,
    thr_v4,
    y_prob_v3=None,
    thr_v3=None,
    n_boot=1000,
    seed=42
):
    rng = np.random.default_rng(seed)
    n_samples, n_classes = y_true.shape
    yb_v4_full = (y_prob_v4 >= thr_v4).astype(int)

    has_v3 = (y_prob_v3 is not None) and (thr_v3 is not None)
    yb_v3_full = (y_prob_v3 >= thr_v3).astype(int) if has_v3 else None

    macro_aucs, micro_aucs = [], []
    macro_f1s, macro_precs, macro_recalls, exact_accs = [], [], [], []
    per_class_aucs, per_class_f1s, per_class_precs, per_class_recalls = [], [], [], []

    d_macro_auc, d_micro_auc, d_macro_f1, d_exact_acc = [], [], [], []
    d_per_class_auc, d_per_class_f1 = [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n_samples, size=n_samples)
        yt = y_true[idx]

        pos_counts = yt.sum(axis=0)
        if np.any(pos_counts == 0) or np.any(pos_counts == n_samples):
            continue

        yp4 = y_prob_v4[idx]
        yb4 = yb_v4_full[idx]

        c_auc4 = roc_auc_score(yt, yp4, average=None)
        c_f1_4 = f1_score(yt, yb4, average=None, zero_division=0)
        c_prec4 = precision_score(yt, yb4, average=None, zero_division=0)
        c_rec4 = recall_score(yt, yb4, average=None, zero_division=0)

        m_auc4 = float(np.mean(c_auc4))
        mi_auc4 = float(roc_auc_score(yt, yp4, average="micro"))
        m_f1_4 = float(np.mean(c_f1_4))
        ex4 = float(accuracy_score(yt, yb4))

        per_class_aucs.append(c_auc4)
        per_class_f1s.append(c_f1_4)
        per_class_precs.append(c_prec4)
        per_class_recalls.append(c_rec4)

        macro_aucs.append(m_auc4)
        micro_aucs.append(mi_auc4)
        macro_f1s.append(m_f1_4)
        macro_precs.append(float(np.mean(c_prec4)))
        macro_recalls.append(float(np.mean(c_rec4)))
        exact_accs.append(ex4)

        if has_v3:
            yp3 = y_prob_v3[idx]
            yb3 = yb_v3_full[idx]

            c_auc3 = roc_auc_score(yt, yp3, average=None)
            c_f1_3 = f1_score(yt, yb3, average=None, zero_division=0)

            d_macro_auc.append(m_auc4 - float(np.mean(c_auc3)))
            d_micro_auc.append(mi_auc4 - float(roc_auc_score(yt, yp3, average="micro")))
            d_macro_f1.append(m_f1_4 - float(np.mean(c_f1_3)))
            d_exact_acc.append(ex4 - float(accuracy_score(yt, yb3)))
            d_per_class_auc.append(c_auc4 - c_auc3)
            d_per_class_f1.append(c_f1_4 - c_f1_3)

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

    paired_summary = None
    if has_v3 and len(d_macro_auc) > 0:
        d_pc_auc = np.asarray(d_per_class_auc)
        d_pc_f1 = np.asarray(d_per_class_f1)
        paired_summary = {
            "macro_auc": format_paired_delta(d_macro_auc),
            "micro_auc": format_paired_delta(d_micro_auc),
            "macro_f1": format_paired_delta(d_macro_f1),
            "exact_match": format_paired_delta(d_exact_acc),
            "per_class_auc": {
                cls_name: format_paired_delta(d_pc_auc[:, c_idx])
                for c_idx, cls_name in enumerate(CLASS_NAMES)
            },
            "per_class_f1": {
                cls_name: format_paired_delta(d_pc_f1[:, c_idx])
                for c_idx, cls_name in enumerate(CLASS_NAMES)
            },
        }

    return {
        "macro_auc": format_ci(macro_aucs),
        "micro_auc": format_ci(micro_aucs),
        "macro_f1": format_ci(macro_f1s),
        "macro_precision": format_ci(macro_precs),
        "macro_recall": format_ci(macro_recalls),
        "exact_match_acc": format_ci(exact_accs),
        "per_class": per_class_summary,
        "paired_v4_vs_v3": paired_summary,
        "valid_iterations": len(macro_aucs),
    }

def plot_confusion_matrices(y_true, y_pred_bin, thresholds, variant, arch, strategy, out_path):
    cms = multilabel_confusion_matrix(y_true, y_pred_bin)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), dpi=200)
    fig.suptitle(
        f"Macierze pomyłek (Iteracja 4 — Fuzja multimodalna | Próg: {strategy}) | "
        f"{arch.upper()} + [age, sex] — {variant.upper()}",
        fontsize=13,
        fontweight="bold"
    )

    cell_labels = [["TN", "FP"], ["FN", "TP"]]

    for idx, (ax, cls_name) in enumerate(zip(axes, CLASS_NAMES)):
        cm = cms[idx]
        total = cm.sum()
        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0)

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
    if not THRESHOLDS_V4_JSON.exists():
        raise FileNotFoundError(
            f"Nie znaleziono pliku progów: {THRESHOLDS_V4_JSON}. "
            "Uruchom najpierw: python -m src.evaluate_multimodal_v4"
        )

    with open(THRESHOLDS_V4_JSON, "r", encoding="utf-8") as f:
        thresholds_v4_all = json.load(f)

    summary_rows = []
    per_class_rows = []
    paired_rows = []

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*78}\nBOOTSTRAPPING + MACIERZE + TEST v4 vs v3 | WARIANT: {variant_name.upper()}\n{'='*78}")
        _, ((X_val, X_meta_val), y_val), ((X_test, X_meta_test), y_test) = (
            load_and_split_multimodal_variant(tensor_file)
        )

        for arch in ARCHITECTURES:
            model_v4_path = MODELS_V4_ROOT / variant_name / f"best_{arch}_v4.keras"
            if not model_v4_path.exists():
                print(f"[POMINIĘTO] Brak modelu v4: {model_v4_path}")
                continue

            key = f"{variant_name}_{arch}"
            thr_v4_dict = thresholds_v4_all[key][THRESHOLD_STRATEGY]
            thr_v4_vec = np.array([thr_v4_dict[c] for c in CLASS_NAMES], dtype=np.float32)

            print(f"\n--- {arch.upper()} + [age, sex] ({variant_name.upper()}) | Strategia: {THRESHOLD_STRATEGY} ---")
            tf.keras.backend.clear_session()
            model_v4 = tf.keras.models.load_model(str(model_v4_path), compile=False)
            y_test_prob_v4 = model_v4.predict([X_test, X_meta_test], batch_size=BATCH_SIZE, verbose=0)
            y_pred_bin_v4 = (y_test_prob_v4 >= thr_v4_vec).astype(int)

            cm_path = CM_DIR / f"cm_{variant_name}_{arch}_{THRESHOLD_STRATEGY}_v4.png"
            plot_confusion_matrices(
                y_test, y_pred_bin_v4, thr_v4_vec, variant_name, arch, THRESHOLD_STRATEGY, cm_path
            )
            print(f"Zapisano macierze pomyłek: {cm_path}")

            model_v3_path = MODELS_V3_ROOT / variant_name / f"best_{arch}_v3.keras"
            y_test_prob_v3, thr_v3_vec = None, None
            if model_v3_path.exists():
                tf.keras.backend.clear_session()
                model_v3 = tf.keras.models.load_model(str(model_v3_path), compile=False)
                y_val_prob_v3 = model_v3.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
                y_test_prob_v3 = model_v3.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
                thr_v3_vec = compute_thresholds_for_strategy(y_val, y_val_prob_v3, THRESHOLD_STRATEGY)
            else:
                print(f"[INFO] Brak modelu v3 ({model_v3_path}) — pominięto test sparowany v4 vs v3.")

            boot = run_bootstrap_v4_and_paired(
                y_true=y_test,
                y_prob_v4=y_test_prob_v4,
                thr_v4=thr_v4_vec,
                y_prob_v3=y_test_prob_v3,
                thr_v3=thr_v3_vec,
                n_boot=N_BOOTSTRAP,
                seed=RANDOM_SEED,
            )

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
                    "threshold": round(float(thr_v4_dict[cls_name]), 4),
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
                f"v4 -> Macro AUC: {row['macro_auc_mean']:.4f} {row['macro_auc_ci95']} | "
                f"Macro F1: {row['macro_f1_mean']:.4f} {row['macro_f1_ci95']} | "
                f"Exact Match: {row['exact_match_mean']:.4f} {row['exact_match_ci95']}"
            )

            paired = boot["paired_v4_vs_v3"]
            if paired is not None:
                for metric_key in ["macro_auc", "micro_auc", "macro_f1", "exact_match"]:
                    md, lo, hi, pv, sig = paired[metric_key]
                    paired_rows.append({
                        "variant": variant_name,
                        "architecture": arch,
                        "metric": metric_key,
                        "delta_v4_minus_v3": round(md, 4),
                        "delta_ci95": f"[{lo:+.4f}, {hi:+.4f}]",
                        "p_value": round(pv, 4),
                        "significant_95": "TAK" if sig else "NIE",
                    })
                for cls_name in CLASS_NAMES:
                    for sub_m, dict_key in [("auc", "per_class_auc"), ("f1", "per_class_f1")]:
                        md, lo, hi, pv, sig = paired[dict_key][cls_name]
                        paired_rows.append({
                            "variant": variant_name,
                            "architecture": arch,
                            "metric": f"{sub_m}_{cls_name}",
                            "delta_v4_minus_v3": round(md, 4),
                            "delta_ci95": f"[{lo:+.4f}, {hi:+.4f}]",
                            "p_value": round(pv, 4),
                            "significant_95": "TAK" if sig else "NIE",
                        })

                md_auc, lo_auc, hi_auc, p_auc, sig_auc = paired["macro_auc"]
                md_f1, lo_f1, hi_f1, p_f1, sig_f1 = paired["macro_f1"]
                print(
                    f"Delta (v4 - v3) -> Macro AUC: {md_auc:+.4f} [{lo_auc:+.4f}, {hi_auc:+.4f}] (p={p_auc:.4f}, ist={sig_auc}) | "
                    f"Macro F1: {md_f1:+.4f} [{lo_f1:+.4f}, {hi_f1:+.4f}] (p={p_f1:.4f}, ist={sig_f1})"
                )

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        df_per_class = pd.DataFrame(per_class_rows)

        out_summary = RESULTS_DIR / f"bootstrap_summary_{THRESHOLD_STRATEGY}_v4.csv"
        out_per_class = RESULTS_DIR / f"bootstrap_per_class_{THRESHOLD_STRATEGY}_v4.csv"
        df_summary.to_csv(out_summary, index=False)
        df_per_class.to_csv(out_per_class, index=False)

        print(f"\n{'='*78}\nZAPISANO PODSUMOWANIE v4 -> {out_summary}")
        print(f"ZAPISANO PER-KLASA v4    -> {out_per_class}")

        if paired_rows:
            df_paired = pd.DataFrame(paired_rows)
            out_paired = RESULTS_DIR / f"paired_bootstrap_v4_vs_v3_{THRESHOLD_STRATEGY}.csv"
            df_paired.to_csv(out_paired, index=False)
            print(f"ZAPISANO TEST v4 vs v3   -> {out_paired}\n{'='*78}")

            print("\n--- Sparowany test istotności (Iteracja 4 - Iteracja 3) — metryki globalne ---")
            global_mask = df_paired["metric"].isin(["macro_auc", "micro_auc", "macro_f1", "exact_match"])
            print(df_paired[global_mask].to_string(index=False))

        print("\n--- Metryki per-klasa (NORM, MI, STTC, CD, HYP) — Iteracja 4 ---")
        print(df_per_class.to_string(index=False))

if __name__ == "__main__":
    main()
