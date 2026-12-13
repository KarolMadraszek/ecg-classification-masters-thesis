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

from src.split_and_scale_mp import load_and_split_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp3"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp3"
CM_DIR = RESULTS_DIR / "confusion_matrices"
GRADCAM_DIR = RESULTS_DIR / "gradcam"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CM_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_mp_25.h5", "mp_25"),
]

ARCHITECTURES = ["baseline", "densenet121", "mobilenetv2"]
GRADCAM_ARCHITECTURES = ["baseline", "densenet121"]

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

THRESHOLD_STRATEGY = "opt_youden"
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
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

def format_ci(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

def run_bootstrap(y_true, y_prob, thresholds, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n_samples = y_true.shape[0]
    y_pred_bin_full = (y_prob >= thresholds).astype(int)

    macro_aucs, micro_aucs = [], []
    macro_f1s, macro_precs, macro_recalls, exact_accs = [], [], [], []
    per_class_aucs, per_class_f1s, per_class_precs, per_class_recalls = [], [], [], []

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
    }

def plot_confusion_matrices(y_true, y_pred_bin, thresholds, variant, arch, strategy, out_path):
    cms = multilabel_confusion_matrix(y_true, y_pred_bin)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), dpi=200)
    fig.suptitle(
        f"Macierze pomyłek (Iteracja 3 — Focal Loss | Próg: {strategy}) | {arch.upper()} — {variant.upper()}",
        fontsize=13,
        fontweight="bold",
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
                    color=color, fontsize=9, fontweight="bold",
                )

        if idx == 0:
            ax.set_ylabel("Klasa rzeczywista", fontsize=10)
        ax.set_xlabel("Klasa przewidziana", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def compute_gradcam_v3(model, sample_3d, class_idx):
    x = tf.cast(np.expand_dims(sample_3d, axis=0), tf.float32)
    conv_outputs = None

    with tf.GradientTape() as tape:
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            if isinstance(layer, tf.keras.Model):
                x = layer(x, training=False)
            else:
                try:
                    x = layer(x, training=False)
                except TypeError:
                    x = layer(x)

            if len(x.shape) == 4:
                tape.watch(x)
                conv_outputs = x

        prob = tf.clip_by_value(x[:, class_idx], 1e-6, 1.0 - 1e-6)
        class_score = tf.math.log(prob / (1.0 - prob))

    if conv_outputs is None:
        return np.zeros((sample_3d.shape[0], sample_3d.shape[1]), dtype=np.float32)

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        return np.zeros((sample_3d.shape[0], sample_3d.shape[1]), dtype=np.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    heatmap_4d = heatmap[tf.newaxis, ..., tf.newaxis]
    resized = tf.image.resize(
        heatmap_4d,
        size=(sample_3d.shape[0], sample_3d.shape[1]),
        method="bilinear",
    )[0, ..., 0].numpy()

    r_max = float(np.max(resized))
    if r_max > 0:
        resized = resized / r_max
    return resized

def plot_gradcam_pair(
    sample_3d, heatmap, variant, arch, cls_name, case_label,
    rec_idx, y_true_val, pred_prob, thr_val, out_path
):
    n_atoms = sample_3d.shape[1]
    energy_ch = sample_3d[:, :, 0]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), dpi=200)
    fig.suptitle(
        f"Grad-CAM (Iteracja 3 — Focal Loss) | Model: {arch.upper()} ({variant.upper()}) | Klasa: {cls_name}\n"
        f"Przypadek: {case_label} (Rekord testowy #{rec_idx}) | Prawda: {int(y_true_val)} | "
        f"Predykcja: {pred_prob:.4f} | Próg ({THRESHOLD_STRATEGY}): {thr_val:.4f}",
        fontsize=12,
        fontweight="bold",
    )

    atom_ticks = np.arange(n_atoms)
    atom_labels = [str(i + 1) for i in range(n_atoms)]

    im0 = axes[0].imshow(energy_ch, aspect="auto", cmap="viridis")
    axes[0].set_title("Wejście: Energia atomów (Kanał 0)", fontsize=11)
    axes[0].set_xlabel(f"Indeks atomu (1 - {n_atoms})")
    axes[0].set_ylabel("Odprowadzenie EKG")
    axes[0].set_yticks(np.arange(len(LEADS)))
    axes[0].set_yticklabels(LEADS)
    axes[0].set_xticks(atom_ticks)
    axes[0].set_xticklabels(atom_labels, rotation=90, fontsize=8)
    cbar0 = plt.colorbar(im0, ax=axes[0])
    cbar0.set_label("Z-score energii")

    im1 = axes[1].imshow(heatmap, aspect="auto", cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Grad-CAM: Gdzie patrzył model ({cls_name})", fontsize=11)
    axes[1].set_xlabel(f"Indeks atomu (1 - {n_atoms})")
    axes[1].set_yticks(np.arange(len(LEADS)))
    axes[1].set_yticklabels(LEADS)
    axes[1].set_xticks(atom_ticks)
    axes[1].set_xticklabels(atom_labels, rotation=90, fontsize=8)
    cbar1 = plt.colorbar(im1, ax=axes[1])
    cbar1.set_label("Istotność (Grad-CAM)")

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    old_gradcams = list(GRADCAM_DIR.glob("*.png"))
    for f in old_gradcams:
        f.unlink()
    if old_gradcams:
        print(f"Usunięto {len(old_gradcams)} starych plików Grad-CAM przed wygenerowaniem poprawionych.")

    eval_rows = []
    all_thresholds = {}
    boot_summary_rows = []
    boot_per_class_rows = []

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*78}\nODŚWIEŻANIE WYNIKÓW ITERACJI 3 (ETYKIETY: {CLASS_NAMES}) | {variant_name.upper()}\n{'='*78}")
        _, (X_val, y_val), (X_test, y_test) = load_and_split_variant(tensor_file)
        model_dir = MODELS_ROOT / variant_name

        for arch in ARCHITECTURES:
            model_path = model_dir / f"best_{arch}_v3.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            print(f"\n--- {arch.upper()} ({variant_name.upper()}) ---")
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(str(model_path), compile=False)

            y_val_prob = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
            y_test_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)

            strategies = {
                "fixed_0.5": {c: 0.5 for c in CLASS_NAMES},
                "opt_f1": find_optimal_thresholds_fbeta(y_val, y_val_prob, beta=1.0),
                "opt_f2": find_optimal_thresholds_fbeta(y_val, y_val_prob, beta=2.0),
                "opt_youden": find_optimal_thresholds_youden(y_val, y_val_prob),
            }
            all_thresholds[f"{variant_name}_{arch}"] = strategies

            for strat_name, thr_dict in strategies.items():
                m = evaluate_predictions(y_test, y_test_prob, thr_dict)
                eval_rows.append({
                    "variant": variant_name,
                    "architecture": arch,
                    "threshold_strategy": strat_name,
                    **m,
                })

            thr_dict = strategies[THRESHOLD_STRATEGY]
            thr_vec = np.array([thr_dict[c] for c in CLASS_NAMES], dtype=np.float32)
            y_pred_bin = (y_test_prob >= thr_vec).astype(int)

            cm_path = CM_DIR / f"cm_{variant_name}_{arch}_{THRESHOLD_STRATEGY}_v3.png"
            plot_confusion_matrices(
                y_test, y_pred_bin, thr_vec, variant_name, arch, THRESHOLD_STRATEGY, cm_path
            )

            boot = run_bootstrap(y_test, y_test_prob, thr_vec, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED)
            b_row = {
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
                b_row[f"{cls_low}_auc_mean"] = round(c_stats["auc"][0], 4)
                b_row[f"{cls_low}_auc_ci95"] = f"[{c_stats['auc'][1]:.4f}, {c_stats['auc'][2]:.4f}]"
                b_row[f"{cls_low}_f1_mean"] = round(c_stats["f1"][0], 4)
                b_row[f"{cls_low}_f1_ci95"] = f"[{c_stats['f1'][1]:.4f}, {c_stats['f1'][2]:.4f}]"
                b_row[f"{cls_low}_recall_mean"] = round(c_stats["recall"][0], 4)
                b_row[f"{cls_low}_recall_ci95"] = f"[{c_stats['recall'][1]:.4f}, {c_stats['recall'][2]:.4f}]"

                boot_per_class_rows.append({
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

            boot_summary_rows.append(b_row)
            print(
                f"Macro AUC: {b_row['macro_auc_mean']:.4f} {b_row['macro_auc_ci95']} | "
                f"Macro F1: {b_row['macro_f1_mean']:.4f} {b_row['macro_f1_ci95']} | "
                f"Exact Match: {b_row['exact_match_mean']:.4f} {b_row['exact_match_ci95']}"
            )

            if arch in GRADCAM_ARCHITECTURES:
                for c_idx, cls_name in enumerate(CLASS_NAMES):
                    thr = float(thr_dict[cls_name])
                    yt = y_test[:, c_idx]
                    yp = y_test_prob[:, c_idx]
                    yb = (yp >= thr).astype(int)

                    tp_idx = np.where((yt == 1) & (yb == 1))[0]
                    fn_idx = np.where((yt == 1) & (yb == 0))[0]
                    fp_idx = np.where((yt == 0) & (yb == 1))[0]

                    cases = []
                    if len(tp_idx) > 0:
                        cases.append(("1_Best_TP", int(tp_idx[np.argmax(yp[tp_idx])])))
                    if len(fn_idx) > 0:
                        cases.append(("2_Worst_FN", int(fn_idx[np.argmin(yp[fn_idx])])))
                    if len(fp_idx) > 0:
                        cases.append(("3_Worst_FP", int(fp_idx[np.argmax(yp[fp_idx])])))

                    for case_label, rec_idx in cases:
                        heatmap = compute_gradcam_v3(model, X_test[rec_idx], c_idx)
                        out_gc = GRADCAM_DIR / f"gradcam_{variant_name}_{arch}_{cls_name}_{case_label}_v3.png"
                        plot_gradcam_pair(
                            X_test[rec_idx], heatmap, variant_name, arch, cls_name,
                            case_label, rec_idx, yt[rec_idx], float(yp[rec_idx]), thr, out_gc
                        )
                print(f"Wygenerowano poprawione mapy Grad-CAM dla {arch.upper()} ({variant_name.upper()}).")

    pd.DataFrame(eval_rows).to_csv(RESULTS_DIR / "evaluation_summary_v3.csv", index=False)
    with open(RESULTS_DIR / "optimal_thresholds_v3.json", "w", encoding="utf-8") as f:
        json.dump(all_thresholds, f, indent=2)

    df_boot_sum = pd.DataFrame(boot_summary_rows)
    df_boot_pc = pd.DataFrame(boot_per_class_rows)
    df_boot_sum.to_csv(RESULTS_DIR / f"bootstrap_summary_{THRESHOLD_STRATEGY}_v3.csv", index=False)
    df_boot_pc.to_csv(RESULTS_DIR / f"bootstrap_per_class_{THRESHOLD_STRATEGY}_v3.csv", index=False)

    print(f"\n{'='*78}")
    print("ZAKOŃCZONO ODŚWIEŻANIE ITERACJI 3 (wszystkie CSV, JSON, CM i Grad-CAM zaktualizowane).")
    print(f"{'='*78}\n")
    print("--- Zaktualizowane metryki per-klasa (NORM, MI, STTC, CD, HYP) — Iteracja 3 ---")
    print(df_boot_pc.to_string(index=False))

if __name__ == "__main__":
    main()
