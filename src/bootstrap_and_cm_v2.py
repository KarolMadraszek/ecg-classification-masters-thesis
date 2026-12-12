import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    multilabel_confusion_matrix
)

from src.split_and_scale_mp import load_and_split_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp2"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp2"
CM_DIR = RESULTS_DIR / "confusion_matrices"
CM_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("tensor_mp_25.h5", "mp_25"),
    ("tensor_mp_50.h5", "mp_50"),
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_omp_50.h5", "omp_50"),
]

ARCHITECTURES = [
    "baseline",
    "resnet50v2",
    "efficientnetb0",
    "mobilenetv2",
    "densenet121"
]

CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]
THRESHOLD = 0.5
BATCH_SIZE = 64
N_BOOTSTRAPS = 1000
RANDOM_SEED = 42


def bootstrap_metrics(y_true, y_prob, n_bootstraps=1000, threshold=0.5, seed=42):
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    y_bin = (y_prob >= threshold).astype(int)

    macro_aucs = []
    micro_aucs = []
    macro_f1s = []

    for _ in range(n_bootstraps):
        indices = rng.integers(0, n_samples, size=n_samples)
        y_t = y_true[indices]
        y_p = y_prob[indices]
        y_b = y_bin[indices]

        if np.any(y_t.sum(axis=0) == 0) or np.any(y_t.sum(axis=0) == n_samples):
            continue

        macro_aucs.append(roc_auc_score(y_t, y_p, average="macro"))
        micro_aucs.append(roc_auc_score(y_t, y_p, average="micro"))
        macro_f1s.append(f1_score(y_t, y_b, average="macro", zero_division=0))

    def summarize(values):
        arr = np.array(values)
        return (
            round(float(np.mean(arr)), 4),
            round(float(np.percentile(arr, 2.5)), 4),
            round(float(np.percentile(arr, 97.5)), 4),
        )

    m_auc_mean, m_auc_lo, m_auc_hi = summarize(macro_aucs)
    mi_auc_mean, mi_auc_lo, mi_auc_hi = summarize(micro_aucs)
    m_f1_mean, m_f1_lo, m_f1_hi = summarize(macro_f1s)

    return {
        "macro_auc_mean": m_auc_mean,
        "macro_auc_ci95": f"[{m_auc_lo:.4f}, {m_auc_hi:.4f}]",
        "micro_auc_mean": mi_auc_mean,
        "micro_auc_ci95": f"[{mi_auc_lo:.4f}, {mi_auc_hi:.4f}]",
        "macro_f1_mean": m_f1_mean,
        "macro_f1_ci95": f"[{m_f1_lo:.4f}, {m_f1_hi:.4f}]",
    }


def plot_multilabel_cm(y_true, y_pred_bin, variant_name, arch, out_path):
    cms = multilabel_confusion_matrix(y_true, y_pred_bin)
    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(18, 3.8), dpi=300)
    fig.suptitle(
        f"Macierze pomyłek (Iteracja 2) | {arch.upper()} — {variant_name.upper()} (próg={THRESHOLD})",
        fontsize=13,
        fontweight="bold"
    )

    for idx, (cm, cls_name) in enumerate(zip(cms, CLASS_NAMES)):
        ax = axes[idx]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)

        ax.set_title(f"Klasa: {cls_name}", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Brak (0)", "Obecna (1)"], fontsize=9)
        ax.set_yticklabels(["Brak (0)", "Obecna (1)"], fontsize=9)

        if idx == 0:
            ax.set_ylabel("Prawda", fontsize=10)
        ax.set_xlabel("Predykcja", fontsize=10)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(
                    j, i, f"{labels[i][j]}\n{cm[i, j]}",
                    ha="center", va="center", color=color, fontsize=10, fontweight="bold"
                )

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    bootstrap_rows = []

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*65}\nBOOTSTRAPPING & CM (ITERACJA 2) | WARIANT: {variant_name.upper()}\n{'='*65}")
        _, _, (X_test, y_test) = load_and_split_variant(tensor_file)
        model_dir = MODELS_ROOT / variant_name

        for arch in ARCHITECTURES:
            model_path = model_dir / f"best_{arch}_v2.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            print(f"Przetwarzanie: {arch.upper()} ({variant_name.upper()})...")
            tf.keras.backend.clear_session()

            model = tf.keras.models.load_model(str(model_path), compile=False)
            y_pred_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
            y_pred_bin = (y_pred_prob >= THRESHOLD).astype(int)

            ci_stats = bootstrap_metrics(
                y_test, y_pred_prob,
                n_bootstraps=N_BOOTSTRAPS,
                threshold=THRESHOLD,
                seed=RANDOM_SEED
            )
            bootstrap_rows.append({
                "variant": variant_name,
                "architecture": arch,
                **ci_stats
            })

            cm_path = CM_DIR / f"cm_{variant_name}_{arch}_v2.png"
            plot_multilabel_cm(y_test, y_pred_bin, variant_name, arch, cm_path)

    if bootstrap_rows:
        df_ci = pd.DataFrame(bootstrap_rows)
        df_ci = df_ci.sort_values(by=["variant", "macro_auc_mean"], ascending=[True, False])
        out_csv = RESULTS_DIR / "bootstrap_ci_v2.csv"
        df_ci.to_csv(out_csv, index=False)

        print(f"\n{'='*65}\nWYNIKI BOOTSTRAPPINGU (N={N_BOOTSTRAPS}) -> {out_csv}\n{'='*65}")
        print(df_ci.to_string(index=False))
        print(f"\nMacierze pomyłek zapisano w: {CM_DIR}")


if __name__ == "__main__":
    main()