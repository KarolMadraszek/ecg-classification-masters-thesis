from pathlib import Path
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score,
    hamming_loss, multilabel_confusion_matrix
)
from src.split_and_scale_mp import load_and_split_variant

DATASETS = [
    ("tensor_mp_25.h5", "mp_25"),
    ("tensor_mp_50.h5", "mp_50"),
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_omp_50.h5", "omp_50"),
]

ARCHITECTURES = ['baseline', 'resnet50v2', 'efficientnetb0', 'mobilenetv2', 'densenet121']
CLASS_NAMES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
THRESHOLD = 0.5
N_BOOTSTRAP = 1000
base_dir = Path(__file__).resolve().parent.parent

def compute_bootstrap(y_true, y_pred_prob, n_iterations=1000, seed=42):
    rng = np.random.RandomState(seed)
    n_samples = len(y_true)
    aucs, f1s = [], []

    for _ in range(n_iterations):
        idx = rng.randint(0, n_samples, n_samples)
        y_t = y_true[idx]
        y_p = y_pred_prob[idx]

        if len(np.unique(y_t, axis=0)) < 2 or np.any(y_t.sum(axis=0) == 0):
            continue

        y_bin = (y_p >= THRESHOLD).astype(int)
        aucs.append(roc_auc_score(y_t, y_p, average='macro'))
        f1s.append(f1_score(y_t, y_bin, average='macro', zero_division=0))

    auc_mean, auc_std = np.mean(aucs), np.std(aucs)
    auc_ci = np.percentile(aucs, [2.5, 97.5])

    f1_mean, f1_std = np.mean(f1s), np.std(f1s)
    f1_ci = np.percentile(f1s, [2.5, 97.5])

    return {
        "ROC-AUC (Średnia ± STD)": f"{auc_mean:.4f} ± {auc_std:.4f}",
        "ROC-AUC 95% CI": f"[{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]",
        "F1-score (Średnia ± STD)": f"{f1_mean:.4f} ± {f1_std:.4f}",
        "F1-score 95% CI": f"[{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]",
    }


def plot_confusion_matrices(y_true, y_pred_bin, variant_name, arch, save_dir):
    cms = multilabel_confusion_matrix(y_true, y_pred_bin)
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"Macierze pomyłek - {arch.upper()} ({variant_name.upper()})", fontsize=14)

    for i, (cm, label) in enumerate(zip(cms, CLASS_NAMES)):
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[i],
            xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1']
        )
        axes[i].set_title(label)

    plt.tight_layout()
    out_file = os.path.join(save_dir, f"cm_{variant_name}_{arch}.png")
    plt.savefig(out_file, dpi=150)
    plt.close(fig)


def run_evaluation():
    results_dir = os.path.join("results", "mp_omp")
    os.makedirs(results_dir, exist_ok=True)

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*60}\nEWALUACJA WARIANTU: {variant_name.upper()}\n{'='*60}")
        _, _, (X_test, y_test) = load_and_split_variant(tensor_file)

        eval_rows = []
        boot_rows = []

        for arch in ARCHITECTURES:
            model_path = base_dir / 'models' / 'mp_omp' / variant_name / f"best_{arch}.keras"
            if not os.path.exists(model_path):
                print(f"Brak pliku modelu: {model_path} — pomijam.")
                continue

            print(f"-> Przetwarzanie modelu: {arch.upper()}...")
            model = tf.keras.models.load_model(model_path)
            y_pred_prob = model.predict(X_test, batch_size=64, verbose=0)
            y_pred_bin = (y_pred_prob >= THRESHOLD).astype(int)

            macro_auc = roc_auc_score(y_test, y_pred_prob, average='macro')
            macro_f1 = f1_score(y_test, y_pred_bin, average='macro', zero_division=0)
            macro_rec = recall_score(y_test, y_pred_bin, average='macro', zero_division=0)
            h_loss = hamming_loss(y_test, y_pred_bin)
            recalls_per_class = recall_score(y_test, y_pred_bin, average=None, zero_division=0)

            eval_rows.append({
                "Model": arch,
                "Macro_ROC_AUC": round(macro_auc, 4),
                "Macro_F1": round(macro_f1, 4),
                "Macro_Recall": round(macro_rec, 4),
                "Hamming_Loss": round(h_loss, 4),
                "Recall_NORM": round(recalls_per_class[0], 4),
                "Recall_MI": round(recalls_per_class[1], 4),
                "Recall_STTC": round(recalls_per_class[2], 4),
                "Recall_CD": round(recalls_per_class[3], 4),
                "Recall_HYP": round(recalls_per_class[4], 4),
            })

            boot_stats = compute_bootstrap(y_test, y_pred_prob, n_iterations=N_BOOTSTRAP)
            boot_rows.append({"Model": arch, **boot_stats})

            plot_confusion_matrices(y_test, y_pred_bin, variant_name, arch, results_dir)

        if eval_rows:
            df_eval = pd.DataFrame(eval_rows)
            df_boot = pd.DataFrame(boot_rows)

            eval_csv = os.path.join(results_dir, f"eval_results_{variant_name}.csv")
            boot_csv = os.path.join(results_dir, f"bootstrap_results_{variant_name}.csv")

            df_eval.to_csv(eval_csv, index=False)
            df_boot.to_csv(boot_csv, index=False)

            print(f"\n--- WYNIKI GŁÓWNE ({variant_name.upper()}) ---")
            print(df_eval.to_string(index=False))
            print(f"\n--- WYNIKI STATYSTYCZNE BOOTSTRAP ({variant_name.upper()}) ---")
            print(df_boot.to_string(index=False))

if __name__ == "__main__":
    run_evaluation()