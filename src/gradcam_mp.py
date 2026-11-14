from pathlib import Path
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import cv2

from src.split_and_scale_mp import load_and_split_variant

DATASETS = [
    ("tensor_mp_25.h5", "mp_25"),
    ("tensor_mp_50.h5", "mp_50"),
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_omp_50.h5", "omp_50"),
]

# Domyślnie wybieramy najlepszy model (baseline) oraz najlepszy model transferowy (densenet121).
ARCHITECTURES = ['baseline', 'densenet121']

CLASS_NAMES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
base_dir = Path(__file__).resolve().parent.parent

def compute_gradcam_mp(model, sample_tensor, class_idx):
    x_in = tf.cast(sample_tensor, tf.float32)

    nested_backbone = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            nested_backbone = layer
            break

    last_conv_layer = None
    if nested_backbone is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer = layer
                break

    with tf.GradientTape() as tape:
        x = x_in
        conv_outputs = None

        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue

            try:
                x = layer(x, training=False)
            except TypeError:
                x = layer(x)

            if (nested_backbone is not None and layer == nested_backbone) or \
               (nested_backbone is None and layer == last_conv_layer):
                conv_outputs = x
                tape.watch(conv_outputs)

        preds = x
        loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        n_leads, n_atoms = sample_tensor.shape[1], sample_tensor.shape[2]
        return np.zeros((n_leads, n_atoms), dtype=np.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(conv_out, pooled_grads), axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 1e-10:
        heatmap /= max_val
    heatmap = heatmap.numpy()

    n_leads, n_atoms = sample_tensor.shape[1], sample_tensor.shape[2]
    heatmap_resized = cv2.resize(heatmap, (n_atoms, n_leads), interpolation=cv2.INTER_LINEAR)

    return heatmap_resized


def plot_gradcam_case(sample, heatmap, variant_name, arch, class_name, case_type, true_val, pred_prob, sample_idx,
                      save_dir):
    n_atoms = sample.shape[1]
    energy_matrix = sample[:, :, 0]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    title_str = (
        f"Grad-CAM | Model: {arch.upper()} ({variant_name.upper()}) | Klasa: {class_name}\n"
        f"Przypadek: {case_type} (Rekord testowy #{sample_idx}) | "
        f"Prawda: {int(true_val)} | Predykcja: {pred_prob:.4f}"
    )
    fig.suptitle(title_str, fontsize=12, fontweight='bold')

    sns.heatmap(
        energy_matrix, ax=axes[0], cmap='viridis',
        yticklabels=LEAD_NAMES, cbar_kws={'label': 'Z-score energii'}
    )
    axes[0].set_title("Wejście: Energia atomów (Kanał 0)")
    axes[0].set_xlabel(f"Indeks atomu (1 - {n_atoms})")
    axes[0].set_ylabel("Odprowadzenie EKG")

    sns.heatmap(
        heatmap, ax=axes[1], cmap='jet', vmin=0.0, vmax=1.0,
        yticklabels=LEAD_NAMES, cbar_kws={'label': 'Istotność (Grad-CAM)'}
    )
    axes[1].set_title(f"Grad-CAM: Gdzie patrzył model ({class_name})")
    axes[1].set_xlabel(f"Indeks atomu (1 - {n_atoms})")
    axes[1].set_ylabel("")

    plt.tight_layout()
    fname = f"gradcam_{variant_name}_{arch}_{class_name}_{case_type}.png"
    plt.savefig(os.path.join(save_dir, fname), dpi=150)
    plt.close(fig)


def run_gradcam_analysis():
    base_save_dir = base_dir / "results" / "mp_omp" / "gradcam"
    os.makedirs(base_save_dir, exist_ok=True)

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'=' * 60}\nGENEROWANIE GRAD-CAM: {variant_name.upper()}\n{'=' * 60}")
        _, _, (X_test, y_test) = load_and_split_variant(tensor_file)

        variant_dir = base_save_dir / variant_name
        os.makedirs(variant_dir, exist_ok=True)

        for arch in ARCHITECTURES:
            model_path = base_dir / "models" / "mp_omp" / variant_name / f"best_{arch}.keras"
            if not os.path.exists(model_path):
                print(f"Brak modelu: {model_path}")
                continue

            print(f"-> Analiza modelu: {arch.upper()}...")
            model = tf.keras.models.load_model(model_path)
            y_pred_prob = model.predict(X_test, batch_size=64, verbose=0)

            for c_idx, class_name in enumerate(CLASS_NAMES):
                y_true_c = y_test[:, c_idx]
                y_prob_c = y_pred_prob[:, c_idx]

                pos_indices = np.where(y_true_c == 1)[0]
                neg_indices = np.where(y_true_c == 0)[0]

                best_tp_idx = pos_indices[np.argmax(y_prob_c[pos_indices])]

                worst_fn_idx = pos_indices[np.argmin(y_prob_c[pos_indices])]

                worst_fp_idx = neg_indices[np.argmax(y_prob_c[neg_indices])]

                cases = [
                    ("1_Best_TP", best_tp_idx),
                    ("2_Worst_FN", worst_fn_idx),
                    ("3_Worst_FP", worst_fp_idx),
                ]

                for case_label, idx in cases:
                    sample_tensor = X_test[idx:idx + 1]
                    heatmap = compute_gradcam_mp(model, sample_tensor, c_idx)

                    plot_gradcam_case(
                        sample=X_test[idx],
                        heatmap=heatmap,
                        variant_name=variant_name,
                        arch=arch,
                        class_name=class_name,
                        case_type=case_label,
                        true_val=y_true_c[idx],
                        pred_prob=y_prob_c[idx],
                        sample_idx=idx,
                        save_dir=variant_dir
                    )

            print(f"Zapisano wykresy Grad-CAM dla {arch.upper()} w: {variant_dir}")

if __name__ == "__main__":
    run_gradcam_analysis()