import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import inspect
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.split_and_scale_mp import load_and_split_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp3"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp3"
GRADCAM_DIR = RESULTS_DIR / "gradcam"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS_JSON = RESULTS_DIR / "optimal_thresholds_v3.json"
THRESHOLD_STRATEGY = "opt_youden"

DATASETS = [
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_mp_25.h5", "mp_25"),
]

ARCHITECTURES = [
    "baseline",
    "densenet121",
]

CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
BATCH_SIZE = 64


def call_layer_infer(layer, x):
    sig = inspect.signature(layer.call)
    if "training" in sig.parameters:
        return layer(x, training=False)
    return layer(x)


def get_layer_output_ndim(layer):
    try:
        shape = layer.output.shape
        return len(shape)
    except Exception:
        return -1


def find_last_4d_layer(model_obj):
    for layer in reversed(model_obj.layers):
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if get_layer_output_ndim(layer) == 4:
            return layer
    return None


def compute_gradcam(model, sample_3d, class_idx):
    img_batch = tf.cast(np.expand_dims(sample_3d, axis=0), tf.float32)

    backbone_idx = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            backbone_idx = idx
            break

    with tf.GradientTape() as tape:
        if backbone_idx is not None:
            backbone = model.layers[backbone_idx]
            pre_layers = [
                l for l in model.layers[:backbone_idx]
                if not isinstance(l, tf.keras.layers.InputLayer)
            ]
            post_layers = model.layers[backbone_idx + 1:]

            last_4d = find_last_4d_layer(backbone)
            if last_4d is None:
                raise ValueError(f"Nie znaleziono warstwy 4D w backbone {backbone.name}")

            x = img_batch
            for l in pre_layers:
                x = call_layer_infer(l, x)

            if last_4d.output is backbone.output:
                conv_outputs = call_layer_infer(backbone, x)
                x = conv_outputs
            else:
                sub_backbone = tf.keras.Model(
                    inputs=backbone.inputs,
                    outputs=[last_4d.output, backbone.output]
                )
                conv_outputs, x = sub_backbone(x, training=False)

            tape.watch(conv_outputs)
            for l in post_layers:
                x = call_layer_infer(l, x)
            preds = x
        else:
            last_4d = find_last_4d_layer(model)
            if last_4d is None:
                raise ValueError("Nie znaleziono warstwy 4D w modelu bazowym.")

            try:
                grad_model = tf.keras.Model(
                    inputs=model.inputs,
                    outputs=[last_4d.output, model.output]
                )
                conv_outputs, preds = grad_model(img_batch, training=False)
                tape.watch(conv_outputs)
            except Exception:
                x = img_batch
                conv_outputs = None
                for l in model.layers:
                    if isinstance(l, tf.keras.layers.InputLayer):
                        continue
                    x = call_layer_infer(l, x)
                    if l is last_4d:
                        conv_outputs = x
                        tape.watch(conv_outputs)
                preds = x

        prob = tf.clip_by_value(preds[:, class_idx], 1e-6, 1.0 - 1e-6)
        class_score = tf.math.log(prob / (1.0 - prob))

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        return np.zeros((sample_3d.shape[0], sample_3d.shape[1]), dtype=np.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    heatmap_4d = heatmap[tf.newaxis, ..., tf.newaxis]
    resized = tf.image.resize(
        heatmap_4d,
        size=(sample_3d.shape[0], sample_3d.shape[1]),
        method="bilinear"
    )[0, ..., 0].numpy()

    r_max = float(np.max(resized))
    if r_max > 0:
        resized = resized / r_max
    return resized


def plot_gradcam_pair(sample_3d, heatmap, variant, arch, cls_name, case_label, rec_idx, y_true_val, pred_prob, thr_val, out_path):
    n_atoms = sample_3d.shape[1]
    energy_ch = sample_3d[:, :, 0]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), dpi=200)
    fig.suptitle(
        f"Grad-CAM (Iteracja 3 — Focal Loss) | Model: {arch.upper()} ({variant.upper()}) | Klasa: {cls_name}\n"
        f"Przypadek: {case_label} (Rekord testowy #{rec_idx}) | Prawda: {int(y_true_val)} | "
        f"Predykcja: {pred_prob:.4f} | Próg ({THRESHOLD_STRATEGY}): {thr_val:.4f}",
        fontsize=12,
        fontweight="bold"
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
    if not THRESHOLDS_JSON.exists():
        raise FileNotFoundError(f"Brak pliku progów: {THRESHOLDS_JSON}")

    with open(THRESHOLDS_JSON, "r", encoding="utf-8") as f:
        all_thresholds = json.load(f)

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*70}\nGENEROWANIE GRAD-CAM (ITERACJA 3) | {variant_name.upper()}\n{'='*70}")
        _, _, (X_test, y_test) = load_and_split_variant(tensor_file)
        model_dir = MODELS_ROOT / variant_name

        for arch in ARCHITECTURES:
            model_path = model_dir / f"best_{arch}_v3.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            key = f"{variant_name}_{arch}"
            thr_dict = all_thresholds[key][THRESHOLD_STRATEGY]

            print(f"\n--- {arch.upper()} ({variant_name.upper()}) ---")
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(str(model_path), compile=False)
            y_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)

            for c_idx, cls_name in enumerate(CLASS_NAMES):
                thr = float(thr_dict[cls_name])
                yt = y_test[:, c_idx]
                yp = y_prob[:, c_idx]
                yb = (yp >= thr).astype(int)

                tp_indices = np.where((yt == 1) & (yb == 1))[0]
                fn_indices = np.where((yt == 1) & (yb == 0))[0]
                fp_indices = np.where((yt == 0) & (yb == 1))[0]

                cases = []
                if len(tp_indices) > 0:
                    best_tp = int(tp_indices[np.argmax(yp[tp_indices])])
                    cases.append(("1_Best_TP", best_tp))
                if len(fn_indices) > 0:
                    worst_fn = int(fn_indices[np.argmin(yp[fn_indices])])
                    cases.append(("2_Worst_FN", worst_fn))
                if len(fp_indices) > 0:
                    worst_fp = int(fp_indices[np.argmax(yp[fp_indices])])
                    cases.append(("3_Worst_FP", worst_fp))

                for case_label, rec_idx in cases:
                    heatmap = compute_gradcam(model, X_test[rec_idx], c_idx)
                    out_file = GRADCAM_DIR / f"gradcam_{variant_name}_{arch}_{cls_name}_{case_label}_v3.png"
                    plot_gradcam_pair(
                        sample_3d=X_test[rec_idx],
                        heatmap=heatmap,
                        variant=variant_name,
                        arch=arch,
                        cls_name=cls_name,
                        case_label=case_label,
                        rec_idx=rec_idx,
                        y_true_val=yt[rec_idx],
                        pred_prob=float(yp[rec_idx]),
                        thr_val=thr,
                        out_path=out_file
                    )

            print(f"Zakończono Grad-CAM dla {arch.upper()} ({variant_name.upper()}).")

    print(f"\nWszystkie mapy Grad-CAM zapisano w: {GRADCAM_DIR}")


if __name__ == "__main__":
    main()
