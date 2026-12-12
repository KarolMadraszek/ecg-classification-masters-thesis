import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.split_and_scale_mp import load_and_split_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp2"
GRADCAM_DIR = BASE_DIR / "results" / "mp_omp2" / "gradcam"

DATASETS = [
    ("tensor_mp_25.h5", "mp_25"),
    ("tensor_mp_50.h5", "mp_50"),
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_omp_50.h5", "omp_50"),
]

ARCHITECTURES = [
    "baseline",
    "densenet121",
]

CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
BATCH_SIZE = 64


def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D, tf.keras.layers.DepthwiseConv2D)):
            return layer
    return None


def compute_gradcam_heatmap(model, img_array, class_idx):
    img_tensor = tf.cast(img_array, tf.float32)

    backbone_idx = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            backbone_idx = idx
            break

    if backbone_idx is None:
        last_conv = find_last_conv_layer(model)
        if last_conv is None:
            raise ValueError("Nie znaleziono warstwy Conv2D w modelu.")

        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[last_conv.output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_tensor, training=False)
            class_channel = preds[:, class_idx]
    else:
        backbone = model.layers[backbone_idx]
        last_conv = find_last_conv_layer(backbone)
        if last_conv is None:
            raise ValueError(f"Nie znaleziono warstwy Conv2D w backbone {backbone.name}.")

        backbone_extractor = tf.keras.Model(
            inputs=backbone.inputs,
            outputs=[last_conv.output, backbone.output]
        )

        with tf.GradientTape() as tape:
            x = img_tensor
            for layer in model.layers[:backbone_idx]:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                x = layer(x, training=False)

            conv_outputs, x = backbone_extractor(x, training=False)

            for layer in model.layers[backbone_idx + 1:]:
                x = layer(x, training=False)

            preds = x
            class_channel = preds[:, class_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    target_h, target_w = img_array.shape[1], img_array.shape[2]
    heatmap_resized = tf.image.resize(
        heatmap[..., tf.newaxis],
        size=(target_h, target_w),
        method="bilinear"
    ).numpy().squeeze()

    return heatmap_resized


def plot_gradcam_case(sample, heatmap, variant_name, arch, cls_name, case_name, sample_idx, y_true_val, y_pred_val, out_path):
    n_atoms = sample.shape[1]
    energy_channel = sample[:, :, 0]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=200)
    fig.suptitle(
        f"Grad-CAM (Iteracja 2) | Model: {arch.upper()} ({variant_name.upper()}) | Klasa: {cls_name}\n"
        f"Przypadek: {case_name} (Rekord testowy #{sample_idx}) | Prawda: {int(y_true_val)} | Predykcja: {y_pred_val:.4f}",
        fontsize=12,
        fontweight="bold"
    )

    xticks = np.arange(0, n_atoms, 2 if n_atoms >= 40 else 1)

    im0 = axes[0].imshow(energy_channel, aspect="auto", cmap="viridis")
    axes[0].set_title("Wejście: Energia atomów (Kanał 0)")
    axes[0].set_yticks(range(len(LEADS)))
    axes[0].set_yticklabels(LEADS)
    axes[0].set_xticks(xticks)
    axes[0].set_xticklabels(xticks, rotation=90, fontsize=8)
    axes[0].set_xlabel(f"Indeks atomu (1 - {n_atoms})")
    axes[0].set_ylabel("Odprowadzenie EKG")
    cbar0 = fig.colorbar(im0, ax=axes[0])
    cbar0.set_label("Z-score energii")

    im1 = axes[1].imshow(heatmap, aspect="auto", cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Grad-CAM: Gdzie patrzył model ({cls_name})")
    axes[1].set_yticks(range(len(LEADS)))
    axes[1].set_yticklabels(LEADS)
    axes[1].set_xticks(xticks)
    axes[1].set_xticklabels(xticks, rotation=90, fontsize=8)
    axes[1].set_xlabel(f"Indeks atomu (1 - {n_atoms})")
    cbar1 = fig.colorbar(im1, ax=axes[1])
    cbar1.set_label("Istotność (Grad-CAM)")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def select_cases(y_true_col, y_pred_col):
    cases = {}
    pos_indices = np.where(y_true_col == 1)[0]
    neg_indices = np.where(y_true_col == 0)[0]

    if len(pos_indices) > 0:
        cases["1_Best_TP"] = int(pos_indices[np.argmax(y_pred_col[pos_indices])])
        cases["2_Worst_FN"] = int(pos_indices[np.argmin(y_pred_col[pos_indices])])
    if len(neg_indices) > 0:
        cases["3_Worst_FP"] = int(neg_indices[np.argmax(y_pred_col[neg_indices])])

    return cases


def main():
    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*65}\nGRAD-CAM (ITERACJA 2) | WARIANT: {variant_name.upper()}\n{'='*65}")
        _, _, (X_test, y_test) = load_and_split_variant(tensor_file)

        out_dir = GRADCAM_DIR / variant_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for arch in ARCHITECTURES:
            model_path = MODELS_ROOT / variant_name / f"best_{arch}_v2.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            print(f"Generowanie Grad-CAM dla: {arch.upper()} ({variant_name.upper()})...")
            tf.keras.backend.clear_session()

            model = tf.keras.models.load_model(str(model_path), compile=False)
            y_pred_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)

            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                cases = select_cases(y_test[:, cls_idx], y_pred_prob[:, cls_idx])

                for case_name, sample_idx in cases.items():
                    sample = X_test[sample_idx]
                    heatmap = compute_gradcam_heatmap(model, sample[np.newaxis, ...], cls_idx)

                    filename = f"gradcam_{variant_name}_{arch}_{cls_name}_{case_name}_v2.png"
                    plot_gradcam_case(
                        sample=sample,
                        heatmap=heatmap,
                        variant_name=variant_name,
                        arch=arch,
                        cls_name=cls_name,
                        case_name=case_name,
                        sample_idx=sample_idx,
                        y_true_val=y_test[sample_idx, cls_idx],
                        y_pred_val=y_pred_prob[sample_idx, cls_idx],
                        out_path=out_dir / filename
                    )

            print(f"Zapisano mapy Grad-CAM w: {out_dir}")


if __name__ == "__main__":
    main()