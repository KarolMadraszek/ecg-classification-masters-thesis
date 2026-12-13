import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.split_and_scale_multimodal import (
    load_and_split_multimodal_variant,
    load_meta_lookup,
    extract_aligned_meta,
    clean_age_series,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_ROOT = BASE_DIR / "models" / "mp_omp4"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp4"
GRADCAM_DIR = RESULTS_DIR / "gradcam"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS_JSON = RESULTS_DIR / "optimal_thresholds_v4.json"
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
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
BATCH_SIZE = 64


def load_raw_test_info(tensor_filename, exclude_ids={"19299_lr"}):
    with h5py.File(DATA_DIR / tensor_filename, "r") as f:
        ecg_ids = np.char.strip(f["ecg_id"][:].astype(str))

    test_meta_df = load_meta_lookup(DATA_DIR / "test_meta.csv")
    test_ids = set(test_meta_df.index) - exclude_ids
    test_mask = np.isin(ecg_ids, list(test_ids))

    test_ecg_ids = ecg_ids[test_mask]
    meta_te = extract_aligned_meta(test_meta_df, test_ecg_ids, "test")
    ages = clean_age_series(meta_te["age"]).values
    sexes = meta_te["sex"].values
    return test_ecg_ids, ages, sexes

def find_nested_backbone(model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    return None


def compute_gradcam_multimodal(model, sample_3d, sample_meta, class_idx, arch):
    sig_batch = tf.cast(np.expand_dims(sample_3d, axis=0), tf.float32)
    meta_batch = tf.cast(np.expand_dims(sample_meta, axis=0), tf.float32)

    with tf.GradientTape() as tape:
        if arch == "baseline":
            x = model.get_layer("conv1")(sig_batch)
            x = model.get_layer("pool1")(x)
            x = model.get_layer("bn1")(x, training=False)

            x = model.get_layer("conv2")(x)
            x = model.get_layer("pool2")(x)
            x = model.get_layer("bn2")(x, training=False)

            x = model.get_layer("conv3")(x)
            x = model.get_layer("pool3")(x)
            conv_outputs = model.get_layer("bn3")(x, training=False)
            tape.watch(conv_outputs)

            sig_feat = model.get_layer("signal_gap")(conv_outputs)
        elif arch == "densenet121":
            backbone = find_nested_backbone(model)
            if backbone is None:
                raise ValueError("Nie znaleziono zagnieżdżonego backbone'u DenseNet121.")

            x = model.get_layer("rgb_adapter")(sig_batch)
            x = model.get_layer("resize_for_backbone")(x)
            conv_outputs = backbone(x, training=False)
            tape.watch(conv_outputs)

            x = model.get_layer("gap")(conv_outputs)
            x = model.get_layer("signal_dropout")(x, training=False)
            x = model.get_layer("signal_proj")(x)
            x = model.get_layer("signal_proj_bn")(x, training=False)
            sig_feat = model.get_layer("signal_proj_dropout")(x, training=False)
        else:
            raise ValueError(f"Nieobsługiwana architektura: {arch}")

        m = model.get_layer("meta_dense_1")(meta_batch)
        m = model.get_layer("meta_bn")(m, training=False)
        m = model.get_layer("meta_dropout")(m, training=False)
        meta_feat = model.get_layer("meta_dense_2")(m)

        fused = model.get_layer("fusion_concat")([sig_feat, meta_feat])
        fused = model.get_layer("fusion_dense")(fused)
        fused = model.get_layer("fusion_dropout")(fused, training=False)
        preds = model.get_layer("classifier")(fused)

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
        method="bilinear",
    )[0, ..., 0].numpy()

    r_max = float(np.max(resized))
    if r_max > 0:
        resized = resized / r_max
    return resized


def plot_gradcam_pair(
    sample_3d,
    heatmap,
    variant,
    arch,
    cls_name,
    case_label,
    rec_idx,
    ecg_id,
    age_val,
    sex_val,
    y_true_val,
    pred_prob,
    thr_val,
    out_path,
):
    n_atoms = sample_3d.shape[1]
    energy_ch = sample_3d[:, :, 0]

    age_str = f"{age_val:.0f} lat" if np.isfinite(age_val) else "brak"
    sex_str = f"{int(sex_val)}" if np.isfinite(sex_val) else "brak"

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), dpi=200)
    fig.suptitle(
        f"Grad-CAM (Iteracja 4 — Fuzja multimodalna) | {arch.upper()} + [age, sex] ({variant.upper()}) | Klasa: {cls_name}\n"
        f"Przypadek: {case_label} (#{rec_idx}, {ecg_id} | Wiek: {age_str}, Płeć: {sex_str}) | "
        f"Prawda: {int(y_true_val)} | Predykcja: {pred_prob:.4f} | Próg ({THRESHOLD_STRATEGY}): {thr_val:.4f}",
        fontsize=11.5,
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
    axes[1].set_title(f"Grad-CAM: Gałąź sygnałowa ({cls_name})", fontsize=11)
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
        raise FileNotFoundError(
            f"Brak pliku progów: {THRESHOLDS_JSON}. Uruchom najpierw: python -m src.evaluate_multimodal_v4"
        )

    with open(THRESHOLDS_JSON, "r", encoding="utf-8") as f:
        all_thresholds = json.load(f)

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*75}\nGENEROWANIE GRAD-CAM (ITERACJA 4) | {variant_name.upper()}\n{'='*75}")
        _, _, ((X_test, X_meta_test), y_test) = load_and_split_multimodal_variant(tensor_file)
        test_ecg_ids, test_ages, test_sexes = load_raw_test_info(tensor_file)
        assert len(test_ecg_ids) == len(X_test), "Niezgodność długości metadanych surowych z X_test!"

        model_dir = MODELS_ROOT / variant_name

        for arch in ARCHITECTURES:
            model_path = model_dir / f"best_{arch}_v4.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            key = f"{variant_name}_{arch}"
            thr_dict = all_thresholds[key][THRESHOLD_STRATEGY]

            print(f"\n--- {arch.upper()} + [age, sex] ({variant_name.upper()}) ---")
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(str(model_path), compile=False)
            y_prob = model.predict([X_test, X_meta_test], batch_size=BATCH_SIZE, verbose=0)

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
                    cases.append(("1_Best_TP", int(tp_indices[np.argmax(yp[tp_indices])])))
                if len(fn_indices) > 0:
                    cases.append(("2_Worst_FN", int(fn_indices[np.argmin(yp[fn_indices])])))
                if len(fp_indices) > 0:
                    cases.append(("3_Worst_FP", int(fp_indices[np.argmax(yp[fp_indices])])))

                for case_label, rec_idx in cases:
                    heatmap = compute_gradcam_multimodal(
                        model, X_test[rec_idx], X_meta_test[rec_idx], c_idx, arch
                    )
                    out_file = GRADCAM_DIR / f"gradcam_{variant_name}_{arch}_{cls_name}_{case_label}_v4.png"
                    plot_gradcam_pair(
                        sample_3d=X_test[rec_idx],
                        heatmap=heatmap,
                        variant=variant_name,
                        arch=arch,
                        cls_name=cls_name,
                        case_label=case_label,
                        rec_idx=rec_idx,
                        ecg_id=str(test_ecg_ids[rec_idx]),
                        age_val=float(test_ages[rec_idx]),
                        sex_val=float(test_sexes[rec_idx]),
                        y_true_val=yt[rec_idx],
                        pred_prob=float(yp[rec_idx]),
                        thr_val=thr,
                        out_path=out_file,
                    )

            print(f"Zakończono Grad-CAM dla {arch.upper()} ({variant_name.upper()}).")

    print(f"\nWszystkie mapy Grad-CAM zapisano w: {GRADCAM_DIR}")


if __name__ == "__main__":
    main()
