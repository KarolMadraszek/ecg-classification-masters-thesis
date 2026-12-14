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
MODELS_V5_ROOT = BASE_DIR / "models" / "mp_omp5"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp5_v6"
CONFIG_JSON = RESULTS_DIR / "final_v5_v6_config_and_thresholds.json"

GRADCAM_V5_DIR = RESULTS_DIR / "gradcam" / "v5_optuna"
GRADCAM_V6_DIR = RESULTS_DIR / "gradcam" / "v6_ensemble"
GRADCAM_V5_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_V6_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
THRESHOLD_STRATEGY = "opt_youden"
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


def compute_gradcam_optuna_baseline(model, sample_3d, sample_meta, class_idx):
    sig_batch = tf.cast(np.expand_dims(sample_3d, axis=0), tf.float32)
    meta_batch = tf.cast(np.expand_dims(sample_meta, axis=0), tf.float32)

    with tf.GradientTape() as tape:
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

def select_diagnostic_cases(yt, yp, thr):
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
    return cases

def plot_gradcam_v5_single(
    sample_3d, heatmap, variant_name, cls_name, case_label,
    rec_idx, ecg_id, age_val, sex_val, y_true_val, pred_prob, thr_val, out_path
):
    n_atoms = sample_3d.shape[1]
    energy_ch = sample_3d[:, :, 0]
    age_str = f"{age_val:.0f} lat" if np.isfinite(age_val) else "brak"
    sex_str = f"{int(sex_val)}" if np.isfinite(sex_val) else "brak"

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), dpi=200)
    fig.suptitle(
        f"Grad-CAM (Iteracja 5 — Optuna Baseline) | {variant_name.upper()} + [age, sex] | Klasa: {cls_name}\n"
        f"Przypadek: {case_label} (#{rec_idx}, {ecg_id} | Wiek: {age_str}, Płeć: {sex_str}) | "
        f"Prawda: {int(y_true_val)} | Predykcja: {pred_prob:.4f} | Próg ({THRESHOLD_STRATEGY}): {thr_val:.4f}",
        fontsize=11.5,
        fontweight="bold",
    )

    atom_ticks = np.arange(n_atoms)
    atom_labels = [str(i + 1) for i in range(n_atoms)]

    im0 = axes[0].imshow(energy_ch, aspect="auto", cmap="viridis")
    axes[0].set_title(f"Wejście ({variant_name.upper()}): Energia atomów (Kanał 0)", fontsize=11)
    axes[0].set_xlabel(f"Indeks atomu (1 - {n_atoms})")
    axes[0].set_ylabel("Odprowadzenie EKG")
    axes[0].set_yticks(np.arange(len(LEADS)))
    axes[0].set_yticklabels(LEADS)
    axes[0].set_xticks(atom_ticks)
    axes[0].set_xticklabels(atom_labels, rotation=90, fontsize=8)
    plt.colorbar(im0, ax=axes[0], label="Z-score energii")

    im1 = axes[1].imshow(heatmap, aspect="auto", cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Grad-CAM: Gałąź sygnałowa ({cls_name})", fontsize=11)
    axes[1].set_xlabel(f"Indeks atomu (1 - {n_atoms})")
    axes[1].set_yticks(np.arange(len(LEADS)))
    axes[1].set_yticklabels(LEADS)
    axes[1].set_xticks(atom_ticks)
    axes[1].set_xticklabels(atom_labels, rotation=90, fontsize=8)
    plt.colorbar(im1, ax=axes[1], label="Istotność (Grad-CAM)")

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_gradcam_v6_ensemble(
    sample_mp, heatmap_mp, p_mp, w_mp,
    sample_omp, heatmap_omp, p_omp, w_omp,
    p_ens, thr_ens, cls_name, case_label,
    rec_idx, ecg_id, age_val, sex_val, y_true_val, out_path
):
    n_atoms = sample_mp.shape[1]
    atom_ticks = np.arange(n_atoms)
    atom_labels = [str(i + 1) for i in range(n_atoms)]
    age_str = f"{age_val:.0f} lat" if np.isfinite(age_val) else "brak"
    sex_str = f"{int(sex_val)}" if np.isfinite(sex_val) else "brak"

    fig, axes = plt.subplots(2, 2, figsize=(16, 9.6), dpi=200)
    fig.suptitle(
        f"Grad-CAM (Iteracja 6 — Zespół {w_mp:.2f} MP_25 + {w_omp:.2f} OMP_25) | Klasa: {cls_name}\n"
        f"Przypadek: {case_label} (#{rec_idx}, {ecg_id} | Wiek: {age_str}, Płeć: {sex_str}) | "
        f"Prawda: {int(y_true_val)} | Predykcja zespołu: {p_ens:.4f} (próg: {thr_ens:.4f})",
        fontsize=12,
        fontweight="bold",
    )

    rows = [
        ("MP_25", sample_mp[:, :, 0], heatmap_mp, p_mp, w_mp),
        ("OMP_25", sample_omp[:, :, 0], heatmap_omp, p_omp, w_omp),
    ]

    for row_idx, (tag, energy_ch, hmap, prob_branch, weight_branch) in enumerate(rows):
        ax_e = axes[row_idx, 0]
        ax_g = axes[row_idx, 1]

        im_e = ax_e.imshow(energy_ch, aspect="auto", cmap="viridis")
        ax_e.set_title(f"{tag}: Energia atomów (Kanał 0)", fontsize=11)
        ax_e.set_ylabel("Odprowadzenie EKG")
        ax_e.set_yticks(np.arange(len(LEADS)))
        ax_e.set_yticklabels(LEADS)
        ax_e.set_xticks(atom_ticks)
        ax_e.set_xticklabels(atom_labels, rotation=90, fontsize=8)
        if row_idx == 1:
            ax_e.set_xlabel(f"Indeks atomu (1 - {n_atoms})")
        plt.colorbar(im_e, ax=ax_e, label="Z-score energii")

        im_g = ax_g.imshow(hmap, aspect="auto", cmap="jet", vmin=0.0, vmax=1.0)
        ax_g.set_title(
            f"{tag} Grad-CAM (waga = {weight_branch:.2f}, predykcja gałęzi = {prob_branch:.4f})",
            fontsize=11,
        )
        ax_g.set_yticks(np.arange(len(LEADS)))
        ax_g.set_yticklabels(LEADS)
        ax_g.set_xticks(atom_ticks)
        ax_g.set_xticklabels(atom_labels, rotation=90, fontsize=8)
        if row_idx == 1:
            ax_g.set_xlabel(f"Indeks atomu (1 - {n_atoms})")
        plt.colorbar(im_g, ax=ax_g, label="Istotność (Grad-CAM)")

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    if not CONFIG_JSON.exists():
        raise FileNotFoundError(
            f"Brak pliku konfiguracji i progów: {CONFIG_JSON}. "
            "Uruchom najpierw: python -m src.evaluate_final_v5_v6"
        )

    with open(CONFIG_JSON, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    w_mp = float(cfg["w_mp_25"])
    w_omp = float(cfg["w_omp_25"])
    thresholds_all = cfg["thresholds"]

    _, _, ((X_test_omp, M_test_omp), y_test) = load_and_split_multimodal_variant("tensor_omp_25.h5")
    _, _, ((X_test_mp, M_test_mp), y_test_mp) = load_and_split_multimodal_variant("tensor_mp_25.h5")
    assert np.array_equal(y_test, y_test_mp), "Niezgodne etykiety y_test między omp_25 i mp_25!"

    ids_omp, ages_omp, sexes_omp = load_raw_test_info("tensor_omp_25.h5")
    ids_mp, _, _ = load_raw_test_info("tensor_mp_25.h5")
    assert np.array_equal(ids_omp, ids_mp), "Niezgodna kolejność ecg_id między omp_25 i mp_25!"

    model_omp_path = MODELS_V5_ROOT / "omp_25" / "best_baseline_optuna_v5.keras"
    model_mp_path = MODELS_V5_ROOT / "mp_25" / "best_baseline_optuna_v5.keras"

    tf.keras.backend.clear_session()
    model_omp = tf.keras.models.load_model(str(model_omp_path), compile=False)
    model_mp = tf.keras.models.load_model(str(model_mp_path), compile=False)

    y_prob_omp = model_omp.predict([X_test_omp, M_test_omp], batch_size=BATCH_SIZE, verbose=0)
    y_prob_mp = model_mp.predict([X_test_mp, M_test_mp], batch_size=BATCH_SIZE, verbose=0)
    y_prob_ens = w_mp * y_prob_mp + w_omp * y_prob_omp

    print(f"\n{'='*78}\nGENEROWANIE GRAD-CAM — ITERACJA 5 (OPTUNA)\n{'='*78}")
    for var_name, model_key, model_obj, X_t, M_t, yp_all in [
        ("omp_25", "v5_optuna_omp_25", model_omp, X_test_omp, M_test_omp, y_prob_omp),
        ("mp_25", "v5_optuna_mp_25", model_mp, X_test_mp, M_test_mp, y_prob_mp),
    ]:
        thr_dict = thresholds_all[model_key][THRESHOLD_STRATEGY]
        for c_idx, cls_name in enumerate(CLASS_NAMES):
            thr = float(thr_dict[cls_name])
            cases = select_diagnostic_cases(y_test[:, c_idx], yp_all[:, c_idx], thr)
            for case_label, rec_idx in cases:
                hmap = compute_gradcam_optuna_baseline(model_obj, X_t[rec_idx], M_t[rec_idx], c_idx)
                out_file = GRADCAM_V5_DIR / f"gradcam_{var_name}_optuna_{cls_name}_{case_label}_v5.png"
                plot_gradcam_v5_single(
                    X_t[rec_idx], hmap, var_name, cls_name, case_label,
                    rec_idx, str(ids_omp[rec_idx]), float(ages_omp[rec_idx]), float(sexes_omp[rec_idx]),
                    y_test[rec_idx, c_idx], float(yp_all[rec_idx, c_idx]), thr, out_file
                )
        print(f"Zapisano mapy Grad-CAM dla {model_key} -> {GRADCAM_V5_DIR}")

    print(f"\n{'='*78}\nGENEROWANIE GRAD-CAM — ITERACJA 6 (ZESPÓŁ {w_mp:.2f} MP_25 + {w_omp:.2f} OMP_25)\n{'='*78}")
    thr_ens_dict = thresholds_all["v6_ensemble_mp_omp_25"][THRESHOLD_STRATEGY]

    for c_idx, cls_name in enumerate(CLASS_NAMES):
        thr_ens = float(thr_ens_dict[cls_name])
        cases = select_diagnostic_cases(y_test[:, c_idx], y_prob_ens[:, c_idx], thr_ens)
        for case_label, rec_idx in cases:
            hmap_mp = compute_gradcam_optuna_baseline(model_mp, X_test_mp[rec_idx], M_test_mp[rec_idx], c_idx)
            hmap_omp = compute_gradcam_optuna_baseline(model_omp, X_test_omp[rec_idx], M_test_omp[rec_idx], c_idx)
            out_file = GRADCAM_V6_DIR / f"gradcam_ensemble_{cls_name}_{case_label}_v6.png"
            plot_gradcam_v6_ensemble(
                X_test_mp[rec_idx], hmap_mp, float(y_prob_mp[rec_idx, c_idx]), w_mp,
                X_test_omp[rec_idx], hmap_omp, float(y_prob_omp[rec_idx, c_idx]), w_omp,
                float(y_prob_ens[rec_idx, c_idx]), thr_ens, cls_name, case_label,
                rec_idx, str(ids_omp[rec_idx]), float(ages_omp[rec_idx]), float(sexes_omp[rec_idx]),
                y_test[rec_idx, c_idx], out_file
            )

    print(f"Zapisano porównawcze plansze Grad-CAM 2x2 dla zespołu -> {GRADCAM_V6_DIR}")

if __name__ == "__main__":
    main()
