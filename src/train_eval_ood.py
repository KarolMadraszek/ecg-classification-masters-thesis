import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    multilabel_confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
SPLIT_CSV = DATA_DIR / "ood_split_device_at6_6.csv"
MODELS_OOD_DIR = BASE_DIR / "models" / "mp_omp_ood"
RESULTS_OOD_DIR = BASE_DIR / "results" / "mp_omp_ood"
MODELS_OOD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_OOD_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
MAX_EPOCHS = 35
PATIENCE = 6
RANDOM_SEED = 42
N_BOOTSTRAP = 1000

FROZEN_CONFIGS = {
    "omp_25": {
        "tensor_file": "tensor_omp_25.h5",
        "base_filters": 64,
        "kernel_width": 5,
        "meta_units": 32,
        "fusion_units": 192,
        "dropout_rate": 0.50,
        "learning_rate": 0.0004984183780346961,
        "focal_gamma": 2.0,
        "batch_size": 32,
    },
    "mp_25": {
        "tensor_file": "tensor_mp_25.h5",
        "base_filters": 64,
        "kernel_width": 5,
        "meta_units": 32,
        "fusion_units": 64,
        "dropout_rate": 0.25,
        "learning_rate": 0.00045043933420997443,
        "focal_gamma": 2.0,
        "batch_size": 32,
    },
}

def make_multilabel_focal_loss(alpha_per_class, gamma=2.0):
    alpha_tensor = tf.constant(alpha_per_class, dtype=tf.float32)

    def focal_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        bce = -(y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        alpha_t = y_true * alpha_tensor + (1.0 - y_true) * (1.0 - alpha_tensor)
        return tf.reduce_mean(alpha_t * tf.pow(1.0 - p_t, gamma) * bce, axis=-1)

    return focal_loss

def compute_class_alphas(y_train):
    return np.clip(1.0 - np.mean(y_train, axis=0), 0.25, 0.90).astype(np.float32)

def build_multimodal_baseline(input_shape, meta_shape, num_classes, cfg):
    sig_input = layers.Input(shape=input_shape, name="signal_input")
    meta_input = layers.Input(shape=meta_shape, name="meta_input")

    bf = cfg["base_filters"]
    kw = cfg["kernel_width"]

    x = layers.Conv2D(bf, (3, kw), padding="same", activation="relu", name="conv1")(sig_input)
    x = layers.MaxPooling2D((1, 2), name="pool1")(x)
    x = layers.BatchNormalization(name="bn1")(x)

    x = layers.Conv2D(bf * 2, (3, kw), padding="same", activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.BatchNormalization(name="bn2")(x)

    x = layers.Conv2D(bf * 4, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.GlobalAveragePooling2D(name="signal_gap")(x)

    m = layers.Dense(cfg["meta_units"], activation="relu", name="meta_dense_1")(meta_input)
    m = layers.BatchNormalization(name="meta_bn")(m)
    m = layers.Dropout(0.2, name="meta_dropout")(m)
    m = layers.Dense(cfg["meta_units"], activation="relu", name="meta_dense_2")(m)

    fused = layers.Concatenate(name="fusion_concat")([x, m])
    fused = layers.Dense(cfg["fusion_units"], activation="relu", name="fusion_dense")(fused)
    fused = layers.Dropout(cfg["dropout_rate"], name="fusion_dropout")(fused)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="classifier")(fused)

    return models.Model(inputs=[sig_input, meta_input], outputs=outputs)

def load_ood_variant(tensor_file, df_split):
    with h5py.File(DATA_DIR / tensor_file, "r") as f:
        X_raw = f["X"][:].astype(np.float32)
        y_raw = f["y"][:].astype(np.float32)
        ids_raw = np.char.strip(f["ecg_id"][:].astype(str))

    id_to_idx = {eid: idx for idx, eid in enumerate(ids_raw)}

    def extract(split_name):
        sub = df_split[df_split["split"] == split_name].sort_values("ecg_id")
        idxs = [id_to_idx[eid] for eid in sub["ecg_id"].values]
        X_s = X_raw[idxs]
        y_s = y_raw[idxs]
        ages = sub["age"].values.astype(np.float32)
        sexes = np.nan_to_num(sub["sex"].values.astype(np.float32), nan=0.0)
        return X_s, ages, sexes, y_s, sub["ecg_id"].values

    X_tr, age_tr, sex_tr, y_tr, _ = extract("train_ood")
    X_va, age_va, sex_va, y_va, id_va = extract("val_ood")
    X_te, age_te, sex_te, y_te, id_te = extract("test_ood")

    ch_mean = X_tr.mean(axis=(0, 1, 2), keepdims=True)
    ch_std = X_tr.std(axis=(0, 1, 2), keepdims=True) + 1e-8
    X_tr = (X_tr - ch_mean) / ch_std
    X_va = (X_va - ch_mean) / ch_std
    X_te = (X_te - ch_mean) / ch_std

    age_med = float(np.nanmedian(age_tr))
    age_tr = np.where(np.isnan(age_tr), age_med, age_tr)
    age_va = np.where(np.isnan(age_va), age_med, age_va)
    age_te = np.where(np.isnan(age_te), age_med, age_te)

    age_mean = float(np.mean(age_tr))
    age_std = float(np.std(age_tr)) + 1e-8
    M_tr = np.column_stack([(age_tr - age_mean) / age_std, sex_tr]).astype(np.float32)
    M_va = np.column_stack([(age_va - age_mean) / age_std, sex_va]).astype(np.float32)
    M_te = np.column_stack([(age_te - age_mean) / age_std, sex_te]).astype(np.float32)

    print(
        f"[{tensor_file}] train_ood={X_tr.shape} | val_ood={X_va.shape} | test_ood={X_te.shape} | "
        f"Age(train) mean={age_mean:.2f}, std={age_std:.2f}"
    )
    return ((X_tr, M_tr), y_tr), ((X_va, M_va), y_va, id_va), ((X_te, M_te), y_te, id_te)

def find_youden_thresholds(y_true, y_prob):
    thresholds = {}
    for idx, cls in enumerate(CLASS_NAMES):
        fpr, tpr, thr = roc_curve(y_true[:, idx], y_prob[:, idx])
        thresholds[cls] = round(float(np.clip(thr[int(np.argmax(tpr - fpr))], 0.05, 0.95)), 4)
    return thresholds

def run_bootstrap(y_true, y_prob, thr_vec, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    yb_full = (y_prob >= thr_vec).astype(int)
    m_auc, mi_auc, m_f1, m_prec, m_rec, ex_acc = [], [], [], [], [], []
    pc_auc, pc_f1, pc_rec = [], [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.any(yt.sum(axis=0) == 0) or np.any(yt.sum(axis=0) == n):
            continue
        yp, yb = y_prob[idx], yb_full[idx]
        c_auc = roc_auc_score(yt, yp, average=None)
        c_f1 = f1_score(yt, yb, average=None, zero_division=0)
        c_rec = recall_score(yt, yb, average=None, zero_division=0)
        pc_auc.append(c_auc)
        pc_f1.append(c_f1)
        pc_rec.append(c_rec)
        m_auc.append(float(np.mean(c_auc)))
        mi_auc.append(float(roc_auc_score(yt, yp, average="micro")))
        m_f1.append(float(np.mean(c_f1)))
        m_prec.append(float(precision_score(yt, yb, average="macro", zero_division=0)))
        m_rec.append(float(np.mean(c_rec)))
        ex_acc.append(float(accuracy_score(yt, yb)))

    def ci(arr):
        a = np.asarray(arr)
        return round(float(a.mean()), 4), f"[{np.percentile(a, 2.5):.4f}, {np.percentile(a, 97.5):.4f}]"

    pc_auc, pc_f1, pc_rec = np.asarray(pc_auc), np.asarray(pc_f1), np.asarray(pc_rec)
    return {
        "macro_auc": ci(m_auc),
        "micro_auc": ci(mi_auc),
        "macro_f1": ci(m_f1),
        "macro_precision": ci(m_prec),
        "macro_recall": ci(m_rec),
        "exact_match": ci(ex_acc),
        "per_class": {
            c: {"auc": ci(pc_auc[:, i]), "f1": ci(pc_f1[:, i]), "recall": ci(pc_rec[:, i])}
            for i, c in enumerate(CLASS_NAMES)
        },
    }

def plot_cm_ood(y_true, y_pred_bin, thr_vec, title_str, out_path):
    cms = multilabel_confusion_matrix(y_true, y_pred_bin)
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), dpi=200)
    fig.suptitle(title_str, fontsize=13, fontweight="bold")
    labels = [["TN", "FP"], ["FN", "TP"]]

    for idx, (ax, cls) in enumerate(zip(axes, CLASS_NAMES)):
        cm = cms[idx]
        tot = cm.sum()
        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0)
        ax.set_title(f"{cls}\n(próg = {thr_vec[idx]:.3f})", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=9)
        ax.set_yticklabels(["Prawda 0", "Prawda 1"], fontsize=9)
        t_col = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                v = cm[i, j]
                ax.text(j, i, f"{labels[i][j]}\n{v}\n({100.0*v/tot:.1f}%)",
                        ha="center", va="center", color="white" if v > t_col else "black",
                        fontsize=9, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Klasa rzeczywista", fontsize=10)
        ax.set_xlabel("Klasa przewidziana", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    if not SPLIT_CSV.exists():
        raise FileNotFoundError(f"Brak pliku podziału OOD: {SPLIT_CSV}. Wgraj go z lokalnego komputera.")

    df_split = pd.read_csv(SPLIT_CSV, dtype={"ecg_id": str})
    df_split["ecg_id"] = df_split["ecg_id"].str.strip()

    preds_val, preds_test = {}, {}
    y_val_ref, y_test_ref, id_val_ref, id_test_ref = None, None, None, None

    for var_name, cfg in FROZEN_CONFIGS.items():
        print(f"\n{'='*80}\nTRENING OOD (LEAVE-DEVICE-OUT: AT-6 6) | WARIANT: {var_name.upper()}\n{'='*80}")
        ((X_tr, M_tr), y_tr), ((X_va, M_va), y_va, id_va), ((X_te, M_te), y_te, id_te) = (
            load_ood_variant(cfg["tensor_file"], df_split)
        )

        if y_val_ref is None:
            y_val_ref, y_test_ref, id_val_ref, id_test_ref = y_va, y_te, id_va, id_te
        else:
            assert np.array_equal(id_val_ref, id_va) and np.array_equal(id_test_ref, id_te)
            assert np.array_equal(y_val_ref, y_va) and np.array_equal(y_test_ref, y_te)

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_SEED)

        model = build_multimodal_baseline(X_tr.shape[1:], M_tr.shape[1:], y_tr.shape[1], cfg)
        loss_fn = make_multilabel_focal_loss(compute_class_alphas(y_tr), gamma=cfg["focal_gamma"])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"], clipnorm=1.0),
            loss=loss_fn,
            metrics=[tf.keras.metrics.AUC(name="auc", multi_label=True)],
        )

        ckpt_path = MODELS_OOD_DIR / f"best_ood_{var_name}.keras"
        callbacks = [
            ModelCheckpoint(str(ckpt_path), monitor="val_auc", mode="max", save_best_only=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
            EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=False, verbose=1),
        ]

        model.fit(
            [X_tr, M_tr], y_tr,
            validation_data=([X_va, M_va], y_va),
            batch_size=cfg["batch_size"],
            epochs=MAX_EPOCHS,
            callbacks=callbacks,
            verbose=2,
        )

        best_model = tf.keras.models.load_model(str(ckpt_path), compile=False)
        preds_val[var_name] = best_model.predict([X_va, M_va], batch_size=64, verbose=0)
        preds_test[var_name] = best_model.predict([X_te, M_te], batch_size=64, verbose=0)

    best_w_mp, best_val_auc = 0.5, -1.0
    for w_mp in np.linspace(0.0, 1.0, 101):
        blend_v = w_mp * preds_val["mp_25"] + (1.0 - w_mp) * preds_val["omp_25"]
        auc_v = float(roc_auc_score(y_val_ref, blend_v, average="macro"))
        if auc_v > best_val_auc:
            best_val_auc = auc_v
            best_w_mp = float(round(w_mp, 2))
    best_w_omp = round(1.0 - best_w_mp, 2)

    val_ens_opt = best_w_mp * preds_val["mp_25"] + best_w_omp * preds_val["omp_25"]
    test_ens_opt = best_w_mp * preds_test["mp_25"] + best_w_omp * preds_test["omp_25"]

    val_ens_frozen = 0.46 * preds_val["mp_25"] + 0.54 * preds_val["omp_25"]
    test_ens_frozen = 0.46 * preds_test["mp_25"] + 0.54 * preds_test["omp_25"]

    models_eval = [
        ("ood_omp_25", preds_val["omp_25"], preds_test["omp_25"]),
        ("ood_mp_25", preds_val["mp_25"], preds_test["mp_25"]),
        (f"ood_ensemble_val_opt_{best_w_mp:.2f}_{best_w_omp:.2f}", val_ens_opt, test_ens_opt),
        ("ood_ensemble_frozen_0.46_0.54", val_ens_frozen, test_ens_frozen),
    ]

    summary_rows, pc_rows, all_thr = [], [], {}
    for m_name, vp, tp in models_eval:
        thr_dict = find_youden_thresholds(y_val_ref, vp)
        all_thr[m_name] = thr_dict
        thr_vec = np.array([thr_dict[c] for c in CLASS_NAMES], dtype=np.float32)

        boot = run_bootstrap(y_test_ref, tp, thr_vec, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED)
        summary_rows.append({
            "model": m_name,
            "val_ood_auc": round(float(roc_auc_score(y_val_ref, vp, average="macro")), 4),
            "test_ood_macro_auc": boot["macro_auc"][0],
            "macro_auc_ci95": boot["macro_auc"][1],
            "test_ood_micro_auc": boot["micro_auc"][0],
            "test_ood_macro_f1": boot["macro_f1"][0],
            "macro_f1_ci95": boot["macro_f1"][1],
            "macro_recall": boot["macro_recall"][0],
            "exact_match": boot["exact_match"][0],
        })
        for cls in CLASS_NAMES:
            pc_rows.append({
                "model": m_name,
                "class": cls,
                "threshold": thr_dict[cls],
                "auc_mean": boot["per_class"][cls]["auc"][0],
                "auc_ci95": boot["per_class"][cls]["auc"][1],
                "f1_mean": boot["per_class"][cls]["f1"][0],
                "recall_mean": boot["per_class"][cls]["recall"][0],
            })

        if m_name.startswith("ood_ensemble_val_opt"):
            plot_cm_ood(
                y_test_ref, (tp >= thr_vec).astype(int), thr_vec,
                f"Macierze pomyłek OOD (Leave-Device-Out: AT-6 6 | Zespół {best_w_mp:.2f} MP + {best_w_omp:.2f} OMP)",
                RESULTS_OOD_DIR / "cm_ood_ensemble_at6_6.png",
            )

    df_sum = pd.DataFrame(summary_rows)
    df_pc = pd.DataFrame(pc_rows)
    df_sum.to_csv(RESULTS_OOD_DIR / "ood_device_at6_6_summary.csv", index=False)
    df_pc.to_csv(RESULTS_OOD_DIR / "ood_device_at6_6_per_class.csv", index=False)
    with open(RESULTS_OOD_DIR / "ood_thresholds_and_weights.json", "w", encoding="utf-8") as f:
        json.dump({"best_w_mp": best_w_mp, "best_w_omp": best_w_omp, "thresholds": all_thr}, f, indent=2)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(f"\n{'='*80}\nWYNIKI WALIDACJI MIĘDZYAPARATOWEJ (LEAVE-DEVICE-OUT: AT-6 6, N = {len(y_test_ref)})\n{'='*80}")
    print(df_sum.to_string(index=False))
    print("\n--- Wyniki OOD per klasa ---")
    print(df_pc.to_string(index=False))
    print(f"\nZapisano wyniki OOD w: {RESULTS_OOD_DIR}")

if __name__ == "__main__":
    main()
