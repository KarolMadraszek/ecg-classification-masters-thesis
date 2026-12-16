import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import tensorflow as tf

from src.split_and_scale_multimodal import (
    load_and_split_multimodal_variant,
    load_meta_lookup,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_V5_ROOT = BASE_DIR / "models" / "mp_omp5"
CONFIG_JSON = BASE_DIR / "results" / "mp_omp5_v6" / "final_v5_v6_config_and_thresholds.json"

EXCLUDE_IDS = {"19299_lr"}
CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_DESCRIPTIONS = {
    "NORM": "Prawidłowy zapis EKG",
    "MI": "Zawał mięśnia sercowego",
    "STTC": "Zmiany odcinka ST i załamka T",
    "CD": "Zaburzenia przewodzenia",
    "HYP": "Przerost mięśnia sercowego",
}
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FEATURE_COLS = ["position", "frequency", "scale", "energy", "phase_sin", "phase_cos"]

def clean_age_values(age_series_or_array) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(age_series_or_array), errors="coerce").to_numpy(dtype=np.float32)
    return np.where((arr >= 1.0) & (arr < 100.0), arr, np.nan).astype(np.float32)

def scale_age_value(age_raw: float, age_median: float, age_mean: float, age_std: float) -> float:
    val = float(age_median) if (age_raw is None or np.isnan(age_raw) or age_raw < 1.0 or age_raw >= 100.0) else float(age_raw)
    return float((val - age_mean) / (age_std + 1e-8))

def load_ensemble_config() -> dict:
    if not CONFIG_JSON.exists():
        raise FileNotFoundError(f"Brak pliku konfiguracyjnego zespołu: {CONFIG_JSON}")

    with open(CONFIG_JSON, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    w_mp = float(cfg["w_mp_25"])
    w_omp = float(cfg["w_omp_25"])
    thr_ens = cfg["thresholds"]["v6_ensemble_mp_omp_25"]["opt_youden"]
    thr_vec = np.array([float(thr_ens[c]) for c in CLASS_NAMES], dtype=np.float32)

    return {
        "w_mp": w_mp,
        "w_omp": w_omp,
        "thresholds_dict": {c: float(thr_ens[c]) for c in CLASS_NAMES},
        "thresholds_vec": thr_vec,
    }

def compute_train_age_stats() -> dict:
    with h5py.File(DATA_DIR / "tensor_omp_25.h5", "r") as f:
        tensor_ids = set(np.char.strip(f["ecg_id"][:].astype(str))) - EXCLUDE_IDS

    df_tr = pd.read_csv(DATA_DIR / "train_meta.csv", low_memory=False)
    df_tr["ecg_id_str"] = df_tr["ecg_id"].astype(int).astype(str).str.zfill(5) + "_lr"
    df_tr = df_tr[df_tr["ecg_id_str"].isin(tensor_ids)]

    ages_clean = clean_age_values(df_tr["age"])
    age_median = float(np.nanmedian(ages_clean))
    ages_imputed = np.where(np.isnan(ages_clean), age_median, ages_clean)

    return {
        "median": age_median,
        "mean": float(np.mean(ages_imputed)),
        "std": float(np.std(ages_imputed)),
    }

def load_models():
    path_mp = MODELS_V5_ROOT / "mp_25" / "best_baseline_optuna_v5.keras"
    path_omp = MODELS_V5_ROOT / "omp_25" / "best_baseline_optuna_v5.keras"

    if not path_mp.exists() or not path_omp.exists():
        raise FileNotFoundError(
            f"Nie znaleziono wag modeli w {MODELS_V5_ROOT}. "
            "Upewnij się, że pliki best_baseline_optuna_v5.keras istnieją dla mp_25 i omp_25."
        )

    model_mp = tf.keras.models.load_model(str(path_mp), compile=False)
    model_omp = tf.keras.models.load_model(str(path_omp), compile=False)
    return model_mp, model_omp

def load_fold10_bundle() -> dict:
    _, _, ((X_te_omp, M_te_omp), y_test) = load_and_split_multimodal_variant("tensor_omp_25.h5")
    _, _, ((X_te_mp, M_te_mp), y_test_mp) = load_and_split_multimodal_variant("tensor_mp_25.h5")

    if not np.array_equal(y_test, y_test_mp):
        raise ValueError("Niezgodność etykiet y_test między tensor_omp_25.h5 a tensor_mp_25.h5.")

    with h5py.File(DATA_DIR / "tensor_omp_25.h5", "r") as f:
        all_ids = np.char.strip(f["ecg_id"][:].astype(str))
    test_id_set = set(load_meta_lookup(DATA_DIR / "test_meta.csv").index) - EXCLUDE_IDS
    test_ids = all_ids[np.isin(all_ids, list(test_id_set))]

    df_te = pd.read_csv(DATA_DIR / "test_meta.csv", low_memory=False)
    df_te["ecg_id_str"] = df_te["ecg_id"].astype(int).astype(str).str.zfill(5) + "_lr"
    df_aligned = pd.DataFrame({"ecg_id_str": test_ids}).merge(df_te, on="ecg_id_str", how="left")

    df_aligned["age_clean"] = clean_age_values(df_aligned["age"])

    return {
        "ecg_ids": test_ids,
        "X_mp": X_te_mp,
        "X_omp": X_te_omp,
        "M_test": M_te_omp,
        "y_test": y_test.astype(int),
        "meta_df": df_aligned,
        "age_stats": compute_train_age_stats(),
    }

def predict_ensemble_single(
    model_mp,
    model_omp,
    x_mp: np.ndarray,
    x_omp: np.ndarray,
    meta_vec: np.ndarray,
    w_mp: float,
    w_omp: float,
) -> dict:
    x_mp_b = np.expand_dims(x_mp.astype(np.float32), axis=0)
    x_omp_b = np.expand_dims(x_omp.astype(np.float32), axis=0)
    m_b = np.expand_dims(meta_vec.astype(np.float32), axis=0)

    t0 = time.perf_counter()
    p_mp = model_mp([x_mp_b, m_b], training=False).numpy()[0]
    p_omp = model_omp([x_omp_b, m_b], training=False).numpy()[0]
    p_ens = w_mp * p_mp + w_omp * p_omp
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "prob_mp": p_mp,
        "prob_omp": p_omp,
        "prob_ens": p_ens,
        "inference_ms": elapsed_ms,
    }

def _find_gradcam_layer_name(model) -> str:
    layer_names = [l.name for l in model.layers]
    for candidate in ("bn3", "conv3"):
        if candidate in layer_names:
            return candidate
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("Nie znaleziono warstwy 2D odpowiedniej do obliczenia Grad-CAM.")

def compute_gradcam_2d(
    model,
    x_sample: np.ndarray,
    meta_vec: np.ndarray,
    class_idx: int,
    layer_name: str | None = None,
) -> np.ndarray:
    target_layer = layer_name or _find_gradcam_layer_name(model)
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(target_layer).output, model.output],
    )

    x_in = tf.convert_to_tensor(np.expand_dims(x_sample.astype(np.float32), axis=0))
    m_in = tf.convert_to_tensor(np.expand_dims(meta_vec.astype(np.float32), axis=0))

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model([x_in, m_in], training=False)
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        class_score = preds[:, class_idx]

    grads = tape.gradient(class_score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1)
    heatmap = tf.nn.relu(heatmap)

    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val

    resized = tf.image.resize(
        heatmap[..., tf.newaxis],
        size=(x_sample.shape[0], x_sample.shape[1]),
        method="bilinear",
    ).numpy()[..., 0]

    return np.clip(resized, 0.0, 1.0).astype(np.float32)
