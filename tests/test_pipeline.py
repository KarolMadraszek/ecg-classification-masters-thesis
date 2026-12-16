import h5py
import numpy as np
import pandas as pd
import pytest

from src.inference_engine import (
    DATA_DIR,
    CLASS_NAMES,
    EXCLUDE_IDS,
    clean_age_values,
    scale_age_value,
    load_ensemble_config,
    load_models,
    load_fold10_bundle,
    predict_ensemble_single,
    compute_gradcam_2d,
)

# ---------------------------------------------------------------------------
# TESTY JEDNOSTKOWE (czyszczenie wieku, skalowanie, konfiguracja zespołu)
# ---------------------------------------------------------------------------

def test_clean_age_removes_hipaa_sentinel_and_invalid_values():
    raw = [25.0, 62.0, 300.0, 0.0, -5.0, np.nan, 89.0]
    cleaned = clean_age_values(raw)

    assert cleaned[0] == pytest.approx(25.0)
    assert cleaned[1] == pytest.approx(62.0)
    assert np.isnan(cleaned[2]), "Wartość strażnicza HIPAA (300) musi zostać zamieniona na NaN"
    assert np.isnan(cleaned[3]), "Wiek 0 musi zostać zamieniony na NaN"
    assert np.isnan(cleaned[4]), "Ujemny wiek musi zostać zamieniony na NaN"
    assert np.isnan(cleaned[5])
    assert cleaned[6] == pytest.approx(89.0)

def test_scale_age_imputes_median_and_applies_zscore():
    med, mean, std = 62.0, 60.0, 15.0
    expected_imputed = (med - mean) / std
    assert scale_age_value(np.nan, med, mean, std) == pytest.approx(expected_imputed, rel=1e-5)
    assert scale_age_value(300.0, med, mean, std) == pytest.approx(expected_imputed, rel=1e-5)
    assert scale_age_value(75.0, med, mean, std) == pytest.approx(1.0, rel=1e-5)

def test_ensemble_config_weights_and_thresholds_valid():
    cfg = load_ensemble_config()
    assert cfg["w_mp"] + cfg["w_omp"] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < cfg["w_mp"] < 1.0
    assert 0.0 < cfg["w_omp"] < 1.0
    assert len(cfg["thresholds_vec"]) == len(CLASS_NAMES)
    assert np.all((cfg["thresholds_vec"] > 0.0) & (cfg["thresholds_vec"] < 1.0))

# ---------------------------------------------------------------------------
# 2. TESTY INTEGRALNOŚCI DANYCH I BRAKU WYCIEKU PACJENTÓW
# ---------------------------------------------------------------------------

def test_hdf5_tensors_shapes_and_no_nan():
    for fname in ("tensor_mp_25.h5", "tensor_omp_25.h5"):
        path = DATA_DIR / fname
        assert path.exists(), f"Brak pliku tensora: {path}"
        with h5py.File(path, "r") as f:
            X = f["X"][:64]
            y = f["y"][:64]
            ids = np.char.strip(f["ecg_id"][:].astype(str))

        assert X.ndim == 4 and X.shape[1:] == (12, 25, 6), f"Niepoprawny kształt X w {fname}: {X.shape}"
        assert y.ndim == 2 and y.shape[1] == 5
        assert np.isfinite(X).all(), f"Wykryto NaN/Inf w tensorze {fname}"
        assert set(np.unique(y)).issubset({0.0, 1.0})
        assert len(ids) >= 21386

def test_zero_patient_leakage_between_official_splits():
    tr = pd.read_csv(DATA_DIR / "train_meta.csv", usecols=["patient_id", "ecg_id"])
    va = pd.read_csv(DATA_DIR / "val_meta.csv", usecols=["patient_id", "ecg_id"])
    te = pd.read_csv(DATA_DIR / "test_meta.csv", usecols=["patient_id", "ecg_id"])

    p_tr = set(tr["patient_id"].dropna())
    p_va = set(va["patient_id"].dropna())
    p_te = set(te["patient_id"].dropna())

    assert p_tr.isdisjoint(p_va), "Wyciek patient_id między train a val!"
    assert p_tr.isdisjoint(p_te), "Wyciek patient_id między train a test!"
    assert p_va.isdisjoint(p_te), "Wyciek patient_id między val a test!"

def test_zero_patient_leakage_in_ood_device_split():
    ood_csv = DATA_DIR / "ood_split_device_at6_6.csv"
    if not ood_csv.exists():
        pytest.skip("Pominięto: brak pliku ood_split_device_at6_6.csv")

    df = pd.read_csv(ood_csv)
    p_tr = set(df.loc[df["split"] == "train_ood", "patient_id"])
    p_va = set(df.loc[df["split"] == "val_ood", "patient_id"])
    p_te = set(df.loc[df["split"] == "test_ood", "patient_id"])

    assert p_tr.isdisjoint(p_va)
    assert p_tr.isdisjoint(p_te)
    assert p_va.isdisjoint(p_te)

# ---------------------------------------------------------------------------
# 3. TESTY INTEGRACYJNE / DYMNE MODELI, DETERMINIZMU I GRAD-CAM
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def loaded_artifacts():
    model_mp, model_omp = load_models()
    cfg = load_ensemble_config()
    bundle = load_fold10_bundle()
    return model_mp, model_omp, cfg, bundle

def test_fold10_bundle_alignment_and_exclude_19299(loaded_artifacts):
    _, _, _, bundle = loaded_artifacts
    assert len(bundle["ecg_ids"]) == 2158
    assert bundle["X_mp"].shape == (2158, 12, 25, 6)
    assert bundle["X_omp"].shape == (2158, 12, 25, 6)
    assert bundle["M_test"].shape == (2158, 2)
    assert not any(eid in EXCLUDE_IDS for eid in bundle["ecg_ids"])
    assert np.isfinite(bundle["X_mp"]).all()
    assert np.isfinite(bundle["X_omp"]).all()
    assert np.isfinite(bundle["M_test"]).all()

def test_ensemble_inference_range_and_determinism(loaded_artifacts):
    model_mp, model_omp, cfg, bundle = loaded_artifacts
    idx = 0

    out1 = predict_ensemble_single(
        model_mp, model_omp,
        bundle["X_mp"][idx], bundle["X_omp"][idx], bundle["M_test"][idx],
        cfg["w_mp"], cfg["w_omp"],
    )
    out2 = predict_ensemble_single(
        model_mp, model_omp,
        bundle["X_mp"][idx], bundle["X_omp"][idx], bundle["M_test"][idx],
        cfg["w_mp"], cfg["w_omp"],
    )

    assert out1["prob_ens"].shape == (5,)
    assert np.all((out1["prob_ens"] >= 0.0) & (out1["prob_ens"] <= 1.0))
    assert np.allclose(out1["prob_ens"], out2["prob_ens"], atol=1e-6), "Predykcja zespołu nie jest deterministyczna!"
    assert out1["inference_ms"] < 5000.0

def test_gradcam_output_shape_and_bounds(loaded_artifacts):
    model_mp, model_omp, _, bundle = loaded_artifacts
    idx = 0

    for model, x_arr in ((model_mp, bundle["X_mp"][idx]), (model_omp, bundle["X_omp"][idx])):
        hm = compute_gradcam_2d(model, x_arr, bundle["M_test"][idx], class_idx=1)
        assert hm.shape == (12, 25)
        assert np.isfinite(hm).all()
        assert hm.min() >= 0.0 and hm.max() <= 1.0
