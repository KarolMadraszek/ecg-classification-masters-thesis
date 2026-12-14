import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    accuracy_score,
    multilabel_confusion_matrix,
)

from src.split_and_scale_multimodal import (
    load_and_split_multimodal_variant,
    load_meta_lookup,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_V4_ROOT = BASE_DIR / "models" / "mp_omp4"
MODELS_V5_ROOT = BASE_DIR / "models" / "mp_omp5"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp5_v6"
CM_DIR = RESULTS_DIR / "confusion_matrices"
CM_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
THRESHOLD_STRATEGY = "opt_youden"
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
BATCH_SIZE = 64


def get_split_ecg_ids(tensor_filename, exclude_ids={"19299_lr"}):
    with h5py.File(DATA_DIR / tensor_filename, "r") as f:
        ecg_ids = np.char.strip(f["ecg_id"][:].astype(str))

    val_ids = set(load_meta_lookup(DATA_DIR / "val_meta.csv").index) - exclude_ids
    test_ids = set(load_meta_lookup(DATA_DIR / "test_meta.csv").index) - exclude_ids

    return ecg_ids[np.isin(ecg_ids, list(val_ids))], ecg_ids[np.isin(ecg_ids, list(test_ids))]

def find_optimal_thresholds_fbeta(y_true, y_prob, beta=1.0):
    grid = np.arange(0.05, 0.955, 0.005)
    thresholds = {}
    for idx, cls_name in enumerate(CLASS_NAMES):
        yt, yp = y_true[:, idx], y_prob[:, idx]
        best_thr, best_score = 0.5, -1.0
        for thr in grid:
            score = fbeta_score(yt, (yp >= thr).astype(int), beta=beta, zero_division=0)
            if score > best_score:
                best_score = score
                best_thr = float(thr)
        thresholds[cls_name] = round(best_thr, 4)
    return thresholds

def find_optimal_thresholds_youden(y_true, y_prob):
    thresholds = {}
    for idx, cls_name in enumerate(CLASS_NAMES):
        fpr, tpr, thr = roc_curve(y_true[:, idx], y_prob[:, idx])
        best_thr = float(np.clip(thr[int(np.argmax(tpr - fpr))], 0.05, 0.95))
        thresholds[cls_name] = round(best_thr, 4)
    return thresholds

def compute_all_strategies(y_val, y_val_prob):
    return {
        "fixed_0.5": {c: 0.5 for c in CLASS_NAMES},
        "opt_f1": find_optimal_thresholds_fbeta(y_val, y_val_prob, beta=1.0),
        "opt_f2": find_optimal_thresholds_fbeta(y_val, y_val_prob, beta=2.0),
        "opt_youden": find_optimal_thresholds_youden(y_val, y_val_prob),
    }

def evaluate_predictions(y_true, y_prob, thr_dict):
    thr_vec = np.array([thr_dict[c] for c in CLASS_NAMES], dtype=np.float32)
    y_pred = (y_prob >= thr_vec).astype(int)

    per_class_auc = roc_auc_score(y_true, y_prob, average=None)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, zero_division=0)

    metrics = {
        "macro_auc": round(float(np.mean(per_class_auc)), 4),
        "micro_auc": round(float(roc_auc_score(y_true, y_prob, average="micro")), 4),
        "macro_f1": round(float(np.mean(per_class_f1)), 4),
        "macro_f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, average="macro", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(np.mean(per_class_rec)), 4),
        "exact_match_acc": round(float(accuracy_score(y_true, y_pred)), 4),
    }

    for idx, cls_name in enumerate(CLASS_NAMES):
        cls_low = cls_name.lower()
        metrics[f"{cls_low}_recall"] = round(float(per_class_rec[idx]), 4)
        metrics[f"{cls_low}_f1"] = round(float(per_class_f1[idx]), 4)
        metrics[f"auc_{cls_name}"] = round(float(per_class_auc[idx]), 4)

    return metrics

def format_ci(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

def format_paired_delta(deltas):
    arr = np.asarray(deltas, dtype=np.float64)
    mean_d = float(np.mean(arr))
    low_d = float(np.percentile(arr, 2.5))
    high_d = float(np.percentile(arr, 97.5))
    p_val = min(1.0, 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0))))
    sig = (low_d > 0.0) or (high_d < 0.0)
    return mean_d, low_d, high_d, p_val, sig

def run_bootstrap_single(y_true, y_prob, thr_vec, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    yb_full = (y_prob >= thr_vec).astype(int)

    macro_aucs, micro_aucs, macro_f1s, macro_precs, macro_recs, exact_accs = [], [], [], [], [], []
    pc_aucs, pc_f1s, pc_precs, pc_recs = [], [], [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n_samples, size=n_samples)
        yt = y_true[idx]
        if np.any(yt.sum(axis=0) == 0) or np.any(yt.sum(axis=0) == n_samples):
            continue

        yp = y_prob[idx]
        yb = yb_full[idx]

        c_auc = roc_auc_score(yt, yp, average=None)
        c_f1 = f1_score(yt, yb, average=None, zero_division=0)
        c_prec = precision_score(yt, yb, average=None, zero_division=0)
        c_rec = recall_score(yt, yb, average=None, zero_division=0)

        pc_aucs.append(c_auc)
        pc_f1s.append(c_f1)
        pc_precs.append(c_prec)
        pc_recs.append(c_rec)

        macro_aucs.append(float(np.mean(c_auc)))
        micro_aucs.append(float(roc_auc_score(yt, yp, average="micro")))
        macro_f1s.append(float(np.mean(c_f1)))
        macro_precs.append(float(np.mean(c_prec)))
        macro_recs.append(float(np.mean(c_rec)))
        exact_accs.append(float(accuracy_score(yt, yb)))

    pc_aucs = np.asarray(pc_aucs)
    pc_f1s = np.asarray(pc_f1s)
    pc_precs = np.asarray(pc_precs)
    pc_recs = np.asarray(pc_recs)

    per_class = {
        cls: {
            "auc": format_ci(pc_aucs[:, i]),
            "f1": format_ci(pc_f1s[:, i]),
            "precision": format_ci(pc_precs[:, i]),
            "recall": format_ci(pc_recs[:, i]),
        }
        for i, cls in enumerate(CLASS_NAMES)
    }

    return {
        "macro_auc": format_ci(macro_aucs),
        "micro_auc": format_ci(micro_aucs),
        "macro_f1": format_ci(macro_f1s),
        "macro_precision": format_ci(macro_precs),
        "macro_recall": format_ci(macro_recs),
        "exact_match": format_ci(exact_accs),
        "per_class": per_class,
    }

def run_paired_bootstrap(y_true, prob_a, thr_a, prob_b, thr_b, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    yb_a_full = (prob_a >= thr_a).astype(int)
    yb_b_full = (prob_b >= thr_b).astype(int)

    d_macro_auc, d_micro_auc, d_macro_f1, d_exact = [], [], [], []
    d_pc_auc, d_pc_f1 = [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n_samples, size=n_samples)
        yt = y_true[idx]
        if np.any(yt.sum(axis=0) == 0) or np.any(yt.sum(axis=0) == n_samples):
            continue

        c_auc_a = roc_auc_score(yt, prob_a[idx], average=None)
        c_auc_b = roc_auc_score(yt, prob_b[idx], average=None)
        c_f1_a = f1_score(yt, yb_a_full[idx], average=None, zero_division=0)
        c_f1_b = f1_score(yt, yb_b_full[idx], average=None, zero_division=0)

        d_macro_auc.append(float(np.mean(c_auc_a) - np.mean(c_auc_b)))
        d_micro_auc.append(float(roc_auc_score(yt, prob_a[idx], average="micro") - roc_auc_score(yt, prob_b[idx], average="micro")))
        d_macro_f1.append(float(np.mean(c_f1_a) - np.mean(c_f1_b)))
        d_exact.append(float(accuracy_score(yt, yb_a_full[idx]) - accuracy_score(yt, yb_b_full[idx])))
        d_pc_auc.append(c_auc_a - c_auc_b)
        d_pc_f1.append(c_f1_a - c_f1_b)

    d_pc_auc = np.asarray(d_pc_auc)
    d_pc_f1 = np.asarray(d_pc_f1)

    res = {
        "macro_auc": format_paired_delta(d_macro_auc),
        "micro_auc": format_paired_delta(d_micro_auc),
        "macro_f1": format_paired_delta(d_macro_f1),
        "exact_match": format_paired_delta(d_exact),
    }
    for i, cls in enumerate(CLASS_NAMES):
        res[f"auc_{cls}"] = format_paired_delta(d_pc_auc[:, i])
        res[f"f1_{cls}"] = format_paired_delta(d_pc_f1[:, i])
    return res

def plot_confusion_matrices(y_true, y_pred_bin, thresholds, title_label, out_path):
    cms = multilabel_confusion_matrix(y_true, y_pred_bin)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), dpi=200)
    fig.suptitle(
        f"Macierze pomyłek ({title_label} | Próg: {THRESHOLD_STRATEGY})",
        fontsize=13,
        fontweight="bold",
    )

    cell_labels = [["TN", "FP"], ["FN", "TP"]]
    for idx, (ax, cls_name) in enumerate(zip(axes, CLASS_NAMES)):
        cm = cms[idx]
        total = cm.sum()
        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0)

        ax.set_title(f"{cls_name}\n(próg = {thresholds[idx]:.3f})", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=9)
        ax.set_yticklabels(["Prawda 0", "Prawda 1"], fontsize=9)

        thresh_color = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = 100.0 * val / total if total > 0 else 0.0
                color = "white" if val > thresh_color else "black"
                ax.text(
                    j, i, f"{cell_labels[i][j]}\n{val}\n({pct:.1f}%)",
                    ha="center", va="center", color=color, fontsize=9, fontweight="bold"
                )

        if idx == 0:
            ax.set_ylabel("Klasa rzeczywista", fontsize=10)
        ax.set_xlabel("Klasa przewidziana", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def predict_model(model_path, X_val_pair, X_test_pair):
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(str(model_path), compile=False)
    val_prob = model.predict(X_val_pair, batch_size=BATCH_SIZE, verbose=0)
    test_prob = model.predict(X_test_pair, batch_size=BATCH_SIZE, verbose=0)
    return val_prob, test_prob

def main():
    print("=" * 80)
    print("ZESPOŁOWANIE NA FOLD 9 + FINALNA EWALUACJA NA FOLD 10")
    print("=" * 80)

    val_ids_omp, test_ids_omp = get_split_ecg_ids("tensor_omp_25.h5")
    val_ids_mp, test_ids_mp = get_split_ecg_ids("tensor_mp_25.h5")
    assert np.array_equal(val_ids_omp, val_ids_mp), "Niezgodna kolejność ecg_id na VAL między omp_25 a mp_25!"
    assert np.array_equal(test_ids_omp, test_ids_mp), "Niezgodna kolejność ecg_id na TEST między omp_25 a mp_25!"
    print("[OK] Zweryfikowano 100% zgodności kolejności ecg_id między tensor_omp_25.h5 i tensor_mp_25.h5.")

    _, ((X_val_omp, M_val_omp), y_val), ((X_test_omp, M_test_omp), y_test) = (
        load_and_split_multimodal_variant("tensor_omp_25.h5")
    )
    _, ((X_val_mp, M_val_mp), y_val_mp), ((X_test_mp, M_test_mp), y_test_mp) = (
        load_and_split_multimodal_variant("tensor_mp_25.h5")
    )
    assert np.array_equal(y_val, y_val_mp) and np.array_equal(y_test, y_test_mp), "Niezgodne etykiety y!"

    p_v5_omp_path = MODELS_V5_ROOT / "omp_25" / "best_baseline_optuna_v5.keras"
    p_v5_mp_path = MODELS_V5_ROOT / "mp_25" / "best_baseline_optuna_v5.keras"

    for p in [p_v5_omp_path, p_v5_mp_path]:
        if not p.exists():
            raise FileNotFoundError(f"Brak modelu z Iteracji 5: {p}")

    val_prob_v5_omp, test_prob_v5_omp = predict_model(p_v5_omp_path, [X_val_omp, M_val_omp], [X_test_omp, M_test_omp])
    val_prob_v5_mp, test_prob_v5_mp = predict_model(p_v5_mp_path, [X_val_mp, M_val_mp], [X_test_mp, M_test_mp])

    v4_preds = {}
    for var_name, Xv, Mv, Xt, Mt in [
        ("omp_25", X_val_omp, M_val_omp, X_test_omp, M_test_omp),
        ("mp_25", X_val_mp, M_val_mp, X_test_mp, M_test_mp),
    ]:
        p_v4 = MODELS_V4_ROOT / var_name / "best_baseline_v4.keras"
        if p_v4.exists():
            vp4, tp4 = predict_model(p_v4, [Xv, Mv], [Xt, Mt])
            thr4 = compute_all_strategies(y_val, vp4)[THRESHOLD_STRATEGY]
            v4_preds[var_name] = {
                "val_prob": vp4,
                "test_prob": tp4,
                "thr_vec": np.array([thr4[c] for c in CLASS_NAMES], dtype=np.float32),
            }

    val_auc_omp = float(roc_auc_score(y_val, val_prob_v5_omp, average="macro"))
    val_auc_mp = float(roc_auc_score(y_val, val_prob_v5_mp, average="macro"))
    val_auc_equal = float(roc_auc_score(y_val, 0.5 * val_prob_v5_mp + 0.5 * val_prob_v5_omp, average="macro"))

    best_w_mp, best_val_ens_auc = 0.5, -1.0
    for w_mp in np.linspace(0.0, 1.0, 101):
        blend_val = w_mp * val_prob_v5_mp + (1.0 - w_mp) * val_prob_v5_omp
        auc_v = float(roc_auc_score(y_val, blend_val, average="macro"))
        if auc_v > best_val_ens_auc:
            best_val_ens_auc = auc_v
            best_w_mp = float(round(w_mp, 2))

    best_w_omp = round(1.0 - best_w_mp, 2)
    val_prob_v6_ens = best_w_mp * val_prob_v5_mp + best_w_omp * val_prob_v5_omp
    test_prob_v6_ens = best_w_mp * test_prob_v5_mp + best_w_omp * test_prob_v5_omp

    print(f"\n[DOBÓR ZESPOŁU NA FOLD 9 (VAL)]")
    print(f"  Optuna OMP_25 val_auc:              {val_auc_omp:.4f}")
    print(f"  Optuna MP_25  val_auc:              {val_auc_mp:.4f}")
    print(f"  Zespół równy (0.50/0.50) val_auc:   {val_auc_equal:.4f}")
    print(f"  Zespół ważony ({best_w_mp:.2f} MP + {best_w_omp:.2f} OMP) val_auc: {best_val_ens_auc:.4f}")

    models_to_eval = [
        ("v5_optuna_omp_25", "Iteracja 5 — Optuna Baseline (OMP_25)", val_prob_v5_omp, test_prob_v5_omp),
        ("v5_optuna_mp_25", "Iteracja 5 — Optuna Baseline (MP_25)", val_prob_v5_mp, test_prob_v5_mp),
        ("v6_ensemble_mp_omp_25", f"Iteracja 6 — Zespół ({best_w_mp:.2f} MP_25 + {best_w_omp:.2f} OMP_25)", val_prob_v6_ens, test_prob_v6_ens),
    ]

    eval_rows = []
    boot_summary_rows = []
    boot_per_class_rows = []
    all_thresholds = {}
    saved_thr_vecs = {}

    for model_key, nice_title, vp, tp in models_to_eval:
        strategies = compute_all_strategies(y_val, vp)
        all_thresholds[model_key] = strategies

        for strat_name, thr_dict in strategies.items():
            m = evaluate_predictions(y_test, tp, thr_dict)
            eval_rows.append({"model": model_key, "threshold_strategy": strat_name, **m})

        thr_dict = strategies[THRESHOLD_STRATEGY]
        thr_vec = np.array([thr_dict[c] for c in CLASS_NAMES], dtype=np.float32)
        saved_thr_vecs[model_key] = thr_vec

        y_pred_bin = (tp >= thr_vec).astype(int)
        cm_path = CM_DIR / f"cm_{model_key}_{THRESHOLD_STRATEGY}.png"
        plot_confusion_matrices(y_test, y_pred_bin, thr_vec, nice_title, cm_path)

        boot = run_bootstrap_single(y_test, tp, thr_vec, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED)
        b_row = {
            "model": model_key,
            "threshold_strategy": THRESHOLD_STRATEGY,
            "macro_auc_mean": round(boot["macro_auc"][0], 4),
            "macro_auc_ci95": f"[{boot['macro_auc'][1]:.4f}, {boot['macro_auc'][2]:.4f}]",
            "micro_auc_mean": round(boot["micro_auc"][0], 4),
            "micro_auc_ci95": f"[{boot['micro_auc'][1]:.4f}, {boot['micro_auc'][2]:.4f}]",
            "macro_f1_mean": round(boot["macro_f1"][0], 4),
            "macro_f1_ci95": f"[{boot['macro_f1'][1]:.4f}, {boot['macro_f1'][2]:.4f}]",
            "macro_precision_mean": round(boot["macro_precision"][0], 4),
            "macro_precision_ci95": f"[{boot['macro_precision'][1]:.4f}, {boot['macro_precision'][2]:.4f}]",
            "macro_recall_mean": round(boot["macro_recall"][0], 4),
            "macro_recall_ci95": f"[{boot['macro_recall'][1]:.4f}, {boot['macro_recall'][2]:.4f}]",
            "exact_match_mean": round(boot["exact_match"][0], 4),
            "exact_match_ci95": f"[{boot['exact_match'][1]:.4f}, {boot['exact_match'][2]:.4f}]",
        }
        boot_summary_rows.append(b_row)

        for cls_name in CLASS_NAMES:
            cs = boot["per_class"][cls_name]
            boot_per_class_rows.append({
                "model": model_key,
                "class": cls_name,
                "threshold": round(float(thr_dict[cls_name]), 4),
                "auc_mean": round(cs["auc"][0], 4),
                "auc_ci95": f"[{cs['auc'][1]:.4f}, {cs['auc'][2]:.4f}]",
                "f1_mean": round(cs["f1"][0], 4),
                "f1_ci95": f"[{cs['f1'][1]:.4f}, {cs['f1'][2]:.4f}]",
                "precision_mean": round(cs["precision"][0], 4),
                "precision_ci95": f"[{cs['precision'][1]:.4f}, {cs['precision'][2]:.4f}]",
                "recall_mean": round(cs["recall"][0], 4),
                "recall_ci95": f"[{cs['recall'][1]:.4f}, {cs['recall'][2]:.4f}]",
            })

    comparisons = [
        ("v6_ensemble vs v5_optuna_mp_25", test_prob_v6_ens, saved_thr_vecs["v6_ensemble_mp_omp_25"], test_prob_v5_mp, saved_thr_vecs["v5_optuna_mp_25"]),
        ("v6_ensemble vs v5_optuna_omp_25", test_prob_v6_ens, saved_thr_vecs["v6_ensemble_mp_omp_25"], test_prob_v5_omp, saved_thr_vecs["v5_optuna_omp_25"]),
    ]
    if "omp_25" in v4_preds:
        comparisons.append(("v5_optuna_omp_25 vs v4_baseline_omp_25", test_prob_v5_omp, saved_thr_vecs["v5_optuna_omp_25"], v4_preds["omp_25"]["test_prob"], v4_preds["omp_25"]["thr_vec"]))
        comparisons.append(("v6_ensemble vs v4_baseline_omp_25", test_prob_v6_ens, saved_thr_vecs["v6_ensemble_mp_omp_25"], v4_preds["omp_25"]["test_prob"], v4_preds["omp_25"]["thr_vec"]))
    if "mp_25" in v4_preds:
        comparisons.append(("v5_optuna_mp_25 vs v4_baseline_mp_25", test_prob_v5_mp, saved_thr_vecs["v5_optuna_mp_25"], v4_preds["mp_25"]["test_prob"], v4_preds["mp_25"]["thr_vec"]))
        comparisons.append(("v6_ensemble vs v4_baseline_mp_25", test_prob_v6_ens, saved_thr_vecs["v6_ensemble_mp_omp_25"], v4_preds["mp_25"]["test_prob"], v4_preds["mp_25"]["thr_vec"]))

    paired_rows = []
    for comp_name, pa, ta, pb, tb in comparisons:
        res = run_paired_bootstrap(y_test, pa, ta, pb, tb, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED)
        for metric_key, (md, lo, hi, pv, sig) in res.items():
            paired_rows.append({
                "comparison": comp_name,
                "metric": metric_key,
                "delta": round(md, 4),
                "delta_ci95": f"[{lo:+.4f}, {hi:+.4f}]",
                "p_value": round(pv, 4),
                "significant_95": "TAK" if sig else "NIE",
            })

    df_eval = pd.DataFrame(eval_rows)
    df_boot = pd.DataFrame(boot_summary_rows)
    df_pc = pd.DataFrame(boot_per_class_rows)
    df_paired = pd.DataFrame(paired_rows)

    df_eval.to_csv(RESULTS_DIR / "evaluation_summary_v5_v6.csv", index=False)
    df_boot.to_csv(RESULTS_DIR / f"bootstrap_summary_{THRESHOLD_STRATEGY}_v5_v6.csv", index=False)
    df_pc.to_csv(RESULTS_DIR / f"bootstrap_per_class_{THRESHOLD_STRATEGY}_v5_v6.csv", index=False)
    df_paired.to_csv(RESULTS_DIR / f"paired_bootstrap_v5_v6_vs_v4_{THRESHOLD_STRATEGY}.csv", index=False)

    ensemble_config = {
        "w_mp_25": best_w_mp,
        "w_omp_25": best_w_omp,
        "val_auc_omp_25": round(val_auc_omp, 4),
        "val_auc_mp_25": round(val_auc_mp, 4),
        "val_auc_ensemble_equal_50_50": round(val_auc_equal, 4),
        "val_auc_ensemble_weighted": round(best_val_ens_auc, 4),
        "thresholds": all_thresholds,
    }
    with open(RESULTS_DIR / "final_v5_v6_config_and_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(ensemble_config, f, indent=2)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    print(f"\n{'='*80}\nFINALNA EWALUACJA NA FOLD 10 (TEST) — STRATEGIA: {THRESHOLD_STRATEGY}\n{'='*80}")
    print(df_boot.to_string(index=False))

    print("\n--- Wyniki per klasa (NORM, MI, STTC, CD, HYP) — Fold 10 ---")
    print(df_pc.to_string(index=False))

    print("\n--- Sparowane testy istotności (N=1000) — metryki globalne ---")
    g_mask = df_paired["metric"].isin(["macro_auc", "micro_auc", "macro_f1", "exact_match"])
    print(df_paired[g_mask].to_string(index=False))
    print(f"\nWszystkie pliki CSV, JSON i macierze pomyłek zapisano w: {RESULTS_DIR}")

if __name__ == "__main__":
    main()
