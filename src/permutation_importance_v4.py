import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_auc_score, f1_score

from src.split_and_scale_multimodal import load_and_split_multimodal_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp4"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp4"
PERM_DIR = RESULTS_DIR / "permutation_importance"
PERM_DIR.mkdir(parents=True, exist_ok=True)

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
FEATURES_TO_TEST = ["signal_ecg", "meta_all", "age", "sex"]
FEATURE_LABELS = {
    "signal_ecg": "Sygnał EKG (tensor)",
    "meta_all": "Dane kliniczne (age + sex)",
    "age": "Wiek (age)",
    "sex": "Płeć (sex)",
}

N_REPEATS = 50
RANDOM_SEED = 42
BATCH_SIZE = 128

def find_nested_backbone(model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    return None

def extract_signal_embeddings(model, X_sig, arch, batch_size=128):
    backbone = find_nested_backbone(model) if arch == "densenet121" else None
    outputs = []

    for start in range(0, len(X_sig), batch_size):
        batch = tf.convert_to_tensor(X_sig[start:start + batch_size], dtype=tf.float32)

        if arch == "baseline":
            x = model.get_layer("conv1")(batch)
            x = model.get_layer("pool1")(x)
            x = model.get_layer("bn1")(x, training=False)
            x = model.get_layer("conv2")(x)
            x = model.get_layer("pool2")(x)
            x = model.get_layer("bn2")(x, training=False)
            x = model.get_layer("conv3")(x)
            x = model.get_layer("pool3")(x)
            x = model.get_layer("bn3")(x, training=False)
            x = model.get_layer("signal_gap")(x)
        elif arch == "densenet121":
            x = model.get_layer("rgb_adapter")(batch)
            x = model.get_layer("resize_for_backbone")(x)
            x = backbone(x, training=False)
            x = model.get_layer("gap")(x)
            x = model.get_layer("signal_dropout")(x, training=False)
            x = model.get_layer("signal_proj")(x)
            x = model.get_layer("signal_proj_bn")(x, training=False)
            x = model.get_layer("signal_proj_dropout")(x, training=False)
        else:
            raise ValueError(f"Nieobsługiwana architektura: {arch}")

        outputs.append(x.numpy())

    return np.vstack(outputs).astype(np.float32)

def predict_from_embeddings(model, E_sig, X_meta):
    sig_t = tf.convert_to_tensor(E_sig, dtype=tf.float32)
    meta_t = tf.convert_to_tensor(X_meta, dtype=tf.float32)

    m = model.get_layer("meta_dense_1")(meta_t)
    m = model.get_layer("meta_bn")(m, training=False)
    m = model.get_layer("meta_dropout")(m, training=False)
    m = model.get_layer("meta_dense_2")(m)

    fused = model.get_layer("fusion_concat")([sig_t, m])
    fused = model.get_layer("fusion_dense")(fused)
    fused = model.get_layer("fusion_dropout")(fused, training=False)
    preds = model.get_layer("classifier")(fused)
    return preds.numpy()

def plot_global_importance(df_global, out_path):
    model_keys = [
        f"{row['variant'].upper()}\n{row['architecture'].upper()}"
        for _, row in df_global[["variant", "architecture"]].drop_duplicates().iterrows()
    ]
    pairs = list(df_global[["variant", "architecture"]].drop_duplicates().itertuples(index=False, name=None))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=200)
    fig.suptitle(
        f"Test permutacyjny istotności cech (Iteracja 4, N = {N_REPEATS} powtórzeń) — Spadek Macro AUC",
        fontsize=13,
        fontweight="bold",
    )

    panel1_feats = ["signal_ecg", "meta_all"]
    colors1 = ["#1f77b4", "#ff7f0e"]
    x = np.arange(len(pairs))
    width = 0.34

    for idx, (feat, color) in enumerate(zip(panel1_feats, colors1)):
        means, stds = [], []
        for var, arch in pairs:
            sub = df_global[(df_global["variant"] == var) & (df_global["architecture"] == arch) & (df_global["feature"] == feat)]
            means.append(sub["delta_macro_auc_mean"].iloc[0])
            stds.append(sub["delta_macro_auc_std"].iloc[0])
        bars = axes[0].bar(
            x + (idx - 0.5) * width, means, width, yerr=stds, capsize=4,
            label=FEATURE_LABELS[feat], color=color, alpha=0.9
        )
        for bar, val in zip(bars, means):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.004,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold"
            )

    axes[0].set_title("Wkład modalności: Sygnał EKG vs Dane kliniczne")
    axes[0].set_ylabel("Spadek Macro AUC (Δ AUC)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_keys, fontsize=9)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].legend()

    panel2_feats = ["meta_all", "age", "sex"]
    colors2 = ["#ff7f0e", "#2ca02c", "#9467bd"]
    width2 = 0.25

    for idx, (feat, color) in enumerate(zip(panel2_feats, colors2)):
        means, stds = [], []
        for var, arch in pairs:
            sub = df_global[(df_global["variant"] == var) & (df_global["architecture"] == arch) & (df_global["feature"] == feat)]
            means.append(sub["delta_macro_auc_mean"].iloc[0])
            stds.append(sub["delta_macro_auc_std"].iloc[0])
        bars = axes[1].bar(
            x + (idx - 1) * width2, means, width2, yerr=stds, capsize=3,
            label=FEATURE_LABELS[feat], color=color, alpha=0.9
        )
        for bar, val in zip(bars, means):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                max(bar.get_height(), 0) + 0.0012,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold"
            )

    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Szczegółowy wkład gałęzi klinicznej (age vs sex)")
    axes[1].set_ylabel("Spadek Macro AUC (Δ AUC)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_keys, fontsize=9)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_clinical_per_class(df_per_class, out_path):
    pairs = list(df_per_class[["variant", "architecture"]].drop_duplicates().itertuples(index=False, name=None))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), dpi=200, sharey=True)
    axes_flat = axes.flatten()

    fig.suptitle(
        f"Wpływ wieku (age) i płci (sex) na AUC poszczególnych klas (N = {N_REPEATS} permutacji)",
        fontsize=13,
        fontweight="bold",
    )

    x = np.arange(len(CLASS_NAMES))
    width = 0.34

    for ax_idx, (var, arch) in enumerate(pairs):
        ax = axes_flat[ax_idx]
        sub_model = df_per_class[(df_per_class["variant"] == var) & (df_per_class["architecture"] == arch)]

        for f_idx, (feat, color) in enumerate([("age", "#2ca02c"), ("sex", "#9467bd")]):
            sub_f = sub_model[sub_model["feature"] == feat].set_index("class").loc[CLASS_NAMES]
            means = sub_f["delta_auc_mean"].values
            stds = sub_f["delta_auc_std"].values

            bars = ax.bar(
                x + (f_idx - 0.5) * width, means, width, yerr=stds, capsize=3,
                label=FEATURE_LABELS[feat], color=color, alpha=0.9
            )
            for bar, val in zip(bars, means):
                y_pos = bar.get_height() + 0.0018 if val >= 0 else 0.0018
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_pos,
                    f"{val:+.3f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold"
                )

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{arch.upper()} + [age, sex] — {var.upper()}", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, fontsize=10, fontweight="bold")
        if ax_idx % 2 == 0:
            ax.set_ylabel("Spadek AUC po permutacji (Δ AUC)")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    if not THRESHOLDS_JSON.exists():
        raise FileNotFoundError(
            f"Brak pliku progów: {THRESHOLDS_JSON}. Uruchom najpierw: python -m src.evaluate_multimodal_v4"
        )

    with open(THRESHOLDS_JSON, "r", encoding="utf-8") as f:
        all_thresholds = json.load(f)

    global_rows = []
    per_class_rows = []

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*78}\nTEST PERMUTACYJNY ISTOTNOŚCI CECH (ITERACJA 4) | WARIANT: {variant_name.upper()}\n{'='*78}")
        _, _, ((X_test, X_meta_test), y_test) = load_and_split_multimodal_variant(tensor_file)
        n_samples = len(y_test)

        for arch in ARCHITECTURES:
            model_path = MODELS_ROOT / variant_name / f"best_{arch}_v4.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak modelu: {model_path}")
                continue

            key = f"{variant_name}_{arch}"
            thr_dict = all_thresholds[key][THRESHOLD_STRATEGY]
            thr_vec = np.array([thr_dict[c] for c in CLASS_NAMES], dtype=np.float32)

            print(f"\n--- {arch.upper()} + [age, sex] ({variant_name.upper()}) ---")
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(str(model_path), compile=False)

            E_sig = extract_signal_embeddings(model, X_test, arch, batch_size=BATCH_SIZE)
            y_prob_base = predict_from_embeddings(model, E_sig, X_meta_test)

            check_full = model.predict([X_test[:32], X_meta_test[:32]], batch_size=32, verbose=0)
            max_diff = float(np.max(np.abs(check_full - y_prob_base[:32])))
            assert max_diff < 1e-4, f"Rozbieżność szybkiej predykcji z pełnym modelem: {max_diff}"

            base_auc_per_class = roc_auc_score(y_test, y_prob_base, average=None)
            base_macro_auc = float(np.mean(base_auc_per_class))
            base_pred_bin = (y_prob_base >= thr_vec).astype(int)
            base_f1_per_class = f1_score(y_test, base_pred_bin, average=None, zero_division=0)
            base_macro_f1 = float(np.mean(base_f1_per_class))

            print(
                f"Wynik bazowy (bez permutacji): Macro AUC = {base_macro_auc:.4f} | "
                f"Macro F1 ({THRESHOLD_STRATEGY}) = {base_macro_f1:.4f} | "
                f"Test zgodności: max_diff = {max_diff:.2e}"
            )

            rng = np.random.default_rng(RANDOM_SEED)

            for feat in FEATURES_TO_TEST:
                d_macro_aucs = []
                d_macro_f1s = []
                d_class_aucs = []
                d_class_f1s = []

                for _ in range(N_REPEATS):
                    perm_idx = rng.permutation(n_samples)

                    if feat == "signal_ecg":
                        E_use = E_sig[perm_idx]
                        M_use = X_meta_test
                    elif feat == "meta_all":
                        E_use = E_sig
                        M_use = X_meta_test[perm_idx]
                    elif feat == "age":
                        E_use = E_sig
                        M_use = X_meta_test.copy()
                        M_use[:, 0] = M_use[perm_idx, 0]
                    elif feat == "sex":
                        E_use = E_sig
                        M_use = X_meta_test.copy()
                        M_use[:, 1] = M_use[perm_idx, 1]
                    else:
                        raise ValueError(feat)

                    y_prob_perm = predict_from_embeddings(model, E_use, M_use)
                    perm_auc_pc = roc_auc_score(y_test, y_prob_perm, average=None)
                    perm_pred_bin = (y_prob_perm >= thr_vec).astype(int)
                    perm_f1_pc = f1_score(y_test, perm_pred_bin, average=None, zero_division=0)

                    d_class_aucs.append(base_auc_per_class - perm_auc_pc)
                    d_class_f1s.append(base_f1_per_class - perm_f1_pc)
                    d_macro_aucs.append(base_macro_auc - float(np.mean(perm_auc_pc)))
                    d_macro_f1s.append(base_macro_f1 - float(np.mean(perm_f1_pc)))

                d_class_aucs = np.asarray(d_class_aucs)
                d_class_f1s = np.asarray(d_class_f1s)

                g_row = {
                    "variant": variant_name,
                    "architecture": arch,
                    "feature": feat,
                    "base_macro_auc": round(base_macro_auc, 4),
                    "delta_macro_auc_mean": round(float(np.mean(d_macro_aucs)), 4),
                    "delta_macro_auc_std": round(float(np.std(d_macro_aucs)), 4),
                    "base_macro_f1": round(base_macro_f1, 4),
                    "delta_macro_f1_mean": round(float(np.mean(d_macro_f1s)), 4),
                    "delta_macro_f1_std": round(float(np.std(d_macro_f1s)), 4),
                }
                global_rows.append(g_row)

                for c_idx, cls_name in enumerate(CLASS_NAMES):
                    per_class_rows.append({
                        "variant": variant_name,
                        "architecture": arch,
                        "feature": feat,
                        "class": cls_name,
                        "base_auc": round(float(base_auc_per_class[c_idx]), 4),
                        "delta_auc_mean": round(float(np.mean(d_class_aucs[:, c_idx])), 4),
                        "delta_auc_std": round(float(np.std(d_class_aucs[:, c_idx])), 4),
                        "base_f1": round(float(base_f1_per_class[c_idx]), 4),
                        "delta_f1_mean": round(float(np.mean(d_class_f1s[:, c_idx])), 4),
                        "delta_f1_std": round(float(np.std(d_class_f1s[:, c_idx])), 4),
                    })

                print(
                    f"  [{feat:10s}] Δ Macro AUC: {g_row['delta_macro_auc_mean']:+.4f} ± {g_row['delta_macro_auc_std']:.4f} | "
                    f"Δ Macro F1: {g_row['delta_macro_f1_mean']:+.4f} ± {g_row['delta_macro_f1_std']:.4f}"
                )

    if global_rows:
        df_global = pd.DataFrame(global_rows)
        df_per_class = pd.DataFrame(per_class_rows)

        out_global_csv = PERM_DIR / "perm_importance_global_v4.csv"
        out_pc_csv = PERM_DIR / "perm_importance_per_class_v4.csv"
        df_global.to_csv(out_global_csv, index=False)
        df_per_class.to_csv(out_pc_csv, index=False)

        plot_global_importance(df_global, PERM_DIR / "perm_modalities_global_v4.png")
        plot_clinical_per_class(df_per_class, PERM_DIR / "perm_clinical_per_class_v4.png")

        print(f"\n{'='*78}")
        print(f"ZAPISANO TABELE -> {out_global_csv}")
        print(f"                -> {out_pc_csv}")
        print(f"ZAPISANO WYKRESY -> {PERM_DIR / 'perm_modalities_global_v4.png'}")
        print(f"                 -> {PERM_DIR / 'perm_clinical_per_class_v4.png'}")
        print(f"{'='*78}\n")

        print("--- Podsumowanie globalne testu permutacyjnego ---")
        print(df_global.to_string(index=False))

        print("\n--- Wpływ wieku i płci na AUC poszczególnych klas (Baseline & DenseNet121) ---")
        clin_df = df_per_class[df_per_class["feature"].isin(["age", "sex"])]
        print(clin_df[["variant", "architecture", "feature", "class", "delta_auc_mean", "delta_auc_std", "delta_f1_mean"]].to_string(index=False))

if __name__ == "__main__":
    main()
