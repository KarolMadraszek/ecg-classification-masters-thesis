from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
PERM_DIR = BASE_DIR / "results" / "mp_omp4" / "permutation_importance"

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
FEATURE_LABELS = {
    "signal_ecg": "Sygnał EKG (tensor)",
    "meta_all": "Dane kliniczne (age + sex)",
    "age": "Wiek (age)",
    "sex": "Płeć (sex)",
}
N_REPEATS = 50

def plot_global_importance(df_global, out_path):
    pairs = list(df_global[["variant", "architecture"]].drop_duplicates().itertuples(index=False, name=None))
    model_keys = [f"{v.upper()}\n{a.upper()}" for v, a in pairs]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=200)
    fig.suptitle(
        f"Test permutacyjny istotności cech (Iteracja 4, N = {N_REPEATS} powtórzeń) — Spadek Macro AUC",
        fontsize=13,
        fontweight="bold",
    )

    panel1_feats = ["signal_ecg", "meta_all"]
    colors1 = ["#1f77b4", "#ff7f0e"]
    x = np.arange(len(pairs))
    width = 0.34
    max_top1 = 0.0

    for idx, (feat, color) in enumerate(zip(panel1_feats, colors1)):
        means, stds = [], []
        for var, arch in pairs:
            sub = df_global[(df_global["variant"] == var) & (df_global["architecture"] == arch) & (df_global["feature"] == feat)]
            means.append(float(sub["delta_macro_auc_mean"].iloc[0]))
            stds.append(float(sub["delta_macro_auc_std"].iloc[0]))

        bars = axes[0].bar(
            x + (idx - 0.5) * width, means, width, yerr=stds, capsize=4,
            label=FEATURE_LABELS[feat], color=color, alpha=0.9
        )
        for bar, val, sd in zip(bars, means, stds):
            y_pos = val + sd + 0.0045
            max_top1 = max(max_top1, y_pos)
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold"
            )

    axes[0].set_ylim(0, max_top1 * 1.15)
    axes[0].set_title("Wkład modalności: Sygnał EKG vs Dane kliniczne")
    axes[0].set_ylabel("Spadek Macro AUC (Δ AUC)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_keys, fontsize=9)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", framealpha=0.95)

    panel2_feats = ["meta_all", "age", "sex"]
    colors2 = ["#ff7f0e", "#2ca02c", "#9467bd"]
    width2 = 0.25
    max_top2 = 0.0
    min_bot2 = 0.0

    for idx, (feat, color) in enumerate(zip(panel2_feats, colors2)):
        means, stds = [], []
        for var, arch in pairs:
            sub = df_global[(df_global["variant"] == var) & (df_global["architecture"] == arch) & (df_global["feature"] == feat)]
            means.append(float(sub["delta_macro_auc_mean"].iloc[0]))
            stds.append(float(sub["delta_macro_auc_std"].iloc[0]))

        bars = axes[1].bar(
            x + (idx - 1) * width2, means, width2, yerr=stds, capsize=3,
            label=FEATURE_LABELS[feat], color=color, alpha=0.9
        )
        for bar, val, sd in zip(bars, means, stds):
            if val >= 0:
                y_pos = val + sd + 0.0025
                va = "bottom"
                max_top2 = max(max_top2, y_pos)
            else:
                y_pos = val - sd - 0.0025
                va = "top"
                min_bot2 = min(min_bot2, y_pos)
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{val:.4f}",
                ha="center", va=va, fontsize=7.5, fontweight="bold"
            )

    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylim(min_bot2 - 0.008, max_top2 * 1.28)
    axes[1].set_title("Szczegółowy wkład gałęzi klinicznej (age vs sex)")
    axes[1].set_ylabel("Spadek Macro AUC (Δ AUC)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_keys, fontsize=9)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper left", framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_clinical_per_class(df_per_class, out_path):
    pairs = list(df_per_class[["variant", "architecture"]].drop_duplicates().itertuples(index=False, name=None))
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=200, sharey=True)
    axes_flat = axes.flatten()

    fig.suptitle(
        f"Wpływ wieku (age) i płci (sex) na AUC poszczególnych klas (N = {N_REPEATS} permutacji)",
        fontsize=13,
        fontweight="bold",
    )

    x = np.arange(len(CLASS_NAMES))
    width = 0.34
    global_max_y = 0.0
    global_min_y = 0.0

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
            for bar, val, sd in zip(bars, means, stds):
                if val >= 0:
                    y_pos = val + sd + 0.003
                    va = "bottom"
                    global_max_y = max(global_max_y, y_pos)
                else:
                    y_pos = val - sd - 0.003
                    va = "top"
                    global_min_y = min(global_min_y, y_pos)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_pos,
                    f"{val:+.3f}",
                    ha="center", va=va, fontsize=7.8, fontweight="bold"
                )

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{arch.upper()} + [age, sex] — {var.upper()}", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, fontsize=10, fontweight="bold")
        if ax_idx % 2 == 0:
            ax.set_ylabel("Spadek AUC po permutacji (Δ AUC)")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", framealpha=0.95)

    for ax in axes_flat:
        ax.set_ylim(global_min_y - 0.015, global_max_y * 1.18)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    df_global = pd.read_csv(PERM_DIR / "perm_importance_global_v4.csv")
    df_per_class = pd.read_csv(PERM_DIR / "perm_importance_per_class_v4.csv")

    out_g = PERM_DIR / "perm_modalities_global_v4.png"
    out_pc = PERM_DIR / "perm_clinical_per_class_v4.png"

    plot_global_importance(df_global, out_g)
    plot_clinical_per_class(df_per_class, out_pc)

    print(f"Odświeżono wykresy permutacyjne:\n  -> {out_g}\n  -> {out_pc}")

if __name__ == "__main__":
    main()
