from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp2"
PLOTS_DIR = BASE_DIR / "results" / "mp_omp2" / "learning_curves"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = ["mp_25", "mp_50", "omp_25", "omp_50"]
ARCHITECTURES = [
    "baseline",
    "resnet50v2",
    "efficientnetb0",
    "mobilenetv2",
    "densenet121"
]

ARCH_LABELS = {
    "baseline": "Baseline CNN",
    "resnet50v2": "ResNet50V2",
    "efficientnetb0": "EfficientNetB0",
    "mobilenetv2": "MobileNetV2",
    "densenet121": "DenseNet121",
}

COLORS = {
    "baseline": "#1f77b4",
    "resnet50v2": "#ff7f0e",
    "efficientnetb0": "#2ca02c",
    "mobilenetv2": "#d62728",
    "densenet121": "#9467bd",
}


def load_history(variant_name, arch):
    csv_path = MODELS_ROOT / variant_name / f"history_{arch}_v2.csv"
    if not csv_path.exists():
        print(f"[POMINIĘTO] Brak pliku historii: {csv_path}")
        return None
    return pd.read_csv(csv_path)


def plot_variant_val_comparison(variant_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    fig.suptitle(f"Krzywe walidacyjne (Iteracja 2 - Fine-Tuning) | Wariant: {variant_name.upper()}", fontsize=14, fontweight="bold")

    plotted_any = False

    for arch in ARCHITECTURES:
        df = load_history(variant_name, arch)
        if df is None:
            continue

        epochs = df["epoch"] + 1 if "epoch" in df.columns else range(1, len(df) + 1)
        label = ARCH_LABELS.get(arch, arch)
        color = COLORS.get(arch, None)

        if "val_loss" in df.columns:
            axes[0].plot(epochs, df["val_loss"], label=label, color=color, linewidth=2)
        if "val_auc" in df.columns:
            axes[1].plot(epochs, df["val_auc"], label=label, color=color, linewidth=2)

        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return

    axes[0].set_title("Strata walidacyjna (val_loss)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Binary Cross-Entropy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].set_title("AUC walidacyjne (val_auc)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("AUC")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = PLOTS_DIR / f"curves_val_comparison_{variant_name}.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Zapisano wykres zbiorczy: {out_path}")


def plot_variant_train_val_grid(variant_name):
    fig, axes = plt.subplots(len(ARCHITECTURES), 2, figsize=(13, 18), dpi=300)
    fig.suptitle(f"Przebieg uczenia Train vs Val (Iteracja 2) | Wariant: {variant_name.upper()}", fontsize=15, fontweight="bold")

    plotted_any = False

    for row_idx, arch in enumerate(ARCHITECTURES):
        df = load_history(variant_name, arch)
        ax_loss = axes[row_idx, 0]
        ax_auc = axes[row_idx, 1]
        label = ARCH_LABELS.get(arch, arch)

        if df is None:
            ax_loss.set_title(f"{label} - brak danych")
            ax_auc.set_title(f"{label} - brak danych")
            continue

        epochs = df["epoch"] + 1 if "epoch" in df.columns else range(1, len(df) + 1)

        ax_loss.plot(epochs, df["loss"], label="Train Loss", color="#1f77b4", linewidth=2)
        ax_loss.plot(epochs, df["val_loss"], label="Val Loss", color="#d62728", linestyle="--", linewidth=2)
        ax_loss.set_title(f"{label} — Loss")
        ax_loss.set_xlabel("Epoka")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.5)
        ax_loss.legend()

        ax_auc.plot(epochs, df["auc"], label="Train AUC", color="#2ca02c", linewidth=2)
        ax_auc.plot(epochs, df["val_auc"], label="Val AUC", color="#ff7f0e", linestyle="--", linewidth=2)
        ax_auc.set_title(f"{label} — AUC")
        ax_auc.set_xlabel("Epoka")
        ax_auc.set_ylabel("AUC")
        ax_auc.grid(True, linestyle="--", alpha=0.5)
        ax_auc.legend()

        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = PLOTS_DIR / f"curves_grid_{variant_name}.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Zapisano siatkę Train vs Val: {out_path}")


def main():
    for variant in VARIANTS:
        plot_variant_val_comparison(variant)
        plot_variant_train_val_grid(variant)


if __name__ == "__main__":
    main()