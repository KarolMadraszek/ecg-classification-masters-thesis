from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp4"
OUT_DIR = BASE_DIR / "results" / "mp_omp4" / "learning_curves"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = ["omp_25", "mp_25"]
ARCHITECTURES = ["baseline", "densenet121"]

def plot_single_model(df, variant, arch, out_path):
    epochs = df["epoch"] + 1 if "epoch" in df.columns else range(1, len(df) + 1)
    best_idx = df["val_auc"].idxmax()
    best_epoch = int(epochs.iloc[best_idx]) if hasattr(epochs, "iloc") else best_idx + 1
    best_val_auc = df["val_auc"].iloc[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
    fig.suptitle(
        f"Krzywe uczenia (Iteracja 4 — Fuzja multimodalna) | {arch.upper()} + [age, sex] — {variant.upper()}",
        fontsize=12,
        fontweight="bold"
    )

    axes[0].plot(epochs, df["loss"], label="Trening (loss)", linewidth=2)
    axes[0].plot(epochs, df["val_loss"], label="Walidacja (val_loss)", linewidth=2)
    axes[0].axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Najlepsza epoka ({best_epoch})")
    axes[0].set_title("Funkcja straty (Focal Loss)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Strata")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    axes[1].plot(epochs, df["auc"], label="Trening (auc)", linewidth=2)
    axes[1].plot(epochs, df["val_auc"], label="Walidacja (val_auc)", linewidth=2)
    axes[1].axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Max val_auc = {best_val_auc:.4f}")
    axes[1].set_title("Pole pod krzywą ROC (AUC)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("AUC")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_variant_summary(histories, variant, out_path):
    n_models = len(histories)
    if n_models == 0:
        return

    fig, axes = plt.subplots(n_models, 2, figsize=(13, 4.4 * n_models), dpi=200)
    if n_models == 1:
        axes = [axes]

    fig.suptitle(
        f"Porównanie krzywych uczenia (Iteracja 4 — Fuzja multimodalna) | Wariant: {variant.upper()}",
        fontsize=13,
        fontweight="bold"
    )

    for row_idx, (arch, df) in enumerate(histories.items()):
        epochs = df["epoch"] + 1 if "epoch" in df.columns else range(1, len(df) + 1)
        best_idx = df["val_auc"].idxmax()
        best_epoch = int(epochs.iloc[best_idx]) if hasattr(epochs, "iloc") else best_idx + 1
        best_val_auc = df["val_auc"].iloc[best_idx]

        ax_loss = axes[row_idx][0]
        ax_loss.plot(epochs, df["loss"], label="Trening", linewidth=2)
        ax_loss.plot(epochs, df["val_loss"], label="Walidacja", linewidth=2)
        ax_loss.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7)
        ax_loss.set_title(f"{arch.upper()} + [age, sex] — Focal Loss")
        ax_loss.set_xlabel("Epoka")
        ax_loss.set_ylabel("Strata")
        ax_loss.grid(True, linestyle=":", alpha=0.6)
        ax_loss.legend()

        ax_auc = axes[row_idx][1]
        ax_auc.plot(epochs, df["auc"], label="Trening", linewidth=2)
        ax_auc.plot(epochs, df["val_auc"], label="Walidacja", linewidth=2)
        ax_auc.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best ({best_epoch}): {best_val_auc:.4f}")
        ax_auc.set_title(f"{arch.upper()} + [age, sex] — AUC")
        ax_auc.set_xlabel("Epoka")
        ax_auc.set_ylabel("AUC")
        ax_auc.grid(True, linestyle=":", alpha=0.6)
        ax_auc.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    for variant in VARIANTS:
        variant_histories = {}

        for arch in ARCHITECTURES:
            csv_path = MODELS_ROOT / variant / f"history_{arch}_v4.csv"
            if not csv_path.exists():
                print(f"[POMINIĘTO] Brak pliku historii: {csv_path}")
                continue

            df = pd.read_csv(csv_path)
            variant_histories[arch] = df

            single_out = OUT_DIR / f"lc_{variant}_{arch}_v4.png"
            plot_single_model(df, variant, arch, single_out)
            print(f"Zapisano: {single_out}")

        if variant_histories:
            summary_out = OUT_DIR / f"lc_{variant}_summary_v4.png"
            plot_variant_summary(variant_histories, variant, summary_out)
            print(f"Zapisano planszę zbiorczą: {summary_out}")

if __name__ == "__main__":
    main()
