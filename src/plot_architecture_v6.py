import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_JSON = BASE_DIR / "results" / "mp_omp5_v6" / "final_v5_v6_config_and_thresholds.json"
OUT_PNG = BASE_DIR / "results" / "mp_omp5_v6" / "architektura_multimodalna_v6.png"

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]

def load_ensemble_params():
    w_mp, w_omp = 0.46, 0.54
    thr_str = "NORM (0,38), MI (0,46), STTC (0,50), CD (0,45), HYP (0,44)"

    if CONFIG_JSON.exists():
        with open(CONFIG_JSON, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        w_mp = float(cfg.get("w_mp_25", w_mp))
        w_omp = float(cfg.get("w_omp_25", w_omp))
        thr_dict = cfg.get("thresholds", {}).get("v6_ensemble_mp_omp_25", {}).get("opt_youden", {})
        if thr_dict:
            parts = [f"{c} ({thr_dict[c]:.2f}".replace(".", ",") + ")" for c in CLASS_NAMES if c in thr_dict]
            thr_str = ", ".join(parts)

    return w_mp, w_omp, thr_str

def draw_box(ax, cx, cy, w, h, title, body="", facecolor="#ffffff", edgecolor="#334155",
             lw=1.4, title_size=8.8, body_size=7.6, title_color="#0f172a", body_color="#334155", zorder=3):
    x0 = cx - w / 2.0
    y0 = cy - h / 2.0
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)

    if body:
        ax.text(
            cx, cy + h * 0.22, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=zorder + 1,
        )
        ax.text(
            cx, cy - h * 0.16, body,
            ha="center", va="center", fontsize=body_size, linespacing=1.28,
            color=body_color, zorder=zorder + 1,
        )
    else:
        ax.text(
            cx, cy, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=zorder + 1,
        )

def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4, rad=0.0, zorder=2):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arrow)

def draw_branch(ax, x_offset, variant_title, tensor_label, fusion_units, dropout_val):
    x_sig = x_offset - 0.115
    x_meta = x_offset + 0.115

    draw_box(
        ax, x_offset, 0.905, 0.24, 0.042,
        variant_title,
        facecolor="#f8fafc", edgecolor="#475569", lw=1.5, title_size=9.5,
    )

    draw_box(
        ax, x_sig, 0.815, 0.205, 0.068,
        tensor_label,
        "(12 × 25 × 6)\n[Odprowadzenia × Atomy × Cechy]",
        facecolor="#eff6ff", edgecolor="#2563eb", lw=1.4, title_size=8.3, body_size=7.2,
    )
    draw_box(
        ax, x_meta, 0.815, 0.205, 0.068,
        "Metadane kliniczne (2)",
        "Wiek [age, Z-score]\nPłeć [sex ∈ {0, 1}]",
        facecolor="#fff7ed", edgecolor="#ea580c", lw=1.4, title_size=8.3, body_size=7.2,
    )

    draw_arrow(ax, x_offset - 0.05, 0.884, x_sig, 0.851, color="#475569")
    draw_arrow(ax, x_offset + 0.05, 0.884, x_meta, 0.851, color="#475569")

    container = FancyBboxPatch(
        (x_offset - 0.228, 0.275), 0.456, 0.480,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#f8fafc",
        edgecolor="#94a3b8",
        linestyle="--",
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(container)
    ax.text(
        x_offset, 0.738,
        f"Model {tensor_label.split()[-1]} (Multimodalny 2D-CNN + MLP)",
        ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1e293b", zorder=2,
    )

    draw_box(
        ax, x_sig, 0.600, 0.205, 0.215,
        "Ekstraktor sygnałowy (2D-CNN)",
        "Blok 1: Conv2D(64, 3×5, ReLU) → Pool(1×2) → BN\n"
        "Blok 2: Conv2D(128, 3×5, ReLU) → Pool(2×2) → BN\n"
        "Blok 3: Conv2D(256, 3×3, ReLU) → Pool(2×2) → BN\n"
        "GlobalAveragePooling2D\n"
        "→ Reprezentacja ukryta (256-d)",
        facecolor="#dbeafe", edgecolor="#1d4ed8", lw=1.4, title_size=8.1, body_size=6.8,
    )

    draw_box(
        ax, x_meta, 0.600, 0.205, 0.215,
        "Ekstraktor kliniczny (MLP)",
        "Dense(32, ReLU)\n"
        "BatchNormalization\n"
        "Dropout(0,20)\n"
        "Dense(32, ReLU)\n"
        "→ Reprezentacja ukryta (32-d)",
        facecolor="#ffedd5", edgecolor="#c2410c", lw=1.4, title_size=8.1, body_size=7.0,
    )

    draw_arrow(ax, x_sig, 0.780, x_sig, 0.710, color="#1d4ed8")
    draw_arrow(ax, x_meta, 0.780, x_meta, 0.710, color="#c2410c")

    draw_box(
        ax, x_offset, 0.432, 0.26, 0.052,
        "Fuzja reprezentacji",
        "Wektor połączony: [256-d + 32-d = 288-d]",
        facecolor="#ffffff", edgecolor="#334155", lw=1.4, title_size=8.1, body_size=7.1,
    )
    draw_arrow(ax, x_sig, 0.491, x_offset - 0.06, 0.460, color="#1d4ed8", rad=0.12)
    draw_arrow(ax, x_meta, 0.491, x_offset + 0.06, 0.460, color="#c2410c", rad=-0.12)

    # Głowica klasyfikująca (z różnymi parametrami Optuny dla MP_25 i OMP_25)
    drop_str = f"{dropout_val:.2f}".replace(".", ",")
    draw_box(
        ax, x_offset, 0.335, 0.31, 0.072,
        "Głowica klasyfikująca (Optuna v5)",
        f"Dense({fusion_units}, ReLU) → Dropout({drop_str})\n"
        "Wyjście: Dense(5, aktywacja Sigmoid)",
        facecolor="#f1f5f9", edgecolor="#334155", lw=1.4, title_size=8.1, body_size=7.1,
    )
    draw_arrow(ax, x_offset, 0.405, x_offset, 0.373, color="#334155")

    sub_tag = "MP" if "MP_25" in tensor_label and "OMP" not in tensor_label else "OMP"
    draw_box(
        ax, x_offset, 0.215, 0.27, 0.056,
        f"Predykcje P_{sub_tag} ∈ [0, 1]⁵",
        "Klasy: NORM, MI, STTC, CD, HYP",
        facecolor="#ffffff", edgecolor="#0f172a", lw=1.5, title_size=8.4, body_size=7.1,
    )
    draw_arrow(ax, x_offset, 0.298, x_offset, 0.245, color="#0f172a")

def main():
    w_mp, w_omp, thr_str = load_ensemble_params()
    w_mp_s = f"{w_mp:.2f}".replace(".", ",")
    w_omp_s = f"{w_omp:.2f}".replace(".", ",")

    fig, ax = plt.subplots(figsize=(15.5, 9.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.965,
        f"Architektura multimodalna (Optuna v5) i zespół modeli v6 ({w_mp_s} MP_25 + {w_omp_s} OMP_25)",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    draw_branch(
        ax,
        x_offset=0.255,
        variant_title="Dekompozycja MP (25 atomów)",
        tensor_label="Tensor atomowy MP_25",
        fusion_units=64,
        dropout_val=0.25,
    )

    draw_branch(
        ax,
        x_offset=0.745,
        variant_title="Dekompozycja OMP (25 atomów)",
        tensor_label="Tensor atomowy OMP_25",
        fusion_units=192,
        dropout_val=0.50,
    )

    draw_box(
        ax, 0.50, 0.145, 0.34, 0.056,
        "Złożenie ważone zespołu v6",
        f"P_ens = {w_mp_s} · P_MP + {w_omp_s} · P_OMP",
        facecolor="#ecfdf5", edgecolor="#059669", lw=1.6, title_size=8.6, body_size=7.6,
    )
    draw_arrow(ax, 0.255, 0.186, 0.328, 0.145, color="#059669", lw=1.6, rad=0.14)
    draw_arrow(ax, 0.745, 0.186, 0.672, 0.145, color="#059669", lw=1.6, rad=-0.14)

    ax.text(0.265, 0.148, f"× {w_mp_s}\n(waga MP)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#065f46")
    ax.text(0.735, 0.148, f"× {w_omp_s}\n(waga OMP)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#065f46")

    draw_box(
        ax, 0.50, 0.075, 0.44, 0.052,
        "Kalibracja progów decyzyjnych (indeks Youdena na foldzie 9)",
        thr_str,
        facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.4, title_size=8.2, body_size=7.1,
    )
    draw_arrow(ax, 0.50, 0.116, 0.50, 0.102, color="#16a34a", lw=1.5)

    draw_box(
        ax, 0.50, 0.018, 0.38, 0.040,
        "Klasyfikacja wieloetykietowa: wektor binarny [0/1]⁵ (NORM, MI, STTC, CD, HYP)",
        facecolor="#dcfce7", edgecolor="#15803d", lw=1.5, title_size=8.2,
    )
    draw_arrow(ax, 0.50, 0.048, 0.50, 0.039, color="#15803d", lw=1.5)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    plt.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Zapisano schemat architektury -> {OUT_PNG}")

if __name__ == "__main__":
    main()
