import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.inference_engine import (
    CLASS_NAMES,
    CLASS_DESCRIPTIONS,
    LEAD_NAMES,
    FEATURE_COLS,
    load_ensemble_config,
    load_models,
    load_fold10_bundle,
    scale_age_value,
    predict_ensemble_single,
    compute_gradcam_2d,
)

st.set_page_config(
    page_title="CDSS EKG — Demonstrator MP/OMP (Zespół v6)",
    layout="wide",
)

@st.cache_resource(show_spinner="Ładowanie zamrożonych modeli MP_25 i OMP_25...")
def get_cached_models_and_cfg():
    model_mp, model_omp = load_models()
    cfg = load_ensemble_config()
    return model_mp, model_omp, cfg

@st.cache_data(show_spinner="Ładowanie zbioru testowego Fold 10 (N = 2158)...")
def get_cached_fold10():
    return load_fold10_bundle()

def plot_probabilities_bar(prob_ens, prob_mp, prob_omp, thr_vec):
    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=160)
    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    ax.bar(x - width, prob_mp, width, label="MP_25", color="#93c5fd")
    ax.bar(x, prob_omp, width, label="OMP_25", color="#60a5fa")
    bars_ens = ax.bar(x + width, prob_ens, width, label="Zespół v6 (0,46 MP + 0,54 OMP)", color="#1d4ed8")

    for i, t in enumerate(thr_vec):
        ax.hlines(
            t, i - 0.40, i + 0.40,
            colors="#dc2626", linestyles="--", linewidth=1.8,
            label="Próg Youdena (fold 9)" if i == 0 else None,
        )

    for i, (bar, val) in enumerate(zip(bars_ens, prob_ens)):
        y_text = max(float(val), float(thr_vec[i])) + 0.025
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_text,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Prawdopodobieństwo klasy")
    ax.set_title(
        "Porównanie predykcji modeli składowych i zespołu v6 względem progów Youdena",
        fontsize=11.0,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    plt.tight_layout()
    return fig

def plot_gradcam_comparison(x_mp, x_omp, hm_mp, hm_omp, feat_idx, class_name, prob_mp, prob_omp):
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.2), dpi=160)
    feat_name = FEATURE_COLS[feat_idx]
    ticks_x = [0, 4, 9, 14, 19, 24]
    labels_x = ["1", "5", "10", "15", "20", "25"]

    rows_data = [
        ("MP_25", x_mp[:, :, feat_idx], hm_mp, prob_mp),
        ("OMP_25", x_omp[:, :, feat_idx], hm_omp, prob_omp),
    ]

    for row_i, (tag, feat_map, hm, prob) in enumerate(rows_data):
        ax_l, ax_r = axes[row_i, 0], axes[row_i, 1]

        im_l = ax_l.imshow(feat_map, aspect="auto", cmap="viridis")
        ax_l.set_title(f"{tag} — Cecha wejściowa: {feat_name} (Z-score)", fontsize=10, fontweight="bold")
        ax_l.set_yticks(range(12))
        ax_l.set_yticklabels(LEAD_NAMES, fontsize=8.5)
        ax_l.set_xticks(ticks_x)
        ax_l.set_xticklabels(labels_x, fontsize=8.5)
        if row_i == 1:
            ax_l.set_xlabel("Indeks atomu (posortowane wg czasu wystąpienia: 1–25)")
        plt.colorbar(im_l, ax=ax_l, fraction=0.046, pad=0.03)

        im_r = ax_r.imshow(hm, aspect="auto", cmap="jet", vmin=0.0, vmax=1.0)
        ax_r.set_title(f"{tag} — Mapa Grad-CAM dla klasy {class_name} (p = {prob:.3f})", fontsize=10, fontweight="bold")
        ax_r.set_yticks(range(12))
        ax_r.set_yticklabels(LEAD_NAMES, fontsize=8.5)
        ax_r.set_xticks(ticks_x)
        ax_r.set_xticklabels(labels_x, fontsize=8.5)
        if row_i == 1:
            ax_r.set_xlabel("Indeks atomu (1–25)")
        plt.colorbar(im_r, ax=ax_r, fraction=0.046, pad=0.03)

    plt.tight_layout()
    return fig

def main():
    st.title("Demonstrator CDSS: Klasyfikacja 12-odprowadzeniowego EKG (MP/OMP)")
    st.caption(
        "Prototyp badawczy pracy magisterskiej | Finalny zespół multimodalny: "
        "0,46 MP_25 + 0,54 OMP_25 | Tryb wspomagania decyzji (Human-in-the-Loop)"
    )

    model_mp, model_omp, cfg = get_cached_models_and_cfg()
    bundle = get_cached_fold10()

    meta_df = bundle["meta_df"]
    y_test = bundle["y_test"]
    ecg_ids = bundle["ecg_ids"]
    age_stats = bundle["age_stats"]

    st.sidebar.header("1. Wybór badania z Foldu 10")
    filter_cls = st.sidebar.selectbox(
        "Filtruj wg rzeczywistej klasy diagnostycznej:",
        ["Wszystkie (N = 2158)"] + CLASS_NAMES,
    )

    if filter_cls == "Wszystkie (N = 2158)":
        valid_indices = np.arange(len(ecg_ids))
    else:
        c_idx = CLASS_NAMES.index(filter_cls)
        valid_indices = np.where(y_test[:, c_idx] == 1)[0]

    options_labels = {}
    for idx in valid_indices:
        gt_list = [CLASS_NAMES[j] for j in range(5) if y_test[idx, j] == 1]
        age_v = meta_df.loc[idx, "age_clean"]
        age_txt = f"{int(age_v)} l." if not pd.isna(age_v) else "brak wieku"
        sex_txt = "M" if meta_df.loc[idx, "sex"] == 0 else "K"
        options_labels[idx] = f"{ecg_ids[idx]} | {sex_txt}, {age_txt} | GT: {', '.join(gt_list)}"

    selected_idx = st.sidebar.selectbox(
        f"Wybierz rekord EKG (pasujących: {len(valid_indices)}):",
        options=list(options_labels.keys()),
        format_func=lambda i: options_labels[i],
    )

    orig_age = meta_df.loc[selected_idx, "age_clean"]
    orig_age_int = int(round(orig_age)) if not pd.isna(orig_age) else int(round(age_stats["median"]))
    orig_sex = int(meta_df.loc[selected_idx, "sex"]) if not pd.isna(meta_df.loc[selected_idx, "sex"]) else 0

    st.sidebar.divider()
    st.sidebar.header("2. Symulator kliniczny (What-If)")
    use_custom_meta = st.sidebar.checkbox(
        "Nadpisz wiek i płeć pacjenta (test wrażliwości)", value=False
    )

    if use_custom_meta:
        sim_age = st.sidebar.slider("Wiek pacjenta [lata]", min_value=18, max_value=95, value=orig_age_int)
        sim_sex_label = st.sidebar.radio(
            "Płeć", options=["Mężczyzna (0)", "Kobieta (1)"], index=orig_sex
        )
        sim_sex = 0.0 if "0" in sim_sex_label else 1.0
        meta_vec = np.array(
            [scale_age_value(sim_age, age_stats["median"], age_stats["mean"], age_stats["std"]), sim_sex],
            dtype=np.float32,
        )
        st.sidebar.info(f"Oryginalne dane: {orig_age_int} l., {'M' if orig_sex == 0 else 'K'}")
    else:
        sim_age = orig_age_int
        sim_sex = float(orig_sex)
        meta_vec = bundle["M_test"][selected_idx]

    st.sidebar.divider()
    st.sidebar.header("3. Ustawienia wyjaśnialności (XAI)")
    gradcam_cls = st.sidebar.selectbox("Klasa docelowa dla mapy Grad-CAM:", CLASS_NAMES, index=1)
    feat_name = st.sidebar.selectbox("Wyświetlany kanał tensora (lewy panel):", FEATURE_COLS, index=3)

    x_mp = bundle["X_mp"][selected_idx]
    x_omp = bundle["X_omp"][selected_idx]
    res = predict_ensemble_single(
        model_mp, model_omp, x_mp, x_omp, meta_vec, cfg["w_mp"], cfg["w_omp"]
    )

    prob_ens = res["prob_ens"]
    thr_vec = cfg["thresholds_vec"]
    pred_bin = (prob_ens >= thr_vec).astype(int)
    gt_bin = y_test[selected_idx]

    gt_names = [CLASS_NAMES[i] for i in range(5) if gt_bin[i] == 1]
    pred_names = [CLASS_NAMES[i] for i in range(5) if pred_bin[i] == 1]
    pathology_preds = [c for c in pred_names if c != "NORM"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Identyfikator EKG", str(ecg_ids[selected_idx]))
    c2.metric("Profil pacjenta (aktywny)", f"{sim_age} lat | {'M (0)' if sim_sex == 0 else 'K (1)'}")
    c3.metric("Rozpoznanie rzeczywiste (GT)", ", ".join(gt_names) if gt_names else "Brak")
    c4.metric("Czas inferencji zespołu", f"{res['inference_ms']:.1f} ms")

    acute_flags = [c for c in ("MI", "STTC") if c in pathology_preds]
    if acute_flags:
        st.error(
            f"**PRIORYTET TRIAŻU (WYSOKIE RYZYKO):** Wykryto prawdopodobieństwo przekraczające próg Youdena dla klas ostrych: "
            f"**{', '.join(acute_flags)}**. Zalecana pilna weryfikacja kardiologiczna."
        )
    elif pathology_preds:
        st.warning(
            f"**WYKRYTO ODCHYLENIA:** {', '.join(pathology_preds)}. "
            "Zalecana ocena lekarza opisującego."
        )
    elif pred_bin[0] == 1:
        st.success("**WSTĘPNA KLASYFIKACJA: NORM** — Brak wykrytych patologii powyżej progów decyzyjnych.")
    else:
        st.info("**WYNIK NIEJEDNOZNACZNY:** Żadna z klas nie przekroczyła progu decyzyjnego Youdena. Zalecana ocena lekarza.")

    st.subheader("Wyniki klasyfikacji wieloetykietowej")

    rows_tbl = []
    for i, cls in enumerate(CLASS_NAMES):
        rows_tbl.append({
            "Klasa": cls,
            "Opis kliniczny": CLASS_DESCRIPTIONS[cls],
            "MP_25": round(float(res["prob_mp"][i]), 4),
            "OMP_25": round(float(res["prob_omp"][i]), 4),
            "Zespół v6": round(float(prob_ens[i]), 4),
            "Próg Youdena": round(float(thr_vec[i]), 4),
            "Decyzja": "POZYTYWNA" if pred_bin[i] == 1 else "Negatywna",
            "Prawda (GT)": "TAK" if gt_bin[i] == 1 else "Nie",
        })

    st.dataframe(pd.DataFrame(rows_tbl), width="stretch", hide_index=True)

    fig_bar = plot_probabilities_bar(prob_ens, res["prob_mp"], res["prob_omp"], thr_vec)
    st.pyplot(fig_bar)
    plt.close(fig_bar)

    st.subheader(f"Wyjaśnialność decyzji (Grad-CAM) — klasa docelowa: {gradcam_cls}")
    cls_idx = CLASS_NAMES.index(gradcam_cls)
    feat_idx = FEATURE_COLS.index(feat_name)

    hm_mp = compute_gradcam_2d(model_mp, x_mp, meta_vec, cls_idx)
    hm_omp = compute_gradcam_2d(model_omp, x_omp, meta_vec, cls_idx)

    fig_gc = plot_gradcam_comparison(
        x_mp, x_omp, hm_mp, hm_omp, feat_idx, gradcam_cls,
        float(res["prob_mp"][cls_idx]), float(res["prob_omp"][cls_idx]),
    )
    st.pyplot(fig_gc)
    plt.close(fig_gc)

    st.info(
        "**Zastrzeżenie metodologiczne:** Aplikacja stanowi akademicki prototyp badawczy (Proof of Concept) "
        "do prezentacji wyników pracy magisterskiej i nie jest certyfikowanym wyrobem medycznym. "
        "Mapy Grad-CAM należy interpretować na poziomie stref odprowadzeń i pasm atomów (rozdzielczość bazowa warstwy `bn3`: 3×3)."
    )

if __name__ == "__main__":
    main()
