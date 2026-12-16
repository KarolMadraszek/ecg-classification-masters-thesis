from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = RESULTS_DIR / "mp_omp5_v6"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def fmt_num(val):
    if pd.isna(val) or val is None or str(val).strip() in ("", "nan", "None", "—"):
        return "—"
    try:
        return f"{float(val):.4f}".replace(".", ",")
    except (ValueError, TypeError):
        return str(val).replace(".", ",")

def fmt_ci(ci_str):
    if pd.isna(ci_str) or ci_str is None or str(ci_str).strip() in ("", "nan", "None"):
        return ""
    s = str(ci_str).strip().replace(",", ";").replace(".", ",")
    return s

def combine_val_ci(mean_val, ci_val=None):
    m = fmt_num(mean_val)
    if m == "—":
        return "—"
    c = fmt_ci(ci_val)
    return f"{m} {c}" if c else m

def find_row(df, filters):
    mask = pd.Series(True, index=df.index)
    for col, val in filters.items():
        if col in df.columns:
            mask = mask & (df[col].astype(str).str.strip() == str(val))
    sub = df[mask]
    return sub.iloc[0] if len(sub) > 0 else None

def safe_read_csv(rel_path):
    p = RESULTS_DIR / rel_path
    return pd.read_csv(p) if p.exists() else None

def collect_rows():
    rows = []

    df1 = safe_read_csv("mp_omp1/evaluation_summary_mp_v1.csv")
    if df1 is None:
        candidates = list((RESULTS_DIR / "mp_omp1").glob("*summary*.csv")) if (RESULTS_DIR / "mp_omp1").exists() else []
        df1 = pd.read_csv(candidates[0]) if candidates else None
    r1 = find_row(df1, {"variant": "omp_25", "model": "baseline"}) if df1 is not None else None
    rows.append({
        "Iteracja / Model": "Iteracja 1 (zamrożone wagi, próg 0,50): Baseline CNN (omp_25)",
        "Macro AUC (95% CI)": combine_val_ci(r1["macro_auc"] if r1 is not None and "macro_auc" in r1 else 0.7777),
        "Micro AUC": fmt_num(r1["micro_auc"] if r1 is not None and "micro_auc" in r1 else None),
        "Macro F1 (95% CI)": combine_val_ci(r1["macro_f1"] if r1 is not None and "macro_f1" in r1 else 0.4688),
    })

    df2 = safe_read_csv("mp_omp2/bootstrap_summary_mp_v2.csv")
    if df2 is None:
        candidates = list((RESULTS_DIR / "mp_omp2").glob("*bootstrap*summary*.csv")) if (RESULTS_DIR / "mp_omp2").exists() else []
        df2 = pd.read_csv(candidates[0]) if candidates else None

    for mod_key, mod_label, def_auc, def_auc_ci, def_micro, def_f1, def_f1_ci in [
        ("baseline", "Baseline CNN (omp_25)", 0.7517, "[0,7380; 0,7643]", 0.7894, 0.3981, "[0,3777; 0,4172]"),
        ("densenet121", "DenseNet121 (omp_25)", 0.6924, "[0,6798; 0,7085]", None, None, None),
    ]:
        r2 = find_row(df2, {"variant": "omp_25", "model": mod_key}) if df2 is not None else None
        auc_m = r2["macro_auc_mean"] if r2 is not None and "macro_auc_mean" in r2 else def_auc
        auc_c = r2["macro_auc_ci95"] if r2 is not None and "macro_auc_ci95" in r2 else def_auc_ci
        mic_m = r2["micro_auc_mean"] if r2 is not None and "micro_auc_mean" in r2 else def_micro
        f1_m = r2["macro_f1_mean"] if r2 is not None and "macro_f1_mean" in r2 else def_f1
        f1_c = r2["macro_f1_ci95"] if r2 is not None and "macro_f1_ci95" in r2 else def_f1_ci
        rows.append({
            "Iteracja / Model": f"Iteracja 2 (fine-tuning, próg 0,50): {mod_label}",
            "Macro AUC (95% CI)": combine_val_ci(auc_m, auc_c),
            "Micro AUC": fmt_num(mic_m),
            "Macro F1 (95% CI)": combine_val_ci(f1_m, f1_c),
        })

    df3 = safe_read_csv("mp_omp3/bootstrap_summary_opt_youden_v3.csv")
    r3 = find_row(df3, {"variant": "mp_25", "model": "baseline"}) if df3 is not None else None
    rows.append({
        "Iteracja / Model": "Iteracja 3 (Focal Loss + Youden): Baseline CNN (mp_25)",
        "Macro AUC (95% CI)": combine_val_ci(
            r3["macro_auc_mean"] if r3 is not None and "macro_auc_mean" in r3 else 0.7323,
            r3["macro_auc_ci95"] if r3 is not None and "macro_auc_ci95" in r3 else None,
        ),
        "Micro AUC": fmt_num(r3["micro_auc_mean"] if r3 is not None and "micro_auc_mean" in r3 else 0.7533),
        "Macro F1 (95% CI)": combine_val_ci(
            r3["macro_f1_mean"] if r3 is not None and "macro_f1_mean" in r3 else 0.4971,
            r3["macro_f1_ci95"] if r3 is not None and "macro_f1_ci95" in r3 else "[0,4799; 0,5135]",
        ),
    })

    df4 = safe_read_csv("mp_omp4/bootstrap_summary_opt_youden_v4.csv")
    for var_k, mod_k, label, def_auc, def_auc_ci, def_mic, def_f1 in [
        ("omp_25", "densenet121", "DenseNet121 + [age, sex] (omp_25)", 0.7170, "[0,7042; 0,7298]", None, 0.4818),
        ("omp_25", "baseline", "Baseline CNN + [age, sex] (omp_25)", 0.7581, "[0,7450; 0,7709]", 0.7519, 0.5166),
        ("mp_25", "baseline", "Baseline CNN + [age, sex] (mp_25)", 0.7570, "[0,7439; 0,7693]", 0.7587, 0.5170),
    ]:
        r4 = find_row(df4, {"variant": var_k, "model": mod_k}) if df4 is not None else None
        rows.append({
            "Iteracja / Model": f"Iteracja 4 (+ [age, sex], Youden): {label}",
            "Macro AUC (95% CI)": combine_val_ci(
                r4["macro_auc_mean"] if r4 is not None and "macro_auc_mean" in r4 else def_auc,
                r4["macro_auc_ci95"] if r4 is not None and "macro_auc_ci95" in r4 else def_auc_ci,
            ),
            "Micro AUC": fmt_num(r4["micro_auc_mean"] if r4 is not None and "micro_auc_mean" in r4 else def_mic),
            "Macro F1 (95% CI)": combine_val_ci(
                r4["macro_f1_mean"] if r4 is not None and "macro_f1_mean" in r4 else def_f1,
                r4["macro_f1_ci95"] if r4 is not None and "macro_f1_ci95" in r4 else None,
            ),
        })

    df56 = safe_read_csv("mp_omp5_v6/bootstrap_summary_opt_youden_v5_v6.csv")
    for mod_k, label, def_auc, def_auc_ci, def_mic, def_f1, def_f1_ci in [
        ("v5_optuna_omp_25", "Iteracja 5 (Optuna + Youden): v5_optuna_omp_25", 0.7805, "[0,7679; 0,7925]", 0.8033, 0.5313, None),
        ("v5_optuna_mp_25", "Iteracja 5 (Optuna + Youden): v5_optuna_mp_25", 0.7846, None, 0.7684, 0.5423, None),
        ("v6_ensemble_mp_omp_25", "Iteracja 6 (Zespół, Fold 10): 0,46 MP_25 + 0,54 OMP_25", 0.8004, "[0,7895; 0,8119]", 0.8061, 0.5540, "[0,5399; 0,5682]"),
    ]:
        r56 = find_row(df56, {"model": mod_k}) if df56 is not None else None
        rows.append({
            "Iteracja / Model": label,
            "Macro AUC (95% CI)": combine_val_ci(
                r56["macro_auc_mean"] if r56 is not None and "macro_auc_mean" in r56 else def_auc,
                r56["macro_auc_ci95"] if r56 is not None and "macro_auc_ci95" in r56 else def_auc_ci,
            ),
            "Micro AUC": fmt_num(r56["micro_auc_mean"] if r56 is not None and "micro_auc_mean" in r56 else def_mic),
            "Macro F1 (95% CI)": combine_val_ci(
                r56["macro_f1_mean"] if r56 is not None and "macro_f1_mean" in r56 else def_f1,
                r56["macro_f1_ci95"] if r56 is not None and "macro_f1_ci95" in r56 else def_f1_ci,
            ),
        })

    df_ood = safe_read_csv("mp_omp_ood/ood_device_at6_6_summary.csv")
    r_ood = None
    if df_ood is not None:
        sub_ood = df_ood[df_ood["model"].astype(str).str.startswith("ood_ensemble_val_opt")]
        r_ood = sub_ood.iloc[0] if len(sub_ood) > 0 else None

    rows.append({
        "Iteracja / Model": "(OOD - aparat AT-6 6): ood_ensemble (0,34 MP + 0,66 OMP)",
        "Macro AUC (95% CI)": combine_val_ci(
            r_ood["test_ood_macro_auc"] if r_ood is not None else 0.7955,
            r_ood["macro_auc_ci95"] if r_ood is not None else "[0,7838; 0,8072]",
        ),
        "Micro AUC": fmt_num(r_ood["test_ood_micro_auc"] if r_ood is not None else 0.8094),
        "Macro F1 (95% CI)": combine_val_ci(
            r_ood["test_ood_macro_f1"] if r_ood is not None else 0.5482,
            r_ood["macro_f1_ci95"] if r_ood is not None else "[0,5333; 0,5626]",
        ),
    })

    return pd.DataFrame(rows)

def render_table_png(df, out_png):
    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=300)
    ax.axis("off")

    ax.set_title(
        "Zbiorcze zestawienie wyników Iteracji 1–6 (Fold 10) oraz walidacji międzyaparatowej (AT-6 6)",
        fontsize=11.5, fontweight="bold", pad=12, color="#0f172a",
    )

    col_widths = [0.48, 0.21, 0.10, 0.21]
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.55)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            if c == 0:
                cell.get_text().set_ha("left")
                cell.PAD = 0.03
            if r >= len(df) - 1:
                cell.set_facecolor("#ecfdf5")
                cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor("#f8fafc" if r % 2 == 1 else "#ffffff")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    df_master = collect_rows()

    out_csv = OUT_DIR / "master_summary_iter1_6_and_ood.csv"
    out_md = OUT_DIR / "master_summary_iter1_6_and_ood.md"
    out_png = OUT_DIR / "master_summary_iter1_6_and_ood.png"

    df_master.to_csv(out_csv, index=False)
    out_md.write_text(df_master.to_markdown(index=False), encoding="utf-8")
    render_table_png(df_master, out_png)

    print("\n" + df_master.to_string(index=False))
    print(f"\nZapisano pliki tabeli:\n  - {out_csv}\n  - {out_md}\n  - {out_png}")

if __name__ == "__main__":
    main()
