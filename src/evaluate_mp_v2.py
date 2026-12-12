import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from pathlib import Path
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)

from src.split_and_scale_mp import load_and_split_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp2"
RESULTS_DIR = BASE_DIR / "results" / "mp_omp2"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("tensor_mp_25.h5", "mp_25"),
    ("tensor_mp_50.h5", "mp_50"),
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_omp_50.h5", "omp_50"),
]

ARCHITECTURES = [
    "baseline",
    "resnet50v2",
    "efficientnetb0",
    "mobilenetv2",
    "densenet121"
]

CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]
THRESHOLD = 0.5
BATCH_SIZE = 64

def evaluate_all_models():
    summary_rows = []

    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*65}\nEWALUACJA (ITERACJA 2) | WARIANT: {variant_name.upper()}\n{'='*65}")

        _, _, (X_test, y_test) = load_and_split_variant(tensor_file)
        model_dir = MODELS_ROOT / variant_name

        for arch in ARCHITECTURES:
            model_path = model_dir / f"best_{arch}_v2.keras"
            if not model_path.exists():
                print(f"[POMINIĘTO] Brak pliku modelu: {model_path}")
                continue

            print(f"\n--- Ewaluacja: {arch.upper()} ({variant_name.upper()}) ---")
            tf.keras.backend.clear_session()

            model = tf.keras.models.load_model(str(model_path), compile=False)
            y_pred_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
            y_pred_bin = (y_pred_prob >= THRESHOLD).astype(int)

            macro_auc = roc_auc_score(y_test, y_pred_prob, average="macro")
            micro_auc = roc_auc_score(y_test, y_pred_prob, average="micro")
            macro_f1 = f1_score(y_test, y_pred_bin, average="macro", zero_division=0)
            micro_f1 = f1_score(y_test, y_pred_bin, average="micro", zero_division=0)
            macro_prec = precision_score(y_test, y_pred_bin, average="macro", zero_division=0)
            macro_rec = recall_score(y_test, y_pred_bin, average="macro", zero_division=0)
            exact_acc = accuracy_score(y_test, y_pred_bin)

            per_class_auc = roc_auc_score(y_test, y_pred_prob, average=None)

            row = {
                "variant": variant_name,
                "architecture": arch,
                "macro_auc": round(float(macro_auc), 4),
                "micro_auc": round(float(micro_auc), 4),
                "macro_f1": round(float(macro_f1), 4),
                "micro_f1": round(float(micro_f1), 4),
                "macro_precision": round(float(macro_prec), 4),
                "macro_recall": round(float(macro_rec), 4),
                "exact_match_acc": round(float(exact_acc), 4),
            }

            for idx, cls_name in enumerate(CLASS_NAMES):
                if idx < len(per_class_auc):
                    row[f"auc_{cls_name}"] = round(float(per_class_auc[idx]), 4)

            summary_rows.append(row)
            print(
                f"Macro AUC: {row['macro_auc']:.4f} | "
                f"Macro F1: {row['macro_f1']:.4f} | "
                f"Exact Acc: {row['exact_match_acc']:.4f}"
            )

    if not summary_rows:
        print("\nNie znaleziono żadnych modeli do ewaluacji. Sprawdź ścieżkę MODELS_ROOT.")
        return

    df_results = pd.DataFrame(summary_rows)
    df_results = df_results.sort_values(by=["variant", "macro_auc"], ascending=[True, False])

    csv_path = RESULTS_DIR / "evaluation_summary_v2.csv"
    df_results.to_csv(csv_path, index=False)

    print(f"\n{'='*65}\nPODSUMOWANIE WYNIKÓW (ZAPISANO W: {csv_path})\n{'='*65}")
    print(df_results.to_string(index=False))

if __name__ == "__main__":
    evaluate_all_models()