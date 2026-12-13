import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

from src.split_and_scale_multimodal import load_and_split_multimodal_variant

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_ROOT = BASE_DIR / "models" / "mp_omp5"
RESULTS_ROOT = BASE_DIR / "results" / "mp_omp5"
MODELS_ROOT.mkdir(parents=True, exist_ok=True)
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_mp_25.h5", "mp_25"),
]

CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
N_TRIALS = 25
MAX_EPOCHS = 35
PATIENCE = 6
RANDOM_SEED = 42

def make_multilabel_focal_loss(alpha_per_class, gamma=2.0):
    alpha_tensor = tf.constant(alpha_per_class, dtype=tf.float32)

    def focal_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)

        bce = -(y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        alpha_t = y_true * alpha_tensor + (1.0 - y_true) * (1.0 - alpha_tensor)

        modulating_factor = tf.pow(1.0 - p_t, gamma)
        loss = alpha_t * modulating_factor * bce
        return tf.reduce_mean(loss, axis=-1)

    return focal_loss

def compute_class_alphas(y_train):
    prevalence = np.mean(y_train, axis=0)
    alphas = np.clip(1.0 - prevalence, 0.25, 0.90)
    return alphas.astype(np.float32)

def build_tunable_multimodal_baseline(
    input_shape,
    meta_shape,
    num_classes,
    base_filters,
    kernel_width,
    meta_units,
    fusion_units,
    dropout_rate,
):
    sig_input = layers.Input(shape=input_shape, name="signal_input")
    meta_input = layers.Input(shape=meta_shape, name="meta_input")

    x = layers.Conv2D(base_filters, kernel_size=(3, kernel_width), padding="same", activation="relu", name="conv1")(sig_input)
    x = layers.MaxPooling2D(pool_size=(1, 2), name="pool1")(x)
    x = layers.BatchNormalization(name="bn1")(x)

    x = layers.Conv2D(base_filters * 2, kernel_size=(3, kernel_width), padding="same", activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)
    x = layers.BatchNormalization(name="bn2")(x)

    x = layers.Conv2D(base_filters * 4, kernel_size=(3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)
    x = layers.BatchNormalization(name="bn3")(x)

    x = layers.GlobalAveragePooling2D(name="signal_gap")(x)

    m = layers.Dense(meta_units, activation="relu", name="meta_dense_1")(meta_input)
    m = layers.BatchNormalization(name="meta_bn")(m)
    m = layers.Dropout(0.2, name="meta_dropout")(m)
    m = layers.Dense(meta_units, activation="relu", name="meta_dense_2")(m)

    fused = layers.Concatenate(name="fusion_concat")([x, m])
    fused = layers.Dense(fusion_units, activation="relu", name="fusion_dense")(fused)
    fused = layers.Dropout(dropout_rate, name="fusion_dropout")(fused)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="classifier")(fused)

    return models.Model(inputs=[sig_input, meta_input], outputs=outputs, name="Tuned_Multimodal_Baseline")


class OptunaEpochReporter(tf.keras.callbacks.Callback):
    def __init__(self, trial):
        super().__init__()
        self.trial = trial
        self.best_val_auc = -1.0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        val_auc = float(logs.get("val_auc", 0.0))
        if val_auc > self.best_val_auc:
            self.best_val_auc = val_auc
            self.best_weights = self.model.get_weights()

        self.trial.report(val_auc, step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


def save_optuna_plots(study, variant_name, out_dir):
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        nums = [t.number + 1 for t in completed]
        vals = [t.value for t in completed]
        best_so_far = np.maximum.accumulate(vals)

        fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=200)
        ax.scatter(nums, vals, color="#1f77b4", alpha=0.75, label="Wynik próby (val_auc)")
        ax.plot(nums, best_so_far, color="#d62728", linewidth=2.2, label="Najlepsze val_auc dotychczas")
        ax.set_title(
            f"Optymalizacja bayesowska (Optuna) — Multimodal Baseline ({variant_name.upper()})",
            fontsize=11.5, fontweight="bold"
        )
        ax.set_xlabel("Numer próby (Trial)")
        ax.set_ylabel("Walidacyjne Macro AUC (fold 9)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"optuna_history_{variant_name}_v5.png", dpi=200)
        plt.close(fig)

    if len(completed) >= 5:
        try:
            importances = optuna.importance.get_param_importances(study)
            names = list(importances.keys())[::-1]
            scores = [importances[k] for k in names]

            fig, ax = plt.subplots(figsize=(9.0, 4.4), dpi=200)
            bars = ax.barh(names, scores, color="#2ca02c", alpha=0.9)
            for bar, sc in zip(bars, scores):
                ax.text(sc + 0.01, bar.get_y() + bar.get_height() / 2, f"{sc:.3f}", va="center", fontsize=9, fontweight="bold")
            ax.set_xlim(0, max(scores) * 1.18)
            ax.set_title(
                f"Ważność hiperparametrów (fANOVA) — Multimodal Baseline ({variant_name.upper()})",
                fontsize=11.5, fontweight="bold"
            )
            ax.set_xlabel("Względna ważność dla val_auc")
            ax.grid(axis="x", linestyle=":", alpha=0.6)
            plt.tight_layout()
            plt.savefig(out_dir / f"optuna_param_importances_{variant_name}_v5.png", dpi=200)
            plt.close(fig)
        except Exception as e:
            print(f"[INFO] Nie udało się wygenerować wykresu ważności dla {variant_name}: {e}")


def tune_variant(tensor_file, variant_name):
    print(f"\n{'='*78}\nOPTYMALIZACJA BAYESOWSKA (OPTUNA — ITERACJA 5) | WARIANT: {variant_name.upper()}\n{'='*78}")

    ((X_train, X_meta_train), y_train), ((X_val, X_meta_val), y_val), _ = (
        load_and_split_multimodal_variant(tensor_file)
    )

    input_shape = X_train.shape[1:]
    meta_shape = X_meta_train.shape[1:]
    num_classes = y_train.shape[1]
    class_alphas = compute_class_alphas(y_train)

    model_out_dir = MODELS_ROOT / variant_name
    model_out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_out_dir / "best_baseline_optuna_v5.keras"

    state = {"global_best_val_auc": -1.0}

    def objective(trial):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_SEED + trial.number)

        base_filters = trial.suggest_categorical("base_filters", [24, 32, 48, 64])
        kernel_width = trial.suggest_categorical("kernel_width", [3, 5])
        meta_units = trial.suggest_categorical("meta_units", [16, 32])
        fusion_units = trial.suggest_categorical("fusion_units", [64, 128, 192])
        dropout_rate = trial.suggest_float("dropout_rate", 0.25, 0.55, step=0.05)
        learning_rate = trial.suggest_float("learning_rate", 5e-5, 5e-4, log=True)
        focal_gamma = trial.suggest_categorical("focal_gamma", [1.5, 2.0, 2.5])
        batch_size = trial.suggest_categorical("batch_size", [32, 64])

        model = build_tunable_multimodal_baseline(
            input_shape=input_shape,
            meta_shape=meta_shape,
            num_classes=num_classes,
            base_filters=base_filters,
            kernel_width=kernel_width,
            meta_units=meta_units,
            fusion_units=fusion_units,
            dropout_rate=dropout_rate,
        )

        loss_fn = make_multilabel_focal_loss(class_alphas, gamma=focal_gamma)
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)

        model.compile(
            optimizer=optimizer,
            loss=loss_fn,
            metrics=[
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.AUC(name="auc", multi_label=True),
            ],
        )

        reporter = OptunaEpochReporter(trial)
        callbacks = [
            reporter,
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=0),
            EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=False, verbose=0),
        ]

        model.fit(
            [X_train, X_meta_train], y_train,
            validation_data=([X_val, X_meta_val], y_val),
            batch_size=batch_size,
            epochs=MAX_EPOCHS,
            callbacks=callbacks,
            verbose=0,
        )

        best_val_auc = reporter.best_val_auc
        if best_val_auc > state["global_best_val_auc"] and reporter.best_weights is not None:
            state["global_best_val_auc"] = best_val_auc
            model.set_weights(reporter.best_weights)
            model.save(str(best_model_path))
            print(
                f"  [NOWY REKORD val_auc={best_val_auc:.4f}] Próba #{trial.number + 1} | "
                f"params={trial.params}"
            )

        return best_val_auc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=6),
        study_name=f"multimodal_baseline_{variant_name}",
    )

    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    df_trials = study.trials_dataframe()
    df_trials.to_csv(RESULTS_ROOT / f"optuna_trials_{variant_name}_v5.csv", index=False)

    best_info = {
        "variant": variant_name,
        "best_trial_number": int(study.best_trial.number + 1),
        "best_val_auc": round(float(study.best_value), 4),
        "best_params": study.best_params,
        "n_trials_total": len(study.trials),
        "n_trials_completed": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
        "n_trials_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
    }

    with open(RESULTS_ROOT / f"optuna_best_params_{variant_name}_v5.json", "w", encoding="utf-8") as f:
        json.dump(best_info, f, indent=2)

    save_optuna_plots(study, variant_name, RESULTS_ROOT)

    print(f"\n--- Podsumowanie Optuny ({variant_name.upper()}) ---")
    print(f"Najlepsze val_auc (fold 9): {best_info['best_val_auc']:.4f} (próba #{best_info['best_trial_number']})")
    print(f"Najlepsze hiperparametry:   {best_info['best_params']}")
    print(f"Zapisano model:             {best_model_path}")

def main():
    for tensor_file, variant_name in DATASETS:
        tune_variant(tensor_file, variant_name)

if __name__ == "__main__":
    main()
