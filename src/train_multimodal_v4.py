from pathlib import Path
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping,
    CSVLogger
)

from src.multimodal_models import (
    build_multimodal_baseline,
    build_multimodal_densenet121
)
from src.split_and_scale_multimodal import load_and_split_multimodal_variant

BATCH_SIZE = 64
EPOCHS = 40
PATIENCE = 8
FINE_TUNE_LAYERS = 50
FOCAL_GAMMA = 2.0
CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]

base_dir = Path(__file__).resolve().parent.parent

DATASETS = [
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_mp_25.h5", "mp_25"),
]

ARCHITECTURES = [
    "baseline",
    "densenet121",
]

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

def train_all_multimodal():
    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*70}\nTRENING (ITERACJA 4 — FUZJA MULTIMODALNA) | WARIANT: {variant_name.upper()}\n{'='*70}")

        ((X_train, X_meta_train), y_train), ((X_val, X_meta_val), y_val), _ = (
            load_and_split_multimodal_variant(tensor_file)
        )

        input_shape = X_train.shape[1:]
        meta_shape = X_meta_train.shape[1:]
        num_classes = y_train.shape[1]

        class_alphas = compute_class_alphas(y_train)
        alpha_map = {cls: round(float(a), 4) for cls, a in zip(CLASS_NAMES, class_alphas)}
        print(f"Wyliczone wagi alpha {CLASS_NAMES}: {alpha_map}")

        model_dir = base_dir / "models" / "mp_omp4" / variant_name
        os.makedirs(model_dir, exist_ok=True)

        for arch in ARCHITECTURES:
            print(f"\n--- Model multimodalny: {arch.upper()} + [age, sex] ({variant_name.upper()}) ---")

            model_path = str(model_dir / f"best_{arch}_v4.keras")
            history_path = str(model_dir / f"history_{arch}_v4.csv")

            tf.keras.backend.clear_session()

            if arch == "baseline":
                model = build_multimodal_baseline(
                    input_shape=input_shape,
                    meta_shape=meta_shape,
                    num_classes=num_classes
                )
                lr = 1e-4
            elif arch == "densenet121":
                model = build_multimodal_densenet121(
                    input_shape=input_shape,
                    meta_shape=meta_shape,
                    num_classes=num_classes,
                    fine_tune_layers=FINE_TUNE_LAYERS
                )
                lr = 5e-5
            else:
                raise ValueError(f"Nieobsługiwana architektura: {arch}")

            loss_fn = make_multilabel_focal_loss(class_alphas, gamma=FOCAL_GAMMA)
            optimizer = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)

            model.compile(
                optimizer=optimizer,
                loss=loss_fn,
                metrics=[
                    tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                    tf.keras.metrics.AUC(name="auc", multi_label=True)
                ]
            )

            callbacks = [
                ModelCheckpoint(
                    filepath=model_path,
                    monitor="val_auc",
                    mode="max",
                    save_best_only=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6,
                    verbose=1
                ),
                EarlyStopping(
                    monitor="val_loss",
                    patience=PATIENCE,
                    restore_best_weights=True,
                    verbose=1
                ),
                CSVLogger(
                    filename=history_path,
                    separator=",",
                    append=False
                )
            ]

            model.fit(
                [X_train, X_meta_train], y_train,
                validation_data=([X_val, X_meta_val], y_val),
                batch_size=BATCH_SIZE,
                epochs=EPOCHS,
                callbacks=callbacks,
                verbose=1
            )

            print(f"Zapisano model: {model_path}")
            print(f"Zapisano historię uczenia: {history_path}")

if __name__ == "__main__":
    train_all_multimodal()
