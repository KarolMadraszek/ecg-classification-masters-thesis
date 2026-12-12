from pathlib import Path
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import inspect
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping,
    CSVLogger
)

from src.baseline_cnn import build_baseline_cnn
from src.transfer_models import build_transfer_model
from src.split_and_scale_mp import load_and_split_variant

BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-4
PATIENCE = 7
FINE_TUNE_LAYERS = 50
base_dir = Path(__file__).resolve().parent.parent

DATASETS = [
    ("tensor_mp_25.h5", "mp_25"),
    ("tensor_mp_50.h5", "mp_50"),
    ("tensor_omp_25.h5", "omp_25"),
    ("tensor_omp_50.h5", "omp_50"),
]

ARCHITECTURES = [
    'baseline',
    'resnet50v2',
    'efficientnetb0',
    'mobilenetv2',
    'densenet121'
]

def unfreeze_backbone(model, num_layers_to_unfreeze=50):
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            layer.trainable = True
            total_layers = len(layer.layers)
            freeze_until = max(0, total_layers - num_layers_to_unfreeze)

            for i, sublayer in enumerate(layer.layers):
                if i < freeze_until or isinstance(sublayer, tf.keras.layers.BatchNormalization):
                    sublayer.trainable = False
                else:
                    sublayer.trainable = True

            print(f"Odblokowano ostatnie {total_layers - freeze_until}/{total_layers} warstw w {layer.name} (bez BatchNorm).")
            break

def train_all_models():
    for tensor_file, variant_name in DATASETS:
        print(f"\n{'='*65}\nTRENING (ITERACJA 2 - FINE-TUNING) | WARIANT: {variant_name.upper()}\n{'='*65}")

        (X_train, y_train), (X_val, y_val), _ = load_and_split_variant(tensor_file)

        input_shape = X_train.shape[1:]
        num_classes = y_train.shape[1]

        model_dir = base_dir / 'models' / 'mp_omp' / variant_name
        os.makedirs(model_dir, exist_ok=True)

        for arch in ARCHITECTURES:
            print(f"\n--- Model: {arch.upper()} ({variant_name.upper()}) ---")

            model_path = model_dir / f"best_{arch}_v2.keras"
            history_path = model_dir / f"history_{arch}_v2.csv"

            tf.keras.backend.clear_session()

            if arch == 'baseline':
                model = build_baseline_cnn(input_shape=input_shape, num_classes=num_classes)
            else:
                sig = inspect.signature(build_transfer_model)
                if 'fine_tune_at' in sig.parameters:
                    model = build_transfer_model(
                        architecture=arch,
                        input_shape=input_shape,
                        num_classes=num_classes,
                        fine_tune_at=FINE_TUNE_LAYERS
                    )
                else:
                    model = build_transfer_model(
                        architecture=arch,
                        input_shape=input_shape,
                        num_classes=num_classes
                    )
                    unfreeze_backbone(model, num_layers_to_unfreeze=FINE_TUNE_LAYERS)

            optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
            model.compile(
                optimizer=optimizer,
                loss='binary_crossentropy',
                metrics=[
                    tf.keras.metrics.BinaryAccuracy(name='accuracy'),
                    tf.keras.metrics.AUC(name='auc', multi_label=True)
                ]
            )

            callbacks = [
                ModelCheckpoint(
                    filepath=model_path,
                    monitor='val_auc',
                    mode='max',
                    save_best_only=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6,
                    verbose=1
                ),
                EarlyStopping(
                    monitor='val_loss',
                    patience=PATIENCE,
                    restore_best_weights=True,
                    verbose=1
                ),
                CSVLogger(
                    filename=history_path,
                    separator=',',
                    append=False
                )
            ]

            model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                batch_size=BATCH_SIZE,
                epochs=EPOCHS,
                callbacks=callbacks,
                verbose=1
            )

            print(f"Zapisano model: {model_path}")
            print(f"Zapisano historię uczenia: {history_path}")

if __name__ == "__main__":
    train_all_models()