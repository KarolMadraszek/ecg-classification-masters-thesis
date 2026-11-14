import os
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from src.baseline_cnn import build_baseline_cnn
from src.transfer_models import build_transfer_model
from src.split_and_scale_mp import load_and_split_variant

DATASETS = [
    ("tensor_mp_25.h5", 25),
    ("tensor_mp_50.h5", 50),
    ("tensor_omp_25.h5", 25),
    ("tensor_omp_50.h5", 50),
]

ARCHITECTURES = ['baseline', 'resnet50v2', 'efficientnetb0', 'mobilenetv2', 'densenet121']

EPOCHS = 30
BATCH_SIZE = 64

def train_experiment():
    for tensor_file, n_atoms in DATASETS:
        variant_name = tensor_file.replace("tensor_", "").replace(".h5", "")
        print(f"\n{'=' * 50}")
        print(f"ROZPOCZYNANIE EKSPERYMENTU DLA WARIANTU: {variant_name.upper()} (liczba atomów: {n_atoms})")
        print(f"{'=' * 50}")

        (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_and_split_variant(tensor_file)
        input_shape = (12, n_atoms, 6)

        for arch in ARCHITECTURES:
            print(f"\n--- Trening modelu: {arch.upper()} na zbiorze {variant_name} ---")

            if arch == 'baseline':
                model = build_baseline_cnn(input_shape=input_shape, num_classes=5)
            else:
                model = build_transfer_model(model_name=arch, input_shape=input_shape, num_classes=5)

            model_dir = os.path.join("models", "mp_omp", variant_name)
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f"best_{arch}.keras")

            callbacks = [
                ModelCheckpoint(model_path, monitor='val_auc', mode='max', save_best_only=True, verbose=1),
                EarlyStopping(monitor='val_auc', mode='max', patience=5, restore_best_weights=True, verbose=1),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)
            ]

            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=callbacks,
                verbose=1
            )

            print(f"Ewaluacja najlepszego modelu {arch} na zbiorze testowym...")
            model.load_weights(model_path)
            test_loss, test_acc, test_auc = model.evaluate(X_test, y_test, verbose=0)
            print(
                f"Wyniki testowe [{arch} | {variant_name}] -> Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f} | AUC: {test_auc:.4f}")

if __name__ == "__main__":
    train_experiment()