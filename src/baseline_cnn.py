import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

def build_baseline_cnn(input_shape=(12, 25, 6), num_classes=5):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, kernel_size=(3, 3), padding='same', activation='relu')(inputs)
    x = layers.MaxPooling2D(pool_size=(1, 2))(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(64, kernel_size=(3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(128, kernel_size=(3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.BatchNormalization()(x)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='sigmoid')(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Baseline_Tensor_CNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name='accuracy'),
            tf.keras.metrics.AUC(multi_label=True, name='auc')
        ]
    )

    return model

if __name__ == '__main__':
    model = build_baseline_cnn(input_shape=(12, 25, 6))
    model.summary()

    print("\nTest przepływu danych dla tensora (12, 25, 6):")
    dummy_batch = np.random.randn(2, 12, 25, 6).astype(np.float32)
    preds = model.predict(dummy_batch, verbose=0)
    print(f"Wymiary predykcji: {preds.shape} (oczekiwane: (2, 5))")