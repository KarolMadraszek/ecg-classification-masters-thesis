import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121


def _build_meta_branch(meta_input):
    m = layers.Dense(16, activation="relu", name="meta_dense_1")(meta_input)
    m = layers.BatchNormalization(name="meta_bn")(m)
    m = layers.Dropout(0.2, name="meta_dropout")(m)
    m = layers.Dense(16, activation="relu", name="meta_dense_2")(m)
    return m


def build_multimodal_baseline(input_shape=(12, 25, 6), meta_shape=(2,), num_classes=5):
    sig_input = layers.Input(shape=input_shape, name="signal_input")
    meta_input = layers.Input(shape=meta_shape, name="meta_input")

    x = layers.Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu", name="conv1")(sig_input)
    x = layers.MaxPooling2D(pool_size=(1, 2), name="pool1")(x)
    x = layers.BatchNormalization(name="bn1")(x)

    x = layers.Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)
    x = layers.BatchNormalization(name="bn2")(x)

    x = layers.Conv2D(128, kernel_size=(3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)
    x = layers.BatchNormalization(name="bn3")(x)

    x = layers.GlobalAveragePooling2D(name="signal_gap")(x)

    m = _build_meta_branch(meta_input)

    fused = layers.Concatenate(name="fusion_concat")([x, m])
    fused = layers.Dense(128, activation="relu", name="fusion_dense")(fused)
    fused = layers.Dropout(0.5, name="fusion_dropout")(fused)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="classifier")(fused)

    return models.Model(
        inputs=[sig_input, meta_input],
        outputs=outputs,
        name="Multimodal_Baseline_CNN"
    )


def build_multimodal_densenet121(
    input_shape=(12, 25, 6),
    meta_shape=(2,),
    num_classes=5,
    fine_tune_layers=50
):
    sig_input = layers.Input(shape=input_shape, name="signal_input")
    meta_input = layers.Input(shape=meta_shape, name="meta_input")

    x = layers.Conv2D(3, kernel_size=(1, 1), padding="same", activation="relu", name="rgb_adapter")(sig_input)
    x = layers.Resizing(64, 64, interpolation="bilinear", name="resize_for_backbone")(x)

    base_model = DenseNet121(include_top=False, weights="imagenet", input_shape=(64, 64, 3))
    base_model.trainable = True
    total_layers = len(base_model.layers)
    freeze_until = max(0, total_layers - fine_tune_layers)

    for i, sublayer in enumerate(base_model.layers):
        if i < freeze_until or isinstance(sublayer, layers.BatchNormalization):
            sublayer.trainable = False
        else:
            sublayer.trainable = True

    print(
        f"Odblokowano ostatnie {total_layers - freeze_until}/{total_layers} warstw "
        f"w {base_model.name} (bez BatchNorm)."
    )

    x = base_model(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="signal_dropout")(x)

    x = layers.Dense(128, activation="relu", name="signal_proj")(x)
    x = layers.BatchNormalization(name="signal_proj_bn")(x)
    x = layers.Dropout(0.3, name="signal_proj_dropout")(x)

    m = _build_meta_branch(meta_input)

    fused = layers.Concatenate(name="fusion_concat")([x, m])
    fused = layers.Dense(64, activation="relu", name="fusion_dense")(fused)
    fused = layers.Dropout(0.3, name="fusion_dropout")(fused)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="classifier")(fused)

    return models.Model(
        inputs=[sig_input, meta_input],
        outputs=outputs,
        name="Multimodal_DenseNet121"
    )
