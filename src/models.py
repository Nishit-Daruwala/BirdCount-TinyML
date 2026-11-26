"""Phase 4.1-4.2 - model definitions (legacy tf.keras, TFLite Micro-friendly ops only).

BirdCount-Tiny (DS-CNN): Conv2D, DepthwiseConv2D, BatchNorm (folded at conversion),
ReLU, GlobalAveragePooling (-> MEAN), Dropout (removed at inference), Dense, Softmax.
"""
from __future__ import annotations

import tensorflow as tf

layers = tf.keras.layers
INPUT_SHAPE = (49, 40, 1)


def BN():
    # momentum 0.9 (Keras default 0.99): early layers have tiny activation variance
    # (~1e-3), and with 0.99 the moving variance needs ~800 steps to leave its init of 1.0,
    # so inference-mode predictions collapse to one class early in training (caught by the
    # overfit sanity check). BN is folded into the convs at conversion, so no deploy cost.
    return layers.BatchNormalization(momentum=0.9)


BLOCK_STRIDES = {3: (1, 2, 1), 4: (1, 2, 1, 1), 5: (1, 2, 1, 1, 1)}


def ds_block(x, filters: int, stride: int = 1):
    x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False)(x)
    x = BN()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 1, use_bias=False)(x)
    x = BN()(x)
    return layers.ReLU()(x)


def birdcount_tiny(n_classes: int, width: int = 48, n_blocks: int = 4, dropout: float = 0.3,
                   early_stride: bool = False, input_shape: tuple = INPUT_SHAPE):
    """early_stride: put the stride-2 in the FIRST DS block instead of the second.
    The first block then outputs 13x10 instead of 25x20, so the peak tensor-arena pair
    (block-1 depthwise in + out) drops from 2 x 25x20xW to 25x20xW + 13x10xW bytes
    (w64: 62.5 KB -> 39.4 KB) and MACs fall too."""
    inp = layers.Input(input_shape)
    x = layers.Conv2D(width, (5, 3), strides=(2, 2), padding="same", use_bias=False)(inp)
    x = BN()(x)
    x = layers.ReLU()(x)
    strides = (2,) + (1,) * (n_blocks - 1) if early_stride else BLOCK_STRIDES[n_blocks]
    for s in strides:
        x = ds_block(x, width, s)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=f"birdcount_tiny_w{width}_b{n_blocks}{'_es' if early_stride else ''}")


def reference_cnn(n_classes: int, dropout: float = 0.3):
    """Ceiling model without size limits (~1M params), same 49x40 input for a fair comparison."""
    inp = layers.Input(INPUT_SHAPE)
    x = inp
    for f in (64, 128, 256):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = BN()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2, padding="same")(x)
    x = layers.Conv2D(384, 3, padding="same", use_bias=False)(x)
    x = BN()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="reference_cnn")


def build(kind: str, n_classes: int, width: int = 48, n_blocks: int = 4, dropout: float = 0.3,
          early_stride: bool = False, input_shape: tuple = INPUT_SHAPE):
    if kind == "tiny":
        return birdcount_tiny(n_classes, width, n_blocks, dropout, early_stride, tuple(input_shape))
    if kind == "ref":
        return reference_cnn(n_classes, dropout)
    raise ValueError(kind)
