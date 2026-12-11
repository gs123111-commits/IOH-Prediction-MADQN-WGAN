"""Network definitions: Transformer encoder, classifier, MADQN Q-network, WGAN-GP generator and critic."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="ioh")
class PositionEncoding(layers.Layer):
    """Sinusoidal encoding of the time step within a window (all sine channels, then all cosine channels)."""

    def build(self, input_shape):
        length, width = input_shape[1:]
        angles = np.arange(length)[:, None] / np.power(10000, (2 * (np.arange(width)[None, :] // 2)) / np.float32(width))
        values = np.concatenate([np.sin(angles[:, ::2]), np.cos(angles[:, 1::2])], axis=-1)
        self.encoding = tf.constant(values[None, ...], dtype=tf.float32)
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.encoding[:, :tf.shape(inputs)[1], :]


@keras.utils.register_keras_serializable(package="ioh")
class TransformerEncoder(layers.Layer):
    """Post-norm encoder block: self-attention + Add&Norm, feed-forward + Add&Norm.

    One initializer instance is shared by the attention and feed-forward layers.
    """

    def __init__(self, num_heads=6, feedforward_dim=64, dropout=0.1, activation="relu",
                 kernel_initializer="he_uniform", **kwargs):
        super().__init__(**kwargs)
        self.num_heads, self.feedforward_dim = num_heads, feedforward_dim
        self.dropout, self.activation, self.kernel_initializer = dropout, activation, kernel_initializer

    def get_config(self):
        return {**super().get_config(), "num_heads": self.num_heads, "feedforward_dim": self.feedforward_dim,
                "dropout": self.dropout, "activation": self.activation,
                "kernel_initializer": self.kernel_initializer}

    def build(self, input_shape):
        width = int(input_shape[-1])
        if not 1 <= self.num_heads <= width:
            raise ValueError(f"{self.num_heads} heads need at least {self.num_heads} input features.")
        init = keras.initializers.get(self.kernel_initializer)
        self.attention = layers.MultiHeadAttention(num_heads=self.num_heads, key_dim=width // self.num_heads,
                                                   dropout=self.dropout, kernel_initializer=init,
                                                   bias_initializer="zeros", name="self_attention_layer")
        self.attention.build(query_shape=input_shape, value_shape=input_shape)
        self.attention_norm = layers.LayerNormalization(epsilon=1e-5, name="self_attention_layer_norm")
        self.attention_norm.build(input_shape)
        self.attention_dropout = layers.Dropout(self.dropout, name="self_attention_dropout")
        self.feedforward_norm = layers.LayerNormalization(epsilon=1e-5, name="feedforward_layer_norm")
        self.feedforward_norm.build(input_shape)
        self.hidden = layers.Dense(self.feedforward_dim, activation=self.activation, kernel_initializer=init,
                                   bias_initializer="zeros", name="feedforward_intermediate_dense")
        self.hidden.build(input_shape)
        self.projection = layers.Dense(width, kernel_initializer=init, bias_initializer="zeros",
                                       name="feedforward_output_dense")
        self.projection.build((*input_shape[:-1], self.feedforward_dim))
        self.feedforward_dropout = layers.Dropout(self.dropout, name="feedforward_dropout")
        super().build(input_shape)

    def call(self, inputs, training=None):
        attention = self.attention(inputs, inputs, training=training)
        x = self.attention_norm(inputs + self.attention_dropout(attention, training=training))
        feedforward = self.projection(self.hidden(x))
        return self.feedforward_norm(x + self.feedforward_dropout(feedforward, training=training))


# ---------------------------------------------------------------- classifier
def build_classifier(input_shape, num_heads=4, feedforward_dim=256, dropout=0.1, activation="relu",
                     learning_rate=1e-3) -> keras.Model:
    """Positional encoding -> encoder -> global average pooling -> sigmoid."""
    inputs = keras.Input(shape=input_shape)
    x = PositionEncoding(name="position_encoding")(inputs)
    x = TransformerEncoder(num_heads, feedforward_dim, dropout, activation, name="encoder")(x)
    output = layers.Dense(1, activation="sigmoid")(layers.GlobalAveragePooling1D()(x))
    model = keras.Model(inputs, output)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="binary_crossentropy")
    return model


def build_reward_model(input_shape, num_heads=3, feedforward_dim=256, dropout=0.5, learning_rate=1e-2) -> keras.Model:
    """Transformer used inside MADQN to score a candidate feature subset (validation F1)."""
    inputs = keras.Input(shape=input_shape)
    x = PositionEncoding()(inputs)
    x = TransformerEncoder(num_heads, feedforward_dim, dropout, "gelu", "glorot_uniform", name="reward_encoder")(x)
    output = layers.Dense(1, activation="sigmoid")(layers.GlobalAveragePooling1D()(x))
    model = keras.Model(inputs, output)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="binary_crossentropy")
    return model


# ---------------------------------------------------------------- MADQN
def build_q_network(state_dim=19, learning_rate=1e-3) -> keras.Model:
    """Per-agent DQN: state = current 19 actions, output = Q(exclude), Q(include)."""
    model = keras.Sequential([layers.Input(shape=(state_dim,)), layers.Dense(128, activation="relu"),
                              layers.Dense(64, activation="relu"), layers.Dense(2, activation="linear")])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return model


# ---------------------------------------------------------------- WGAN-GP
def build_generator(width, steps=20) -> keras.Model:
    """CNN-Transformer generator (proposed): Conv1D 64/128 -> positional encoding -> encoder -> Dense."""
    noise = keras.Input(shape=(steps, width), name="noise")
    x = layers.Conv1D(64, 3, activation="gelu", padding="same")(noise)
    x = layers.Conv1D(128, 3, activation="gelu", padding="same")(x)
    x = PositionEncoding()(x)
    x = TransformerEncoder(8, 64, 0.1, "gelu", "glorot_uniform", name="generator_encoder")(x)
    return keras.Model(noise, layers.Dense(width)(x), name="cnn_transformer_generator")


def build_critic(width, steps=20) -> keras.Model:
    """CNN critic: Conv 64/128/256 with max-pooling, GAP, Dense 128/64 with dropout 0.2, scalar score."""
    window = keras.Input(shape=(steps, width), name="window")
    x = window
    for i, filters in enumerate((64, 128, 256), start=1):
        x = layers.Conv1D(filters, 3, activation="relu", padding="same", name=f"critic_conv_{i}")(x)
        x = layers.MaxPooling1D(pool_size=2, name=f"critic_pool_{i}")(x)
    x = layers.GlobalAveragePooling1D(name="critic_global_pool")(x)
    for i, units in enumerate((128, 64), start=1):
        x = layers.Dense(units, activation="relu", name=f"critic_dense_{i}")(x)
        x = layers.Dropout(0.2, name=f"critic_dropout_{i}")(x)
    return keras.Model(window, layers.Dense(1, name="critic_score")(x), name="cnn_critic")


# ---------------------------------------------------------------- Transformer-only WGAN-GP (ablation, no CNN)
@keras.utils.register_keras_serializable(package="ioh")
class InterleavedPositionEncoding(layers.Layer):
    """Sinusoidal encoding with sine on even and cosine on odd channels."""

    def build(self, input_shape):
        length, width = input_shape[1:]
        angles = np.arange(length)[:, None] / np.power(10000, (2 * (np.arange(width)[None, :] // 2)) / np.float32(width))
        angles[:, 0::2], angles[:, 1::2] = np.sin(angles[:, 0::2]), np.cos(angles[:, 1::2])
        self.encoding = tf.constant(angles[None, ...], dtype=tf.float32)
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.encoding[:, :tf.shape(inputs)[1], :]


def _transformer_block(x, num_heads=8, feedforward_dim=64, dropout=0.1, name="block"):
    width = int(x.shape[-1])
    attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=max(1, width // num_heads),
                                          dropout=dropout, name=f"{name}_attention")(x, x)
    x = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_attention_norm")(x + attention)
    ffn = layers.Dense(feedforward_dim, activation="gelu", name=f"{name}_ffn_dense_1")(x)
    ffn = layers.Dropout(dropout, name=f"{name}_ffn_dropout")(ffn)
    ffn = layers.Dense(width, name=f"{name}_ffn_dense_2")(ffn)
    return layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ffn_norm")(x + ffn)


def build_transformer_generator(width, steps=20, model_dim=128) -> keras.Model:
    noise = keras.Input(shape=(steps, width), name="noise")
    x = layers.Dense(model_dim, name="generator_projection")(noise)
    x = InterleavedPositionEncoding(name="generator_positional_encoding")(x)
    x = _transformer_block(x, name="generator_block_1")
    return keras.Model(noise, layers.Dense(width, name="generated_window")(x), name="transformer_generator")


def build_transformer_critic(width, steps=20, model_dim=128) -> keras.Model:
    window = keras.Input(shape=(steps, width), name="window")
    x = layers.Dense(model_dim, name="critic_projection")(window)
    x = InterleavedPositionEncoding(name="critic_positional_encoding")(x)
    x = _transformer_block(x, name="critic_block_1")
    x = layers.GlobalAveragePooling1D(name="critic_pool")(x)
    x = layers.Dense(64, activation="gelu", name="critic_dense")(x)
    return keras.Model(window, layers.Dense(1, name="critic_score")(x), name="transformer_critic")
