"""WGAN-GP augmentation of hypotension (label 1) training windows.

The generator is trained on the real positive training windows only (selected features,
NIBP first). After training, as many synthetic windows are generated as there are real
positives, so the number of positives doubles; normal windows, validation and test are
unchanged.

    python wgan.py                                    # proposed: CNN-Transformer, lambda = 10
    python wgan.py --penalty 1                        # lambda ablation
    python wgan.py --arch transformer                 # Transformer-only (no CNN) ablation
    python wgan.py --features all                     # 22-variable augmentation (no feature selection)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

import config as cfg
import data
from models import build_critic, build_generator, build_transformer_critic, build_transformer_generator

P = cfg.WGAN


class WGANGP:
    """Critic loss: E[D(fake)] - E[D(real)] + lambda * E[(||grad D(x_hat)||_2 - 1)^2].
    One Adam optimizer is shared by the critic and the generator."""

    def __init__(self, generator, critic, penalty=10.0, learning_rate=1e-4):
        self.generator, self.critic, self.penalty = generator, critic, penalty
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.optimizer.build(critic.trainable_variables + generator.trainable_variables)

    def gradient_penalty(self, real, fake):
        alpha = tf.random.uniform(tf.shape(real))          # element-wise interpolation
        interpolated = alpha * real + (1.0 - alpha) * fake
        with tf.GradientTape() as tape:
            tape.watch(interpolated)
            score = self.critic(interpolated, training=True)
        gradient = tape.gradient(score, interpolated)
        norm = tf.sqrt(tf.reduce_sum(tf.square(gradient), axis=(1, 2)))
        return tf.reduce_mean(tf.square(1.0 - norm))

    @tf.function(reduce_retracing=True)
    def critic_step(self, real, noise):
        fake = tf.stop_gradient(self.generator(noise, training=True))
        with tf.GradientTape() as tape:
            real_score = self.critic(real, training=True)
            fake_score = self.critic(fake, training=True)
            gp = self.gradient_penalty(real, fake)
            loss = tf.reduce_mean(fake_score) - tf.reduce_mean(real_score) + self.penalty * gp
        gradients = tape.gradient(loss, self.critic.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.critic.trainable_variables))
        return loss, gp

    @tf.function(reduce_retracing=True)
    def generator_step(self, noise):
        with tf.GradientTape() as tape:
            fake = self.generator(noise, training=True)
            loss = -tf.reduce_mean(self.critic(fake, training=True))
        gradients = tape.gradient(loss, self.generator.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.generator.trainable_variables))
        return loss

    def train_iteration(self, positives, rng, batch_size, n_critic):
        """n_critic critic updates on fresh batches, then one generator update (last critic noise)."""
        for _ in range(n_critic):
            real = positives[rng.randint(0, len(positives), batch_size)]
            noise = rng.normal(0, 1, size=(batch_size, *positives.shape[1:])).astype(np.float32)
            critic_loss, gp = self.critic_step(real, noise)
        return critic_loss, self.generator_step(noise), gp

    def sample(self, count, batch_size, rng):
        steps, width = self.generator.input_shape[1:]
        output = np.empty((count, steps, width), dtype=np.float32)
        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            noise = rng.normal(size=(end - start, steps, width)).astype(np.float32)
            output[start:end] = self.generator(noise, training=False).numpy()
        return output


def run(features=cfg.SELECTED_FEATURES, arch="hybrid", penalty=P["penalty"], iterations=P["iterations"],
        name=None) -> Path:
    name = name or f"{'selected' if features == cfg.SELECTED_FEATURES else len(features)}_{arch}_gp{penalty:g}"
    folder = cfg.OUTPUT_DIR / "wgan" / name
    folder.mkdir(parents=True, exist_ok=True)
    x, y = data.load("train", features)
    positives = x[y == 1]
    del x, y

    keras.backend.clear_session()
    keras.utils.set_random_seed(P["seed"])
    width = len(features)
    if arch == "hybrid":
        gan = WGANGP(build_generator(width), build_critic(width), penalty, P["learning_rate"])
    else:
        gan = WGANGP(build_transformer_generator(width), build_transformer_critic(width), penalty, P["learning_rate"])
    rng = np.random.RandomState(P["seed"])
    with (folder / "loss.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["iteration", "critic_loss", "generator_loss", "gradient_penalty"])
        for iteration in range(1, iterations + 1):
            values = [float(v) for v in gan.train_iteration(positives, rng, P["batch_size"], P["n_critic"])]
            writer.writerow([iteration, *values])
            if iteration % 100 == 0 or iteration == iterations:
                print(f"iteration {iteration}/{iterations} D={values[0]:.4f} G={values[1]:.4f} GP={values[2]:.4f}",
                      flush=True)
            if iteration % 5000 == 0 or iteration == iterations:
                gan.generator.save_weights(folder / "generator.weights.h5")
                gan.critic.save_weights(folder / "critic.weights.h5")
    generated = gan.sample(len(positives), P["batch_size"], rng)
    np.savez_compressed(folder / "generated.npz", X=generated, y=np.ones(len(generated), dtype=np.int64),
                        features=np.asarray(features))
    print(f"Generated {len(generated)} synthetic positives -> {folder / 'generated.npz'}")
    return folder / "generated.npz"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="selected", help="'selected', 'all' or a comma-separated list")
    parser.add_argument("--arch", choices=["hybrid", "transformer"], default="hybrid")
    parser.add_argument("--penalty", type=float, default=P["penalty"])
    parser.add_argument("--iterations", type=int, default=P["iterations"])
    parser.add_argument("--name")
    args = parser.parse_args()
    chosen = {"selected": cfg.SELECTED_FEATURES, "all": cfg.ALL_FEATURES}.get(args.features)
    chosen = chosen or [f.strip() for f in args.features.split(",")]
    run(chosen, args.arch, args.penalty, args.iterations, args.name)
