"""Transformer hypotension classifier: training, validation-only random search, test prediction.

    python classifier.py --features selected --gan outputs/wgan/hybrid_gp10/generated.npz
    python classifier.py --features all                       # 22 variables, no augmentation
    python classifier.py --features selected --gan ... --search   # 50-trial random search
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
from tensorflow import keras

import config as cfg
import data
from evaluate import window_metrics
from models import build_classifier

T = cfg.TRAINING


def training_data(features, gan_path=None, train=None):
    """Real training windows plus, optionally, generated positives (same feature order)."""
    x, y = train if train is not None else data.load("train", features)
    if gan_path:
        with np.load(gan_path) as generated:
            if list(generated["features"]) != list(features):
                raise ValueError("Generated windows were produced for a different feature subset.")
            x = np.concatenate([x, generated["X"].astype(np.float32)])
            y = np.concatenate([y, generated["y"].astype(np.int64)])
    return x, y


def fit(x, y, x_val, y_val, parameters, output_dir: Path, seed=T["seed"]):
    """Balanced class weights (computed after augmentation); keep the lowest-val-loss epoch."""
    output_dir.mkdir(parents=True, exist_ok=True)
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    counts = dict(zip(*np.unique(y, return_counts=True)))
    class_weight = {int(k): len(y) / (2 * v) for k, v in counts.items()}
    model = build_classifier(tuple(x.shape[1:]), **parameters)
    history = model.fit(x, y, validation_data=(x_val, y_val), epochs=T["max_epochs"], batch_size=T["batch_size"],
              class_weight=class_weight, verbose=2, callbacks=[
                  keras.callbacks.EarlyStopping(monitor="val_loss", patience=T["early_stopping_patience"],
                                                restore_best_weights=True),
                  keras.callbacks.ModelCheckpoint(str(output_dir / "model.weights.h5"), monitor="val_loss",
                                                  save_best_only=True, save_weights_only=True),
                  keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=T["reduce_lr_factor"],
                                                    patience=T["reduce_lr_patience"], min_lr=T["min_lr"]),
                  keras.callbacks.CSVLogger(str(output_dir / "history.csv"))])
    model.load_weights(output_dir / "model.weights.h5")
    model.best_val_loss = float(min(history.history["val_loss"]))
    return model


def predict(model, x):
    return model.predict(x, batch_size=128, verbose=0).reshape(-1)


def search_candidates(count=cfg.SEARCH["trials"], seed=cfg.SEARCH["seed"]):
    """The baseline setting plus count-1 settings sampled without replacement from the 288-point grid."""
    space = cfg.SEARCH_SPACE
    grid = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    others = [p for p in grid if p != cfg.SEARCH_BASELINE]
    return [dict(cfg.SEARCH_BASELINE), *random.Random(seed).sample(others, count - 1)]


def run(features, gan_path=None, name=None, parameters=None, search=False, seed=T["seed"],
        train=None, val=None, test=None):
    """Train (or search), then score the test windows once with the chosen model.

    `train`/`val`/`test` may be given as (X, y) arrays (e.g. PCA projections); otherwise
    they are loaded from outputs/windows with the requested features.
    """
    name = name or f"{'selected' if features == cfg.SELECTED_FEATURES else len(features)}_{'aug' if gan_path else 'noaug'}"
    root = cfg.OUTPUT_DIR / "classifier" / name
    x, y = training_data(features, gan_path, train)
    x_val, y_val = val if val is not None else data.load("val", features)

    if search:
        trials = []
        for number, trial in enumerate(search_candidates()):
            folder = root / "search" / f"trial_{number:03d}"
            model = fit(x, y, x_val, y_val, trial, folder, seed)
            val_loss = model.best_val_loss
            trials.append({"trial": number, "parameters": trial, "val_loss": val_loss,
                           "validation": window_metrics(y_val, predict(model, x_val))})
            print(f"trial {number:03d} {trial} val_hypo_f1={trials[-1]['validation']['hypo_f1']:.4f}", flush=True)
        # Validation hypotension F1 (desc), then validation loss (asc), then trial number.
        trials.sort(key=lambda t: (-t["validation"]["hypo_f1"], t["val_loss"], t["trial"]))
        (root / "search" / "ranking.json").write_text(json.dumps(trials, indent=2) + "\n")
        parameters = trials[0]["parameters"]
        model = build_classifier(tuple(x.shape[1:]), **parameters)
        model.load_weights(root / "search" / f"trial_{trials[0]['trial']:03d}" / "model.weights.h5")
        model.save_weights(root / "model.weights.h5")
    else:
        parameters = parameters or cfg.CLASSIFIER
        model = fit(x, y, x_val, y_val, parameters, root, seed)

    x_test, y_test = test if test is not None else data.load("test", features)
    scores = predict(model, x_test)
    val_scores = predict(model, x_val)
    np.savez(root / "predictions.npz", test=scores, y_test=y_test, val=val_scores, y_val=y_val)
    result = {"features": list(features), "augmentation": str(gan_path) if gan_path else None,
              "parameters": parameters, "seed": seed, "train_counts": {str(k): int(v) for k, v in
                                                                       zip(*np.unique(y, return_counts=True))},
              "validation": window_metrics(y_val, val_scores), "test": window_metrics(y_test, scores)}
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["test"], indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="selected",
                        help="'selected' (MADQN subset), 'all' (22 variables) or a comma-separated list")
    parser.add_argument("--gan", type=Path, help="generated.npz from wgan.py (omit for no augmentation)")
    parser.add_argument("--name", help="output folder name under outputs/classifier/")
    parser.add_argument("--search", action="store_true", help="run the 50-trial validation-only search")
    parser.add_argument("--seed", type=int, default=T["seed"])
    args = parser.parse_args()
    chosen = {"selected": cfg.SELECTED_FEATURES, "all": cfg.ALL_FEATURES}.get(args.features)
    chosen = chosen or [f.strip() for f in args.features.split(",")]
    run(chosen, args.gan, args.name, search=args.search, seed=args.seed)
