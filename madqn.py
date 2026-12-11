"""Multi-agent DQN (MADQN) feature selection with an F1 + MI + |COR| reward.

Each of the 19 candidate variables has one DQN agent whose action is include (1) or
exclude (0); the three NIBP variables are always included. In each episode the
selected subset is scored by training a small Transformer on the training windows
and computing the hypotension F1 on the validation windows (x100). The change in
score is shared equally among the agents that changed their action, weighted by
each variable's MI with the target plus |mean correlation with NIBP|.

    python madqn.py                       # F1+MI+COR reward (proposed)
    python madqn.py --reward f1_only      # reward ablations: f1_only, f1_mi, f1_cor
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, precision_score, recall_score
from tensorflow import keras

import config as cfg
import data
from models import build_q_network, build_reward_model

P = cfg.MADQN
N_AGENTS = len(cfg.CANDIDATES)


# ---------------------------------------------------------------- reward weights
def feature_importance(seed: int = P["importance_seed"], data_dir: Path = cfg.DATA_DIR) -> dict:
    """MI with the onset label and mean signed Pearson correlation with the three NIBP
    variables, from the original (unscaled, unaugmented) training rows only."""
    split = data.load_split(cfg.SPLIT_FILE, data_dir)
    frames, labels = [], []
    for case in split["train"]:
        frame = data.read_case(case, [*cfg.FEATURES, "Hypotension"], data_dir)
        label = data.onset_labels(frame["Hypotension"].to_numpy())
        keep = label != cfg.EXCLUDED_LABEL
        frames.append(frame.loc[keep, cfg.FEATURES])
        labels.append(label[keep])
    x, y = pd.concat(frames, ignore_index=True), np.concatenate(labels)
    agents = list(range(N_AGENTS))
    cor = x.corr().iloc[cfg.BP_INDICES, agents].mean(axis=0).to_numpy()
    mi = mutual_info_classif(x.to_numpy(dtype=float), y, discrete_features=False, n_neighbors=3,
                             copy=True, random_state=seed)[agents]
    mi = np.round(mi, 4).astype(np.float32)
    cor = np.round(cor, 4).astype(np.float32)
    return {"features": cfg.CANDIDATES, "mi": mi.astype(float).tolist(), "cor": cor.astype(float).tolist()}


def reward_weights(importance: dict, mode: str) -> np.ndarray:
    mi, cor = np.asarray(importance["mi"], float), np.abs(np.asarray(importance["cor"], float))
    return {"f1_mi_cor": mi + cor, "f1_mi": mi, "f1_cor": cor, "f1_only": np.ones(N_AGENTS)}[mode]


# ---------------------------------------------------------------- MADQN
def selected_indices(actions: np.ndarray) -> list[int]:
    return [*cfg.BP_INDICES, *np.flatnonzero(actions).tolist()]


def agent_rewards(current, previous, improvement, weights) -> np.ndarray:
    rewards = np.zeros(N_AGENTS)
    changed = np.flatnonzero(current != previous)
    if len(changed):
        rewards[changed] = improvement / len(changed) * weights[changed]
    return rewards


def choose_actions(networks, state, epsilon, warmup, rng) -> np.ndarray:
    actions = []
    for network in networks:
        if rng.uniform(0, 1) <= epsilon or warmup:
            actions.append(rng.choice([0, 1]))
        else:
            actions.append(int(np.argmax(network.predict(state.reshape(1, N_AGENTS), verbose=0))))
    return np.asarray(actions, dtype=np.float32)


def replay(network, target, buffer, batch_size, gamma, terminal, rng):
    """Sample from the highest-scoring transitions and apply single-transition updates."""
    if len(buffer) < batch_size:
        return None
    ranked = sorted(buffer, key=lambda item: item[4], reverse=True)[:batch_size]
    last_state = None
    for state, action, reward, next_state, _ in rng.sample(ranked, batch_size):
        s = state.reshape(1, N_AGENTS)
        q = network.predict_on_batch(s)[0].copy()
        if terminal:
            q[action] = reward
        else:
            q[action] = reward + gamma * float(target.predict_on_batch(next_state.reshape(1, N_AGENTS))[0].max())
        network.train_on_batch(s, q[None, :])
        last_state = state.copy()
        if terminal:
            break
    return last_state


def run(reward: str = "f1_mi_cor", seed: int = P["seed"], episodes: int = P["episodes"],
        output_dir: Path = cfg.OUTPUT_DIR / "madqn") -> dict:
    output_dir = Path(output_dir) / reward
    output_dir.mkdir(parents=True, exist_ok=True)
    importance_path = cfg.OUTPUT_DIR / "madqn" / "importance.json"
    if importance_path.exists():
        importance = json.loads(importance_path.read_text())
    else:
        importance = feature_importance()
        importance_path.write_text(json.dumps(importance, indent=2) + "\n")
    weights = reward_weights(importance, reward)

    x_train, y_train = data.load("train")
    x_val, y_val = data.load("val")

    def evaluate(actions, episode):
        indices = selected_indices(actions)
        result = {"episode": episode, "actions": actions.astype(int).tolist(),
                  "features": [cfg.FEATURES[i] for i in indices], "f1": 0.0, "score": 0.0}
        if not np.any(actions):
            return result
        keras.backend.clear_session()
        tf.random.set_seed(seed)
        np.random.seed(seed)
        model = build_reward_model((cfg.LOOKBACK_STEPS, len(indices)), P["reward_heads"], P["reward_ffn"],
                                   P["reward_dropout"], P["reward_learning_rate"])
        model.fit(x_train[:, :, indices], y_train, validation_data=(x_val[:, :, indices], y_val),
                  epochs=P["reward_epochs"], batch_size=P["reward_batch"], verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                             keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=1e-6)])
        pred = (model.predict(x_val[:, :, indices], batch_size=32, verbose=0).reshape(-1) > 0.5).astype(int)
        f1 = float(f1_score(y_val, pred, zero_division=0))
        result.update(f1=f1, score=float(f"{f1 * 100:.4f}"),
                      precision=float(precision_score(y_val, pred, zero_division=0)),
                      recall=float(recall_score(y_val, pred, zero_division=0)))
        return result

    keras.utils.set_random_seed(seed)
    networks = [build_q_network(N_AGENTS, P["q_learning_rate"]) for _ in range(N_AGENTS)]
    targets = [build_q_network(N_AGENTS, P["q_learning_rate"]) for _ in range(N_AGENTS)]
    for target, network in zip(targets, networks):
        target.set_weights(network.get_weights())
    rng = random.Random(seed)
    buffers = [deque(maxlen=P["replay_size"]) for _ in range(N_AGENTS)]

    def random_nonempty():
        while True:
            actions = np.asarray([rng.choice([0, 1]) for _ in range(N_AGENTS)], dtype=np.float32)
            if np.any(actions):
                return actions

    previous = np.ones(N_AGENTS, dtype=np.float32)        # episode 0: all candidates
    best = evaluate(previous, 0)
    previous_score = best["score"]
    current, epsilon = random_nonempty(), P["epsilon"]
    policy_state = current.copy()
    with (output_dir / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "epsilon", "val_f1", "n_features", "features", "improvement"])
        for episode in range(1, episodes + 1):
            skipped = not np.any(current)
            result = evaluate(current, episode)
            improvement = 0.0 if skipped else result["score"] - previous_score
            rewards = agent_rewards(current, previous, improvement, weights)
            if not skipped:
                if result["score"] > best["score"]:
                    best = result
                next_actions = choose_actions(networks, current, epsilon, episode < P["warmup_episodes"], rng)
                for agent in range(N_AGENTS):
                    buffers[agent].append((current.copy(), int(current[agent]), float(rewards[agent]),
                                           next_actions.copy(), result["score"]))
                terminal = episode == episodes
                for agent in range(N_AGENTS):
                    state = replay(networks[agent], targets[agent], buffers[agent], P["replay_batch"],
                                   P["gamma"], terminal, rng)
                    if state is not None:
                        policy_state = state
                    if episode % P["target_update"] == 0 or terminal:
                        for target, network in zip(targets, networks):
                            target.set_weights(network.get_weights())
                previous, previous_score = current.copy(), result["score"]
            writer.writerow([episode, epsilon, result["f1"], len(result["features"]),
                             "|".join(result["features"]), improvement])
            handle.flush()
            print(f"episode {episode}/{episodes} val_f1={result['f1']:.4f} n={len(result['features'])}", flush=True)
            current = random_nonempty() if skipped else next_actions.copy()
            if not skipped:
                epsilon *= P["epsilon_decay"]

    # Final subset: greedy actions of the target networks at the last replayed state.
    for target, network in zip(targets, networks):
        target.set_weights(network.get_weights())
    final = np.asarray([int(np.argmax(t.predict(policy_state.reshape(1, N_AGENTS), verbose=0)[0])) for t in targets],
                       dtype=np.float32)
    summary = {"reward": reward, "seed": seed, "episodes": episodes, "reward_weights": weights.tolist(),
               "best_validation_episode": best, "final_policy": evaluate(final, episodes + 1)}
    summary["selected_features"] = summary["final_policy"]["features"]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Selected features:", summary["selected_features"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reward", choices=["f1_mi_cor", "f1_mi", "f1_cor", "f1_only"], default="f1_mi_cor")
    parser.add_argument("--seed", type=int, default=P["seed"])
    parser.add_argument("--episodes", type=int, default=P["episodes"])
    args = parser.parse_args()
    run(args.reward, args.seed, args.episodes)
