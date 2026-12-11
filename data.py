"""Onset labelling, case-level split, train-only Min-Max scaling and 20-step windows.

    python data.py            # builds outputs/windows/{train,val,test}.npz
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config as cfg


# ---------------------------------------------------------------- cases and split
def list_cases(data_dir: Path = cfg.DATA_DIR) -> list[str]:
    cases = sorted(path.stem for path in Path(data_dir).glob("*.csv"))
    if not cases:
        raise FileNotFoundError(f"No CSV files in {data_dir}")
    return cases


def make_split(cases: list[str], seed: int = cfg.SPLIT_SEED) -> dict[str, list[str]]:
    """Random case-level split; the manuscript split itself is stored in data/splits.json."""
    cases = list(cases)
    random.Random(seed).shuffle(cases)
    n_train, n_val, n_test = (cfg.SPLIT_COUNTS[k] for k in ("train", "val", "test"))
    if len(cases) < n_train + n_val + n_test:
        raise ValueError(f"Need {n_train + n_val + n_test} cases, found {len(cases)}")
    return {"train": cases[:n_train], "val": cases[n_train:n_train + n_val],
            "test": cases[n_train + n_val:n_train + n_val + n_test]}


def load_split(path: Path = cfg.SPLIT_FILE, data_dir: Path = cfg.DATA_DIR) -> dict[str, list[str]]:
    if Path(path).exists():
        split = json.loads(Path(path).read_text())
    else:
        split = make_split(list_cases(data_dir))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(split, indent=2) + "\n")
    names = [set(split[k]) for k in ("train", "val", "test")]
    if names[0] & names[1] or names[0] & names[2] or names[1] & names[2]:
        raise ValueError("A case appears in more than one split.")
    return split


RAW_COLUMNS = ["DTime", "TID", "NIBP_SBP", "NIBP_MBP", "NIBP_DBP", "PROPOFOL_CP", "PROPOFOL_CE",
               "PROPOFOL_CT", "REMIFENTANIL_CP", "REMIFENTANIL_CE", "REMIFENTANIL_CT", "EVENT", "AMB_PRES",
               "ETCO2", "PLETH_SPO2", "PROPOFOL_RATE", "PROPOFOL_VOL", "REMIFENTANIL_RATE", "REMIFENTANIL_VOL",
               "HR", "MV", "PIP", "CO2", "COMPLIANCE", "Hypotension", "Hypertension", "label"]


def read_case(case: str, columns: list[str], data_dir: Path = cfg.DATA_DIR) -> pd.DataFrame:
    frame = pd.read_csv(Path(data_dir) / f"{case}.csv")
    if any(c not in frame.columns for c in columns) and len(frame.columns) == len(RAW_COLUMNS):
        frame.columns = RAW_COLUMNS  # one source file has a corrupted header row
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{case}: missing columns {missing}")
    return frame[columns]


# ---------------------------------------------------------------- labels
def _runs(flag: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges where flag is true."""
    padded = np.r_[False, flag.astype(bool), False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def merged_episodes(hypotension_flag: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) rows of hypotension episodes; flag runs separated by < 1 min are merged."""
    flag = np.asarray(hypotension_flag, dtype=float)
    if not np.isin(flag, [0, 1]).all():
        raise ValueError("Hypotension flag must be binary without missing values.")
    episodes: list[tuple[int, int]] = []
    for start, end in _runs(flag == 1):
        if episodes and start - episodes[-1][1] < cfg.MERGE_GAP_STEPS:
            episodes[-1] = (episodes[-1][0], end)
        else:
            episodes.append((start, end))
    return episodes


def onset_labels(hypotension_flag: np.ndarray) -> np.ndarray:
    """Per-row labels for onset prediction.

    The input is the recorded hypotension flag (MAP < 65 mmHg for >= 1 min).
    For each merged episode, in chronological order, the onset and the preceding
    5 min (100 steps) are labelled 1 and the rest of the episode is labelled 2
    (excluded from the task). 0 = normal.
    """
    labels = np.zeros(len(hypotension_flag), dtype=np.int64)
    for start, end in merged_episodes(hypotension_flag):
        labels[max(0, start - cfg.ONSET_LOOKBACK_STEPS):start + 1] = 1
        labels[start + 1:end] = cfg.EXCLUDED_LABEL
    return labels


# ---------------------------------------------------------------- scaling and windows
def fit_scaler(cases: list[str], data_dir: Path = cfg.DATA_DIR) -> MinMaxScaler:
    scaler = MinMaxScaler(feature_range=(0, 1), clip=False)
    for case in cases:
        scaler.partial_fit(read_case(case, cfg.FEATURES, data_dir).to_numpy(np.float32))
    return scaler


def build_windows(cases: list[str], scaler: MinMaxScaler, data_dir: Path = cfg.DATA_DIR):
    """X[i:i+20] -> label[i+40]; windows whose target label is 2 are dropped.

    Returns X (N, 20, 22) float32, y (N,), and per-window case index / target row.
    """
    xs, ys, case_ids, rows = [], [], [], []
    for number, case in enumerate(cases):
        frame = read_case(case, [*cfg.FEATURES, "Hypotension"], data_dir)
        values = scaler.transform(frame[cfg.FEATURES].to_numpy(np.float32)).astype(np.float32)
        labels = onset_labels(frame["Hypotension"].to_numpy())
        n = len(frame) - cfg.PREDICTION_OFFSET_STEPS
        if n <= 0:
            continue
        target = np.arange(cfg.PREDICTION_OFFSET_STEPS, len(frame))
        keep = labels[target] != cfg.EXCLUDED_LABEL
        windows = np.lib.stride_tricks.sliding_window_view(values, cfg.LOOKBACK_STEPS, axis=0)[:n]
        xs.append(np.ascontiguousarray(windows.transpose(0, 2, 1)[keep]))
        ys.append(labels[target][keep])
        case_ids.append(np.full(int(keep.sum()), number, dtype=np.int32))
        rows.append(target[keep].astype(np.int32))
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(case_ids), np.concatenate(rows))


def prepare(data_dir: Path = cfg.DATA_DIR, output_dir: Path = cfg.OUTPUT_DIR / "windows") -> None:
    split = load_split(cfg.SPLIT_FILE, data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scaler = fit_scaler(split["train"], data_dir)
    joblib.dump(scaler, output_dir / "scaler.joblib")
    for name in ("train", "val", "test"):
        x, y, case_id, row = build_windows(split[name], scaler, data_dir)
        np.savez(output_dir / f"{name}.npz", X=x, y=y, case=case_id, row=row,
                 cases=np.asarray(split[name]))
        counts = dict(zip(*np.unique(y, return_counts=True)))
        print(f"{name}: {len(split[name])} cases, X={x.shape}, normal={counts.get(0, 0)}, hypo={counts.get(1, 0)}")


def load(name: str, features: list[str] | None = None, window_dir: Path = cfg.OUTPUT_DIR / "windows"):
    """Load a split, optionally keeping the given features in the given order."""
    with np.load(window_dir / f"{name}.npz") as data:
        x, y = data["X"], data["y"]
        if features is not None:
            x = x[:, :, [cfg.FEATURES.index(f) for f in features]]
        return x.astype(np.float32), y.astype(np.int64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=cfg.DATA_DIR)
    args = parser.parse_args()
    prepare(args.data_dir)
