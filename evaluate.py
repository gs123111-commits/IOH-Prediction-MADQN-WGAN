"""Evaluation used in the manuscript: window metrics, ROC/PR, calibration,
event-level alarm burden and paired case-block permutation tests.

    python evaluate.py outputs/classifier/selected_aug          # one model
    python evaluate.py --compare outputs/classifier/selected_aug outputs/classifier/22_noaug ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

import config as cfg

THRESHOLDS = [round(0.1 * k, 1) for k in range(1, 10)]


# ---------------------------------------------------------------- window-level metrics
def window_metrics(y, score, threshold=cfg.TRAINING["threshold"]) -> dict:
    """Positive = score strictly above the threshold."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    pred = (score > threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, pred)), "auroc": float(roc_auc_score(y, score)),
            "auprc": float(average_precision_score(y, score)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "hypo_f1": float(f1_score(y, pred, zero_division=0)),
            "hypo_precision": float(precision_score(y, pred, zero_division=0)),
            "hypo_recall": float(recall_score(y, pred, zero_division=0)),
            "fpr": float(fp / (tn + fp)), "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def calibration(y, score, n_bins=10) -> dict:
    """Ten equal-width bins; no post-hoc calibrator."""
    y, score = np.asarray(y, dtype=float), np.asarray(score, dtype=float)
    bins = np.minimum((score * n_bins).astype(int), n_bins - 1)
    rows = []
    for i in range(n_bins):
        keep = bins == i
        rows.append({"bin": [i / n_bins, (i + 1) / n_bins], "count": int(keep.sum()),
                     "mean_score": float(score[keep].mean()) if keep.any() else None,
                     "observed_fraction": float(y[keep].mean()) if keep.any() else None})
    ece = sum(r["count"] * abs(r["mean_score"] - r["observed_fraction"]) for r in rows if r["count"]) / len(y)
    return {"brier": float(np.mean((score - y) ** 2)), "ece": float(ece), "prevalence": float(y.mean()),
            "mean_score": float(score.mean()), "bins": rows}


def plot_roc_pr(y, score, path: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].plot(fpr, tpr, label=f"AUROC = {roc_auc_score(y, score):.2f}")
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[1].plot(recall, precision, label=f"AUPRC = {average_precision_score(y, score):.2f}")
    axes[1].axhline(np.mean(y), ls="--", color="grey")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    for ax in axes:
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- paired case-block permutation test
def case_counts(case, y, pred, n_cases) -> np.ndarray:
    """Per-case confusion counts [TN, FP, FN, TP]."""
    return np.bincount(case * 4 + y * 2 + pred, minlength=n_cases * 4).reshape(n_cases, 4)


def _pooled_f1(counts):
    denominator = 2 * counts[..., 3] + counts[..., 1] + counts[..., 2]
    return np.divide(2 * counts[..., 3], denominator, out=np.zeros_like(denominator, dtype=float),
                     where=denominator != 0)


def permutation_test(first, second, repetitions=100_000, seed=20261129):
    """Two-sided test of pooled hypotension F1 (first - second); each case's predictions are
    swapped between the two models with probability 1/2."""
    from scipy.stats import permutation_test as scipy_permutation_test

    def statistic(a, b, axis=-1):
        return _pooled_f1(a.sum(axis=axis)) - _pooled_f1(b.sum(axis=axis))

    result = scipy_permutation_test((first.T, second.T), statistic, permutation_type="samples",
                                    vectorized=True, axis=-1, n_resamples=repetitions, batch=512,
                                    alternative="two-sided", rng=np.random.default_rng(seed))
    return float(result.statistic), float(result.pvalue)


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def compare_pairs(pairs) -> list[dict]:
    """Permutation test for each (first, second) model folder; Holm correction over all pairs."""
    with np.load(cfg.OUTPUT_DIR / "windows" / "test.npz") as windows:
        case, n_cases = windows["case"], len(windows["cases"])

    def counts(folder):
        with np.load(Path(folder) / "predictions.npz") as p:
            return case_counts(case, p["y_test"], (p["test"] > 0.5).astype(np.int64), n_cases)

    rows = []
    for first, second in pairs:
        delta, p = permutation_test(counts(first), counts(second))
        rows.append({"first": Path(first).name, "second": Path(second).name, "delta_hypo_f1": delta, "p": p})
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = float(adjusted)
    return rows


# ---------------------------------------------------------------- event-level alarm burden
def simulate_alarms(t, scores, current_flags, onsets, record_end, threshold, refractory=300.0,
                    min_lead=60.0, max_lead=360.0) -> dict:
    """Retrospective alarm simulation for one case (times in seconds).

    An alarm is raised when the score rises above the threshold while the patient is not
    currently hypotensive, at most once per 5-min refractory period. It is counted as a true
    alarm if the next episode onset occurs 60-360 s later.
    """
    eligible = (current_flags == 0) & (t + max_lead <= record_end)
    next_event = np.searchsorted(onsets, t, side="right")
    leads = np.full(len(t), np.inf)
    has_next = next_event < len(onsets)
    leads[has_next] = onsets[next_event[has_next]] - t[has_next]
    opportunity = eligible & (leads >= min_lead) & (leads <= max_lead)
    opportunities = np.bincount(next_event[opportunity], minlength=len(onsets))
    high = eligible & (scores > threshold)
    rising = np.flatnonzero(high & ~np.r_[False, high[:-1]])
    alarms, detected, last = 0, {}, -np.inf
    matched = 0
    for i in rising:
        if t[i] - last < refractory:
            continue
        alarms += 1
        if opportunity[i]:
            matched += 1
            detected.setdefault(int(next_event[i]), float(leads[i]))
        last = t[i]
    return {"recorded_events": len(onsets), "eligible_events": int(np.sum(opportunities > 0)),
            "detected_events": len(detected), "alarms": alarms, "matched_alarms": matched,
            "false_alarms": alarms - matched, "at_risk_hours": float(eligible.sum() * cfg.SAMPLE_INTERVAL_SECONDS / 3600),
            "leads": list(detected.values())}


def alarm_burden(model, features, thresholds=THRESHOLDS) -> list[dict]:
    """Score every complete 20-step window of each test case and summarise alarms per threshold."""
    import joblib
    import data
    scaler = joblib.load(cfg.OUTPUT_DIR / "windows" / "scaler.joblib")
    columns = [cfg.FEATURES.index(f) for f in features]
    dt = cfg.SAMPLE_INTERVAL_SECONDS
    totals = {thr: [] for thr in thresholds}
    for case in data.load_split()["test"]:
        frame = data.read_case(case, [*cfg.FEATURES, "Hypotension"])
        values = scaler.transform(frame[cfg.FEATURES].to_numpy(np.float32)).astype(np.float32)[:, columns]
        ends = np.arange(cfg.LOOKBACK_STEPS - 1, len(frame))
        x = values[ends[:, None] - (cfg.LOOKBACK_STEPS - 1) + np.arange(cfg.LOOKBACK_STEPS)]
        scores = model.predict(x, batch_size=1024, verbose=0).reshape(-1)
        flag = frame["Hypotension"].to_numpy(dtype=int)
        onsets = np.array([start * dt for start, _ in data.merged_episodes(flag)], dtype=float)
        t = (ends + 1) * float(dt)
        for thr in thresholds:
            totals[thr].append(simulate_alarms(t, scores, flag[ends], onsets, len(frame) * float(dt), thr))
    rows = []
    for thr, cases in totals.items():
        s = {k: sum(c[k] for c in cases) for k in ("eligible_events", "detected_events", "alarms",
                                                    "matched_alarms", "false_alarms", "at_risk_hours")}
        leads = [lead for c in cases for lead in c["leads"]]
        rows.append({"threshold": thr, **s, "event_sensitivity": s["detected_events"] / s["eligible_events"],
                     "alarm_ppv": s["matched_alarms"] / s["alarms"] if s["alarms"] else None,
                     "false_alarms_per_hour": s["false_alarms"] / s["at_risk_hours"],
                     "median_first_lead_seconds": float(np.median(leads)) if leads else None})
    return rows


# ---------------------------------------------------------------- CLI
def report(folder: Path, alarms: bool = False) -> dict:
    folder = Path(folder)
    with np.load(folder / "predictions.npz") as p:
        y, score, y_val, val = p["y_test"], p["test"], p["y_val"], p["val"]
    out = {"test": window_metrics(y, score),
           "thresholds": [{"threshold": thr, **window_metrics(y, score, thr)} for thr in THRESHOLDS],
           "calibration": {"validation": calibration(y_val, val), "test": calibration(y, score)}}
    plot_roc_pr(y, score, folder / "roc_pr.png")
    if alarms:
        from models import build_classifier
        result = json.loads((folder / "result.json").read_text())
        model = build_classifier((cfg.LOOKBACK_STEPS, len(result["features"])), **result["parameters"])
        model.load_weights(folder / "model.weights.h5")
        out["alarms"] = alarm_burden(model, result["features"])
    (folder / "evaluation.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="classifier output folder (reference model for --compare)")
    parser.add_argument("--alarms", action="store_true", help="also run the event-level alarm simulation")
    parser.add_argument("--compare", type=Path, nargs="+", help="other model folders for permutation tests")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare_pairs([(args.model, other) for other in args.compare]), indent=2))
    else:
        print(json.dumps(report(args.model, args.alarms)["test"], indent=2))
