"""Comparison methods: L1-LR, RF and RFE-LR feature selection, PCA and SMOTE.

All selectors use only the original training cases. Each 20-step window is summarised
by the window mean and (population) standard deviation of every raw variable; the
three NIBP variables are always kept. Selected subsets are then used with the same
Transformer classifier (classifier.py) and, for augmentation, a dedicated WGAN-GP (wgan.py).

    python baselines.py l1      # -> outputs/baselines/l1.json
    python baselines.py rf
    python baselines.py rfe
    python baselines.py pca     # 12 principal components, then trains the classifier
    python baselines.py smote   # -> outputs/baselines/smote/generated.npz (use with classifier.py --gan)
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import config as cfg
import data

SEED = 9876
OUT = cfg.OUTPUT_DIR / "baselines"
WIDTH = len(cfg.FEATURES)


# ---------------------------------------------------------------- window descriptors
def descriptors():
    """[mean(22) | std(22)] of the raw values of every training window, labels and case groups."""
    split = data.load_split()
    parts, labels, groups = [], [], []
    for number, case in enumerate(split["train"]):
        frame = data.read_case(case, [*cfg.FEATURES, "Hypotension"])
        raw = frame[cfg.FEATURES].to_numpy(dtype=np.float64)
        y = data.onset_labels(frame["Hypotension"].to_numpy())[cfg.PREDICTION_OFFSET_STEPS:]
        keep = y != cfg.EXCLUDED_LABEL
        windows = np.lib.stride_tricks.sliding_window_view(raw, cfg.LOOKBACK_STEPS, axis=0).transpose(0, 2, 1)[:len(y)]
        parts.append(np.concatenate([windows.mean(axis=1), windows.std(axis=1)], axis=1)[keep])
        labels.append(y[keep])
        groups.append(np.full(int(keep.sum()), number))
    return np.concatenate(parts), np.concatenate(labels), np.concatenate(groups)


def grouped_folds(y, groups):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(y), dtype=np.int8), y, groups))


def fit_checked(model, x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    return model


def ordered(indices) -> list[str]:
    """NIBP first, then the remaining variables in their original order."""
    rest = sorted(i for i in set(indices) if i not in cfg.BP_INDICES)
    return [cfg.FEATURES[i] for i in [*cfg.BP_INDICES, *rest]]


def logistic(c, penalty):
    options = dict(solver="liblinear", C=c, class_weight="balanced", max_iter=2000, tol=1e-4, random_state=SEED)
    if LogisticRegression().get_params().get("penalty", "deprecated") == "deprecated":   # scikit-learn >= 1.8
        options["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
    else:
        options["penalty"] = penalty
    return LogisticRegression(**options)


def hypo_f1(model, x, y):
    return f1_score(y, (model.predict_proba(x)[:, 1] > 0.5).astype(int), zero_division=0)


# ---------------------------------------------------------------- L1-penalised logistic regression
def select_l1(x, y, groups, grid=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """C by grouped 5-fold CV with the one-standard-error rule; keep variables with
    |beta_mean| + |beta_std| > 1e-5."""
    scores = {c: [] for c in grid}
    for train, valid in grouped_folds(y, groups):
        scaler = StandardScaler().fit(x[train])
        for c in grid:
            model = fit_checked(logistic(c, "l1"), scaler.transform(x[train]), y[train])
            scores[c].append(hypo_f1(model, scaler.transform(x[valid]), y[valid]))
    table = [{"C": c, "mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v)))}
             for c, v in sorted(scores.items())]
    best = max(table, key=lambda r: (r["mean"], -r["C"]))
    chosen = min((r for r in table if r["mean"] >= best["mean"] - best["se"]), key=lambda r: r["C"])["C"]
    model = fit_checked(logistic(chosen, "l1"), StandardScaler().fit_transform(x), y)
    importance = np.abs(model.coef_[0][:WIDTH]) + np.abs(model.coef_[0][WIDTH:])
    selected = [i for i in range(WIDTH) if importance[i] > 1e-5]
    return {"method": "l1", "C": chosen, "cv": table, "scores": importance.tolist(), "features": ordered(selected)}


# ---------------------------------------------------------------- random forest importance
def select_rf(x, y, groups=None):
    """Impurity importance of the mean and std descriptors; keep variables above the mean score."""
    model = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5, max_features="sqrt",
                                   class_weight="balanced_subsample", random_state=SEED, n_jobs=2)
    model.fit(StandardScaler().fit_transform(x), y)
    importance = model.feature_importances_[:WIDTH] + model.feature_importances_[WIDTH:]
    selected = [i for i in range(WIDTH) if importance[i] > importance.mean()]
    return {"method": "rf", "scores": importance.tolist(), "features": ordered(selected)}


# ---------------------------------------------------------------- recursive feature elimination (L2-LR)
def _elimination(x_train, y_train, x_valid=None, y_valid=None, minimum=4):
    """Remove one non-NIBP variable (both descriptors) at a time: the one with the smallest
    beta_mean^2 + beta_std^2 (ties -> lower index); the model is refitted at every step."""
    active, path = list(range(WIDTH)), []
    while len(active) >= minimum:
        columns = active + [i + WIDTH for i in active]
        model = fit_checked(logistic(1.0, "l2"), x_train[:, columns], y_train)
        coef = model.coef_[0]
        score = coef[:len(active)] ** 2 + coef[len(active):] ** 2
        row = {"count": len(active), "indices": list(active)}
        if x_valid is not None:
            row["hypo_f1"] = float(hypo_f1(model, x_valid[:, columns], y_valid))
        path.append(row)
        if len(active) == minimum:
            break
        removable = [i for i in active if i not in cfg.BP_INDICES]
        active.remove(min(removable, key=lambda i: (score[active.index(i)], i)))
    return path


def select_rfe(x, y, groups):
    """Number of variables (4-22) chosen by the best mean inner-validation F1 (ties -> fewer)."""
    scores: dict[int, list[float]] = {}
    for train, valid in grouped_folds(y, groups):
        scaler = StandardScaler().fit(x[train])
        for row in _elimination(scaler.transform(x[train]), y[train], scaler.transform(x[valid]), y[valid]):
            scores.setdefault(row["count"], []).append(row["hypo_f1"])
    table = [{"count": k, "mean": float(np.mean(v))} for k, v in sorted(scores.items())]
    count = min(table, key=lambda r: (-r["mean"], r["count"]))["count"]
    path = _elimination(StandardScaler().fit_transform(x), y, minimum=count)
    return {"method": "rfe", "count": count, "cv": table, "features": ordered(path[-1]["indices"])}


# ---------------------------------------------------------------- PCA (dimensionality-reduction baseline)
def pca_windows(n_components=12):
    """PCA over the 22 Min-Max-scaled variables at every time step, fitted on training windows only."""
    x, y = data.load("train", cfg.FEATURES)
    pca = PCA(n_components=n_components, svd_solver="covariance_eigh", whiten=False)
    pca.fit(x.reshape(-1, WIDTH).astype(np.float64))

    def project(a):
        out = np.empty((len(a), a.shape[1], n_components), dtype=np.float32)
        for start in range(0, len(a), 8192):
            chunk = a[start:start + 8192]
            out[start:start + len(chunk)] = pca.transform(chunk.reshape(-1, WIDTH).astype(np.float64)).reshape(
                len(chunk), a.shape[1], n_components)
        return out

    val, test = data.load("val", cfg.FEATURES), data.load("test", cfg.FEATURES)
    print("explained variance:", float(pca.explained_variance_ratio_.sum()))
    return (project(x), y), (project(val[0]), val[1]), (project(test[0]), test[1])


# ---------------------------------------------------------------- SMOTE (augmentation baseline)
def smote(features=cfg.SELECTED_FEATURES, k_neighbors=5):
    """Same number of synthetic positives as the WGAN, from flattened 20 x F windows."""
    from imblearn.over_sampling import SMOTE
    x, y = data.load("train", features)
    positives = int((y == 1).sum())
    sampler = SMOTE(sampling_strategy={1: 2 * positives}, k_neighbors=k_neighbors, random_state=SEED)
    resampled, _ = sampler.fit_resample(x.reshape(len(x), -1), y)
    generated = resampled[len(y):].reshape(positives, *x.shape[1:]).astype(np.float32)
    folder = OUT / "smote"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "generated.npz", X=generated, y=np.ones(positives, dtype=np.int64),
                        features=np.asarray(features))
    return folder / "generated.npz"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=["l1", "rf", "rfe", "pca", "smote"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.method in ("l1", "rf", "rfe"):
        result = {"l1": select_l1, "rf": select_rf, "rfe": select_rfe}[args.method](*descriptors())
        (OUT / f"{args.method}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(args.method, len(result["features"]), result["features"])
    elif args.method == "pca":
        import classifier
        train, val, test = pca_windows()
        classifier.run([f"PC{i + 1}" for i in range(12)], name="pca12_noaug", train=train, val=val, test=test)
    else:
        print(smote())
