"""End-to-end run of the proposed method and the manuscript's comparison experiments.

    python run_pipeline.py              # proposed model only
    python run_pipeline.py --all        # also every comparison in the manuscript tables

Steps (proposed):
  1. data.py        onset labels, case split, train-only Min-Max scaling, 20-step windows
  2. madqn.py       MADQN feature selection (F1 + MI + |COR| reward)
  3. wgan.py        CNN-Transformer WGAN-GP (lambda = 10) on the selected features
  4. classifier.py  Transformer classifier on real + generated training windows
  5. evaluate.py    test metrics, ROC/PR, calibration, alarm burden
"""
from __future__ import annotations

import argparse
import json

import baselines
import classifier
import config as cfg
import data
import evaluate
import madqn
import wgan


def main(run_all: bool, search: bool) -> None:
    data.prepare()

    selection = madqn.run("f1_mi_cor")
    features = selection["selected_features"]
    if features != cfg.SELECTED_FEATURES:
        print("Note: this run selected", features, "; the manuscript subset is", cfg.SELECTED_FEATURES)

    generated = wgan.run(features)
    classifier.run(features, generated, name="proposed", search=search)
    evaluate.report(cfg.OUTPUT_DIR / "classifier" / "proposed", alarms=True)
    if not run_all:
        return

    # Table: effect of feature selection and augmentation
    classifier.run(cfg.ALL_FEATURES, name="all22_noaug")
    classifier.run(cfg.ALL_FEATURES, wgan.run(cfg.ALL_FEATURES), name="all22_aug")
    classifier.run(features, name="madqn_noaug")
    baselines.OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = baselines.pca_windows()
    classifier.run([f"PC{i + 1}" for i in range(12)], name="pca12_noaug", train=train, val=val, test=test)

    # Table: gradient-penalty coefficient and augmentation method
    classifier.run(features, wgan.run(features, penalty=1.0), name="madqn_aug_gp1")
    classifier.run(features, wgan.run(features, arch="transformer"), name="madqn_aug_transformer_only")
    classifier.run(features, baselines.smote(features), name="madqn_aug_smote")

    # Table: feature-selection methods (each with and without a dedicated WGAN-GP)
    x, y, groups = baselines.descriptors()
    for method, select in (("l1", baselines.select_l1), ("rf", baselines.select_rf), ("rfe", baselines.select_rfe)):
        result = select(x, y, groups)
        (baselines.OUT / f"{method}.json").write_text(json.dumps(result, indent=2) + "\n")
        subset = result["features"]
        classifier.run(subset, name=f"{method}_noaug")
        classifier.run(subset, wgan.run(subset, name=f"{method}_hybrid_gp10"), name=f"{method}_aug")

    # Table: reward components of MADQN
    for reward in ("f1_only", "f1_mi", "f1_cor"):
        subset = madqn.run(reward)["selected_features"]
        classifier.run(subset, name=f"{reward}_noaug")
        classifier.run(subset, wgan.run(subset, name=f"{reward}_hybrid_gp10"), name=f"{reward}_aug")

    # Paired case-block permutation tests (13 comparisons, Holm-corrected)
    root = cfg.OUTPUT_DIR / "classifier"
    pairs = [("proposed", o) for o in ("all22_noaug", "all22_aug", "madqn_noaug")]
    pairs += [("madqn_noaug", o) for o in ("l1_noaug", "rf_noaug", "f1_only_noaug", "f1_mi_noaug", "f1_cor_noaug")]
    pairs += [("proposed", o) for o in ("l1_aug", "rf_aug", "f1_only_aug", "f1_mi_aug", "f1_cor_aug")]
    rows = evaluate.compare_pairs([(root / a, root / b) for a, b in pairs])
    (cfg.OUTPUT_DIR / "permutation_tests.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="also run all comparison experiments")
    parser.add_argument("--search", action="store_true", help="select classifier settings by the 50-trial search")
    args = parser.parse_args()
    main(args.all, args.search)
