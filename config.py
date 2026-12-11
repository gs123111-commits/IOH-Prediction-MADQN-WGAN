"""Paths, variables and hyperparameters used in the manuscript experiments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"           # one CSV file per surgical case
SPLIT_FILE = ROOT / "data" / "splits.json"  # case-level train/val/test assignment
OUTPUT_DIR = ROOT / "outputs"

# ---------------------------------------------------------------- data
SPLIT_SEED = 8538
SPLIT_COUNTS = {"train": 361, "val": 52, "test": 103}   # 7:1:2 by case

SAMPLE_INTERVAL_SECONDS = 3
LOOKBACK_STEPS = 20          # 1-min observation window (X[i:i+20])
PREDICTION_OFFSET_STEPS = 40  # target y[i+40]: 1-min gap after the window
ONSET_LOOKBACK_STEPS = 100    # 5 min before onset (and the onset) -> label 1
MERGE_GAP_STEPS = 20          # hypotension flags separated by < 1 min are one episode
EXCLUDED_LABEL = 2            # post-onset hypotension, removed from the task

BP_FEATURES = ["NIBP_SBP", "NIBP_MBP", "NIBP_DBP"]
# 19 MADQN candidate variables followed by the three always-included NIBP variables.
FEATURES = [
    "PROPOFOL_CP", "PROPOFOL_CE", "PROPOFOL_CT", "PROPOFOL_RATE", "PROPOFOL_VOL",
    "REMIFENTANIL_CP", "REMIFENTANIL_CE", "REMIFENTANIL_CT", "REMIFENTANIL_RATE", "REMIFENTANIL_VOL",
    "AMB_PRES", "ETCO2", "PLETH_SPO2", "HR", "MV", "PIP", "CO2", "COMPLIANCE", "EVENT",
    *BP_FEATURES,
]
CANDIDATES = FEATURES[:19]
BP_INDICES = [FEATURES.index(name) for name in BP_FEATURES]  # [19, 20, 21]

# Classifier/GAN input order puts the NIBP variables first.
ALL_FEATURES = [*BP_FEATURES, *CANDIDATES]
# Feature subset selected by MADQN in the manuscript (model input order: BP first).
SELECTED_FEATURES = ["NIBP_SBP", "NIBP_MBP", "NIBP_DBP", "PROPOFOL_VOL", "HR", "PIP", "CO2", "COMPLIANCE"]

# ---------------------------------------------------------------- MADQN
MADQN = dict(
    seed=2027,              # seed of the reported selection run
    importance_seed=9876,   # random_state of mutual_info_classif
    episodes=1000,
    epsilon=0.5, epsilon_decay=0.995, warmup_episodes=64,
    replay_size=200, replay_batch=64, gamma=0.99, target_update=100,
    q_learning_rate=1e-3,
    # Transformer reward model trained on the candidate subset at each episode
    reward_heads=3, reward_ffn=256, reward_dropout=0.5, reward_learning_rate=1e-2,
    reward_epochs=50, reward_batch=512,
)

# ---------------------------------------------------------------- WGAN-GP
WGAN = dict(
    seed=9876, iterations=80000, batch_size=256, n_critic=7,
    penalty=10.0, learning_rate=1e-4,
    # N synthetic positives are added to the N real training positives.
)

# ---------------------------------------------------------------- classifier
CLASSIFIER = dict(num_heads=4, feedforward_dim=256, dropout=0.1, activation="relu", learning_rate=1e-3)
TRAINING = dict(
    seed=9876, batch_size=128, max_epochs=200, threshold=0.5,
    early_stopping_patience=10, reduce_lr_patience=5, reduce_lr_factor=0.2, min_lr=1e-6,
)
# Validation-only random search (50 candidates incl. the baseline below).
SEARCH_SPACE = {
    "num_heads": [2, 4, 6, 8],
    "feedforward_dim": [64, 128, 256, 512],
    "dropout": [0.1, 0.2, 0.3],
    "activation": ["relu", "gelu"],
    "learning_rate": [1e-2, 1e-3, 1e-4],
}
SEARCH_BASELINE = dict(num_heads=6, feedforward_dim=64, dropout=0.1, activation="relu", learning_rate=1e-2)
SEARCH = dict(trials=50, seed=9876)
