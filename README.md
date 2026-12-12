# IOH-Prediction-MADQN-WGAN

Code for **"Real-Time Anesthesia Complication Prediction Using Deep Q-Networks and Transformer WGANs"**.

The method predicts the onset of intraoperative hypotension (IOH) from routinely recorded
non-invasive monitoring and anesthesia data, using a 1-min observation window and a 1-min prediction gap.

1. **Feature selection.** Multi-agent DQN (MADQN) with a reward that combines validation F1, mutual information (MI) and correlation with NIBP (COR).
2. **Augmentation.** CNN-Transformer WGAN-GP that generates minority-class (hypotension onset) windows.
3. **Prediction.** Transformer-encoder classifier.

## Repository layout

| File | Contents |
|---|---|
| `config.py` | Paths, variables, and every hyperparameter used in the manuscript |
| `data.py` | Onset labelling, case-level split, train-only Min-Max scaling, 20-step windows |
| `models.py` | Transformer encoder/classifier, MADQN Q-network and reward model, WGAN-GP generators and critics |
| `madqn.py` | MI/COR reward weights and MADQN feature selection (including reward ablations) |
| `wgan.py` | WGAN-GP training and generation (CNN-Transformer or Transformer-only, any λ) |
| `classifier.py` | Classifier training, 50-trial validation-only random search, test prediction |
| `baselines.py` | L1-LR, RF and RFE-LR feature selection, PCA, SMOTE |
| `evaluate.py` | Window metrics, ROC/PR, calibration, event-level alarm burden, paired case-block permutation tests |
| `run_pipeline.py` | End-to-end run of the proposed method (and, with `--all`, every comparison) |

## Data

The de-identified dataset of 516 surgical cases is included in `data/raw/` (`1.csv` … `516.csv`), one CSV file per case.
The file name (without `.csv`) is used as the case ID.
Patient identifiers were removed, and the date was removed from the timestamp, so `Time` holds only the time of day (HH:MM:SS).
Each file contains 3-second records with these columns:

```
Time         # time of day (HH:MM:SS); not used by the models
NIBP_SBP, NIBP_MBP, NIBP_DBP,
PROPOFOL_CP, PROPOFOL_CE, PROPOFOL_CT, PROPOFOL_RATE, PROPOFOL_VOL,
REMIFENTANIL_CP, REMIFENTANIL_CE, REMIFENTANIL_CT, REMIFENTANIL_RATE, REMIFENTANIL_VOL,
AMB_PRES, ETCO2, PLETH_SPO2, HR, MV, PIP, CO2, COMPLIANCE,
EVENT        # surgical phase 0-4
Hypotension  # 1 if MAP < 65 mmHg for at least 1 min, else 0
Hypertension, label  # stored in the source files; not used by the models
```

`data/splits.json` lists the case IDs in the training (361), validation (52) and test (103) sets.
If the file is missing, a random case-level split with seed 8538 is created.

### Labelling and samples

- **Episodes.** Hypotension flags separated by less than 1 min are merged into one episode.
- **Labels.** For each episode, the onset and the preceding 5 min are labelled 1. The remaining hypotensive records of the episode are labelled 2 and excluded.
- **Samples.** Each sample uses records *t* … *t*+19 as input (1 min) and the label at *t*+40 as the target (after a 1-min gap).
- **Scaling.** Min-Max parameters are estimated on the training cases only.

## Usage

```bash
pip install -r requirements.txt

python data.py                         # 1. windows -> outputs/windows/
python madqn.py                        # 2. feature selection -> outputs/madqn/f1_mi_cor/summary.json
python wgan.py                         # 3. augmentation -> outputs/wgan/selected_hybrid_gp10/generated.npz
python classifier.py --gan outputs/wgan/selected_hybrid_gp10/generated.npz --name proposed
python evaluate.py outputs/classifier/proposed --alarms

python run_pipeline.py --all           # or: everything above plus all comparison experiments
```

By default, `wgan.py` and `classifier.py` use the feature subset reported in the manuscript
(`config.SELECTED_FEATURES`: NIBP_SBP, NIBP_MBP, NIBP_DBP, PROPOFOL_VOL, HR, PIP, CO2, COMPLIANCE).

### Comparison experiments

| Manuscript table | Command |
|---|---|
| Feature selection / augmentation | `classifier.py --features all [--gan ...]`, `classifier.py` (no `--gan`), `baselines.py pca` |
| λ of WGAN-GP | `wgan.py --penalty 1` |
| Augmentation method | `baselines.py smote`, `wgan.py --arch transformer` |
| Feature-selection methods | `baselines.py l1 / rf / rfe`, then `classifier.py --features <list>` and `wgan.py --features <list>` |
| Reward components | `madqn.py --reward f1_only / f1_mi / f1_cor` |
| Permutation tests | `evaluate.py <model> --compare <other models>` |

## Main settings

| Component | Setting |
|---|---|
| MADQN | 19 agents (NIBP always included). Q-network 128-64-2, Adam 1e-3, MSE loss. 1,000 episodes. ε = 0.5 × 0.995 per episode (random for the first 64). Replay buffer 200, sample 64, γ = 0.99. Target network synchronised every 100 episodes. Reward model: Transformer (3 heads, FFN 256, dropout 0.5, Adam 1e-2), ≤ 50 epochs. Seed 2027 |
| MI / COR | `mutual_info_classif` (k = 3); mean Pearson correlation with the three NIBP variables; training records only |
| WGAN-GP | λ = 10, 80,000 generator iterations, 7 critic updates per iteration, batch 256, Adam 1e-4. Synthetic positives = number of real positives (53,960) |
| Classifier | 4 heads, FFN 256, dropout 0.1, ReLU, Adam 1e-3, batch 128, ≤ 200 epochs. Balanced class weights. Lowest-validation-loss checkpoint. Early stopping 10, ReduceLROnPlateau (0.2, 5, min 1e-6). Threshold 0.5. Seed 9876 |

## Reproducibility notes

- The code was consolidated from the original experiment scripts. Its numerics were checked against those scripts:
  - Identical windows (validation/test).
  - Identical model initialisations and outputs.
  - Identical WGAN-GP losses and samples, and an identical MADQN trajectory on a reduced run.
- GPU training is not bit-for-bit deterministic across hardware and library versions, so re-runs can differ slightly from the reported numbers.
- The reported experiments were run on an NVIDIA H200 GPU with the package versions in `requirements.txt`.
