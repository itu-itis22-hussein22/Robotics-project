# Conformal Clearance Bounds for Human–Robot Collaboration

A robot working next to a person needs to know how close the person will come, and how far that prediction can be
trusted. This project extends [InteRACT](https://github.com/portal-cornell/interact) (Kedia et al., ICRA 2024), a
transformer that predicts human upper-body motion conditioned on the robot's goal. For a given robot motion, it
computes a **lower bound on the human–gripper distance over the next second** that holds with a chosen probability.

![Predicted clearance and its lower bound on one episode](comad_conformal/results/figures/example_trajectory.png)

*One Cart episode: true clearance, predicted clearance and the calibrated lower bound.*

## Method

1. **Predict.** InteRACT predicts 1 s of human motion from 1 s of history and the robot's goal.
2. **Measure.** The predicted clearance ĉ is the smallest distance between the gripper and the elbows and wrists.
3. **Calibrate.** Split conformal prediction gives a margin q for each task, using one random window per calibration
   episode because windows of the same episode are dependent.
4. **Decide.** The bound is L = ĉ − q. A motion is declared clear when L > 20 cm.

The evaluation is offline, on the human–robot part of the CoMaD dataset: 195 episodes with a Franka arm in three tasks
(Cabinet, Cart, Tabletop). It uses five train / calibration / test rotations and three training seeds.

| Setting | Robot information available to the predictor |
|---|---|
| P | The robot's recorded future path (plan known) |
| O | Constant-velocity extrapolation of the gripper (online) |
| O2 | A reach target of the task, inferred from the gripper's motion (online) |

## Results

InteRACT, α = 0.1 (target coverage 90%), mean over three training seeds. Every episode has equal weight.

| Metric | P | O | O2 |
|---|---|---|---|
| Coverage | 92.5% | 92.1% | 92.0% |
| Windows declared clear | 79.0% | 74.1% | 76.4% |
| Close encounters among windows declared clear | 0.4% | 0.4% | 0.5% |
| Early-warning average precision | 0.865 | 0.670 | 0.709 |
| Early-warning recall at 10% false alarms | 93% | 87% | 89% |

**Comparison with baselines**

- Joint-wise conformal safety zones declare only 53% of windows clear in P, with the same coverage target.
- The current human–gripper distance, used as a warning signal, reaches 64% recall at 10% false alarms.

**Ablations and additional analyses**

| Question | Finding |
|---|---|
| Does human–human pre-training help? | Yes. Final displacement error is 53.4 mm with it (30 epochs), and 68.9 mm (30 epochs) or 55.8 mm (100 epochs) without it. |
| Does the model use the robot's goal? | Weakly. A wrong goal raises the error from 53.4 to 55.7 mm. |
| How does the horizon matter? | At ⅓, ⅔ and 1 s, the bound declares 86, 82 and 79% of windows clear in P; zones declare 74, 68 and 53%. |
| Does the 20 cm threshold matter? | The bound declares more windows clear than zones at every threshold from 10 to 30 cm. |
| How much calibration data is needed? | At least 9 episodes per task at α = 0.1. More episodes mainly make the margin more stable. |
| Does an adaptive margin help? | No. It declares 78.2% of windows clear, against 79.0%. |

**Limitation.** The guarantee holds on average over the episodes of a task. In two of the four Cabinet goal clusters,
coverage is only 70–76%. Calibrating per goal cluster raises it to 91–93% when the robot's plan is known, and to
80–81% in setting O.

All results are in [`tables.md`](comad_conformal/results/tables.md), with plots in
[`figures/`](comad_conformal/results/figures/).

## Repository structure

```text
comad_conformal/
├── common/       constants, configuration and file handling
├── configs/      hyperparameters and seeds
├── data/         dataset download, windows and folds
├── models/       InteRACT setup, training and prediction
├── multihyp/     five-hypothesis prediction
├── conformal/    calibration, bounds, metrics and bootstrap
├── warning/      early-warning evaluation
├── scripts/      experiment, table and figure scripts
├── notebooks/    Google Colab runner
├── tests/        unit tests
└── results/      result files, tables and figures
```

## Installation

```bash
git clone https://github.com/itu-itis22-hussein22/Robotics-project.git
cd Robotics-project/comad_conformal
pip install -r requirements.txt
python -m pytest -q          # runs on CPU
```

## Reproducing the results

Training needs a GPU; a Colab or Kaggle T4 is enough. The default paths in `configs/default.yaml` assume that
`comad_conformal/` is at `/content/comad_conformal`; change them for any other location. Run from `comad_conformal/`:

```bash
# 1. Install InteRACT and its released checkpoints
python -m models.setup_interact --root /content/interact

# 2. Main experiments: data, training, calibration and evaluation
python scripts/run_all.py --steps extract train evaluate --train-seeds 0
python scripts/run_all.py --config configs/no_lpo.yaml --steps train evaluate --train-seeds 1 2
python scripts/run_all.py --config configs/extra_fold.yaml --steps train evaluate --train-seeds 0 1 2

# 3. Additional analyses and ablations
python scripts/run_extra.py --train-seeds 0 1 2
python scripts/run_ablations.py --train-seeds 0 1 2

# 4. Summary, tables and figures
python scripts/run_all.py --steps summary --fold-seeds 1 12345
python scripts/make_tables.py
python scripts/make_figures.py
```

| Configuration | Purpose |
|---|---|
| `default.yaml` | Main experiments with leave-participant-out training (seed 0), additional analyses and ablations |
| `no_lpo.yaml` | Main experiments without leave-participant-out training (seeds 1 and 2) |
| `extra_fold.yaml` | Second assignment of episodes to folds, InteRACT and constant velocity only |

The dataset is not included; the pipeline downloads the required CoMaD files. Seeds are fixed, but results can differ
slightly across GPUs and library versions.

## Trained models

The 15 main InteRACT models (5 rotations × 3 training seeds) are in `trained_models/` in the submission zip.
To reuse them, copy `trained_models/models` into the `out_dir` set in `configs/default.yaml`; the `train` step
then loads these models instead of training them (the marginal and alignment models are still trained).

All weights, including the models trained without human–human pre-training (2.7 GB), are also on
[Google Drive](https://drive.google.com/drive/folders/1bwtUQJOqeRX0N1JYtq29WG78QH2ewJsB):

| File | Content |
|---|---|
| `interact_trained_models.zip` (308 MB) | The 15 main models: 5 rotations × 3 training seeds |
| `interact_scratch_models.zip` (2.7 GB) | Models trained without human–human pre-training, with checkpoints every 15 epochs and the best epoch |

## Team

YZV406E Robotics, Istanbul Technical University, Fall 2026.

| Member | Main responsibility |
|---|---|
| Ayah A M Hussein | Data pipeline, model training and prediction |
| Emin Acar | Conformal calibration and statistical evaluation |
| Gokturk Batin Dervisoglu | Multi-hypothesis prediction and early warning |

AI assistants were used for code development, running experiments and editing text.

## Reference

K. Kedia, A. Bhardwaj, P. Dan and S. Choudhury, "InteRACT: Transformer Models for Human Intent Prediction Conditioned
on Robot Actions," *IEEE International Conference on Robotics and Automation (ICRA)*, 2024.
