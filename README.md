# Constrained Neural Operators

A method for enforcing conservation laws as hard constraints in neural operators,
applied here to the shallow water equations on the sphere.
This work was done during a research visit to Caltech in 2024.

## Setup

```bash
uv sync
git lfs install
git lfs pull
```

## Reproducing the paper

| Step | Command | 
|---|---|
| 1. Generate the data | `generate_data.py` |
| 2. Train the models | `train.py` |
| 3. Evaluate the models on the test set | `evaluate.py` |
| 4. Make the figures | `make_figures.py` |

The checkpoints and evaluation results are included in the repository, so steps 3 and 4 can be run without their respective previous steps.
Both still need test data from step 1: step 3 all 200 trajectories, step 4 only one trajectory.

### 1. Generate the data

`generate_data.py` integrates the unforced shallow water equations with the spectral solver of torch-harmonics (T85,
128 x 256 Gaussian grid, 6-hourly snapshots), one trajectory per seed. The seed sets the initial condition: a Galewsky
jet with random jet speed, perturbation amplitude and mean depth.

```bash
# 750 trajectories for training (seeds 0-749) and 50 for validation (750-799), 60 days each
uv run python generate_data.py --sim-days 60 --start-seed 0 --end-seed 800 --out-dir data/train

# 200 trajectories for testing (seeds 800-999), 120 days each
uv run python generate_data.py --sim-days 120 --start-seed 800 --end-seed 1000 --out-dir data/test
```

The first 20 days of each trajectory are discarded. That leaves 40
days of each training trajectory, and 100 days of each test trajectory.

### 2. Train the models
This step requires a node with 4 GPUs.
```bash
# train.py does not overwrite existing checkpoints, so remove the ones that ship with the repository first
rm artifacts/checkpoints/*.ckpt

uv run torchrun --nproc_per_node=4 train.py configs/pretrain.yaml                 # 1 step, no constraints, 150 epochs
uv run torchrun --nproc_per_node=4 train.py configs/finetune_unconstrained.yaml   # 4 steps, no constraints, 5 epochs
uv run torchrun --nproc_per_node=4 train.py configs/finetune_constrained.yaml     # 4 steps, with constraints, 5 epochs
```

### 3. Evaluate the models on the test set

`evaluate.py` makes one 100-day forecast (400 steps) with each model for each of the 200 test trajectories.

```bash
uv run python evaluate.py \
    --checkpoints artifacts/checkpoints/finetune_unconstrained.ckpt artifacts/checkpoints/finetune_constrained.ckpt \
    --names unconstrained constrained --constrained false true \
    --path-template "data/test/galewsky_gaussian_T85_128x256_120days_seed{seed}.pt" --seeds 800 1000 \
    --num-spinup-steps 80 --num-steps 400 --batch-size 10 \
    --example-seed 800 --example-steps 80 160 240 320 400 \
    --out artifacts/results/test_100days.pt
```

The runtime of a 100-day rollout with and without the constraint layer, the second table of the paper, is measured
separately. This needs a GPU and the test trajectories for seeds 800 and 801:

```bash
uv run python time_rollout.py
```

### 4. Make the figures

This step needs a LaTeX installation.

```bash
uv run python make_figures.py
```
