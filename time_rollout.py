"""
Time of a 100-day rollout (400 steps) of the unconstrained and of the constrained model on one GPU: the runtime table
of the paper.

    python time_rollout.py [--checkpoints UNCONSTRAINED CONSTRAINED] [--path-template TEMPLATE] [--num-steps STEPS]

The rollouts start from states of two test trajectories. They are timed for a single forecast and for a batch of 16
forecasts, after one warm-up call. Takes about five minutes.
"""

import argparse
import time

import torch

from constrained_neural_operators.constraints import ShallowWaterConstraints
from constrained_neural_operators.grids import SphericalGrid
from constrained_neural_operators.models import load_model

NUM_SPINUP_STEPS = 80


def timed(function, repeats, warmup=1):
    """Times of `repeats` calls in milliseconds, after `warmup` calls."""
    for _ in range(warmup):
        function()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return torch.tensor(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time of a rollout with and without the constraint layer")
    parser.add_argument(
        "--checkpoints",
        nargs=2,
        default=[
            "artifacts/checkpoints/finetune_unconstrained.ckpt",
            "artifacts/checkpoints/finetune_constrained.ckpt",
        ],
        help="The unconstrained and the constrained model",
    )
    parser.add_argument(
        "--path-template",
        default="data/test/galewsky_gaussian_T85_128x256_120days_seed{seed}.pt",
        help="Trajectory files, with a {seed} placeholder",
    )
    parser.add_argument("--num-steps", type=int, default=400, help="Number of autoregressive steps of the rollout")
    args = parser.parse_args()

    device = torch.device("cuda")
    print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    unconstrained = load_model(args.checkpoints[0], device)
    constrained = load_model(args.checkpoints[1], device)
    constrained.init_constraints(device)
    nlat, nlon = constrained.img_size
    diagnostics = ShallowWaterConstraints(
        SphericalGrid(nlat, nlon, constrained.grid_type, dtype=torch.float64),
        lmax=nlat,
        mmax=nlat,
        variables="winds",
        dtype=torch.float64,
    ).to(device)

    # 16 states from two test trajectories, every 20th snapshot after the spin-up, as physical (geopotential, u, v)
    states = []
    for seed in (800, 801):
        trajectory = torch.load(args.path_template.format(seed=seed), weights_only=True)[NUM_SPINUP_STEPS:]
        with torch.no_grad():
            states += [diagnostics.hvrtdiv2huv(trajectory[i].to(device)) for i in range(0, 160, 20)]
    mean, std = constrained.data_mean.to(device), constrained.data_std.to(device)
    x0 = ((torch.stack(states) - mean) / std).float()

    unconstrained.num_steps = constrained.num_steps = args.num_steps
    for batch, repeats in ((1, 10), (16, 5)):
        x = x0[:batch]
        print(f"\nRollout of {args.num_steps} steps, batch of {batch}", flush=True)
        with torch.inference_mode():
            base = timed(lambda x=x: unconstrained(x), repeats)
            layer = timed(lambda x=x: constrained(x), repeats)
        for label, times in (("no constraints", base), ("with the constraint layer", layer)):
            print(
                f"  {label:28s} whole rollout {times.mean() / 1e3:.3f} s (sd {times.std() / 1e3:.3f}, "
                f"min {times.min() / 1e3:.3f}); per step {times.mean() / args.num_steps:.3f} ms"
                + ("" if times is base else f"   {100 * (times.mean() / base.mean() - 1):+.1f}%"),
                flush=True,
            )
