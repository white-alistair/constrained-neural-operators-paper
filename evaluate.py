"""
Evaluate autoregressive forecasts of one or more models on held-out trajectories.

For every model and every initial condition this computes the relative L2 error at each lead time (as defined in the
training loss, and separately for each channel), and the relative change of the conserved quantities (mass, angular
momentum, energy) since the initial condition.
The same diagnostics are computed for the ground truth.
With `--example-seed`, the states of one forecast are saved as well, for plotting.

Example (step 3 of README.md):
    python evaluate.py \\
        --checkpoints artifacts/checkpoints/finetune_unconstrained.ckpt \\
            artifacts/checkpoints/finetune_constrained.ckpt \\
        --names unconstrained constrained --constrained false true \\
        --path-template "data/test/galewsky_gaussian_T85_128x256_120days_seed{seed}.pt" \\
        --seeds 800 1000 --num-spinup-steps 80 --num-steps 400 --batch-size 10 \\
        --example-seed 800 --example-steps 80 160 240 320 400 \\
        --out artifacts/results/test_100days.pt
"""

import argparse

import torch

from constrained_neural_operators.constraints import ShallowWaterConstraints
from constrained_neural_operators.data import trajectory_paths
from constrained_neural_operators.grids import SphericalGrid
from constrained_neural_operators.metrics import channel_relative_l2_errors, conserved_quantities, relative_l2_error
from constrained_neural_operators.models import load_model


def parse_bool(value):
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError(f"Expected true or false, got '{value}'")
    return value.lower() == "true"


def parse_args(args=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Checkpoints of the models to evaluate")
    parser.add_argument("--names", nargs="+", required=True, help="A name for each model")
    parser.add_argument(
        "--constrained",
        nargs="+",
        type=parse_bool,
        required=True,
        help="Per model: enforce the constraints (true/false)",
    )
    parser.add_argument("--path-template", required=True, help="Trajectory files, with a {seed} placeholder")
    parser.add_argument("--seeds", nargs=2, type=int, required=True, help="Range of seeds [first, last) to evaluate on")
    parser.add_argument("--num-spinup-steps", type=int, default=0, help="Snapshots to drop from each trajectory")
    parser.add_argument("--num-steps", type=int, default=20, help="Number of autoregressive steps per forecast")
    parser.add_argument(
        "--stride", type=int, default=None, help="Snapshots between initial conditions (default: no overlap)"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--example-seed",
        type=int,
        default=None,
        help="Also save the states of the first forecast from this trajectory, of the models and of the ground truth",
    )
    parser.add_argument(
        "--example-steps", nargs="+", type=int, default=[], help="The lead times, in steps, of the states to save"
    )
    parser.add_argument("--out", required=True, help="Where to save the results")
    args = parser.parse_args(args)

    if not len(args.checkpoints) == len(args.names) == len(args.constrained):
        parser.error("--checkpoints, --names and --constrained must have the same number of entries")
    if args.example_seed is not None:
        if args.example_seed not in range(*args.seeds):
            parser.error("--example-seed is not among the seeds to evaluate on")
        if not args.example_steps or not all(1 <= step <= args.num_steps for step in args.example_steps):
            parser.error("--example-seed needs --example-steps between 1 and the number of steps")
    return args


def prepare_model(checkpoint, constrained, num_steps, device):
    net = load_model(checkpoint, device)
    net.num_steps = num_steps
    if constrained:
        # The reference state of the constraints is the input of each forward call, i.e. the initial condition
        net.init_constraints(device)
    return net


def summarize(results, lead_steps):
    """Print mean errors, and errors relative to the first model with a bootstrap confidence interval."""
    names = results["names"]
    seeds = results["seeds"]
    errors = results["errors"]

    print(f"\n{len(seeds)} forecasts from {len(seeds.unique())} trajectories")
    print(f"{'lead':>6}" + "".join(f"{name:>22}" for name in names))
    for step in lead_steps:
        print(f"{step:>6}" + "".join(f"{errors[name][:, step - 1].mean().item():>22.5f}" for name in names))

    if len(names) > 1:
        # Forecasts from the same trajectory are correlated, so trajectories are resampled as a whole
        generator = torch.Generator().manual_seed(0)
        unique = seeds.unique()
        per_trajectory = {name: torch.stack([errors[name][seeds == s].mean(dim=0) for s in unique]) for name in names}
        samples = torch.randint(len(unique), (2000, len(unique)), generator=generator)

        print(f"\nMean error relative to '{names[0]}' (95% bootstrap interval over trajectories)")
        for step in lead_steps:
            line = f"{step:>6}"
            base = per_trajectory[names[0]][:, step - 1]
            for name in names[1:]:
                other = per_trajectory[name][:, step - 1]
                ratios = other[samples].mean(dim=1) / base[samples].mean(dim=1)
                low, high = torch.quantile(ratios, torch.tensor([0.025, 0.975])).tolist()
                line += f"   {name}: {(other.mean() / base.mean()).item():.4f} [{low:.4f}, {high:.4f}]"
            print(line)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_steps = args.num_steps
    stride = args.stride or num_steps

    nets = [
        prepare_model(checkpoint, constrained, num_steps, device)
        for checkpoint, constrained in zip(args.checkpoints, args.constrained, strict=True)
    ]
    nlat, nlon = nets[0].img_size
    grid_type = nets[0].grid_type
    variables = nets[0].variables
    if any(net.variables != variables for net in nets):
        raise ValueError("The models predict different variables, so their errors cannot be compared here")
    grid = SphericalGrid(nlat, nlon, grid_type).to(device)

    # Errors of all models are measured in the standardization of the first model
    mean = nets[0].data_mean.to(device)
    std = nets[0].data_std.to(device)

    # Diagnostics of the conserved quantities, evaluated in double precision on physical fields
    diagnostics = ShallowWaterConstraints(
        SphericalGrid(nlat, nlon, grid_type, dtype=torch.float64),
        lmax=nlat,
        mmax=nlat,
        variables=variables,
        dtype=torch.float64,
    ).to(device)

    def relative_change(states):
        """Relative change of the conserved quantities with respect to the first state, [batch, time - 1, 3]"""
        values = conserved_quantities(diagnostics, states.double())
        return values[:, 1:] / values[:, :1] - 1

    paths = trajectory_paths(args.path_template, args.seeds)
    seeds = range(*args.seeds)

    results = {
        "names": args.names,
        "checkpoints": args.checkpoints,
        "constrained": args.constrained,
        "variables": variables,
        "num_steps": num_steps,
        "num_spinup_steps": args.num_spinup_steps,
        "constraint_names": list(diagnostics.constraint_names),
        "seeds": [],
        "start_indices": [],
        "errors": {name: [] for name in args.names},
        "channel_errors": {name: [] for name in args.names},
        "violations": {name: [] for name in ["truth", *args.names]},
    }
    if args.example_seed is not None:
        # Physical states at the lead times `steps`, [len(steps), 3, nlat, nlon] for the truth and for each model
        results["example"] = {"seed": args.example_seed, "steps": args.example_steps, "states": {}}

    for seed, path in zip(seeds, paths, strict=True):
        # Kept in double precision, in which the data were generated, for the diagnostics of the truth
        trajectory = torch.load(path, weights_only=True)[args.num_spinup_steps :]
        if variables == "winds":
            # The files hold vorticity and divergence
            with torch.no_grad():
                trajectory = diagnostics.hvrtdiv2huv(trajectory.to(device)).cpu()
        starts = torch.arange(0, len(trajectory) - num_steps, stride)
        results["seeds"].append(torch.full_like(starts, seed))
        results["start_indices"].append(starts + args.num_spinup_steps)

        for batch_starts in starts.split(args.batch_size):
            # Windows of num_steps + 1 consecutive physical states, [batch, num_steps + 1, 3, nlat, nlon]
            windows = torch.stack([trajectory[i : i + num_steps + 1] for i in batch_starts.tolist()]).to(device)
            results["violations"]["truth"].append(relative_change(windows).cpu())
            windows = windows.float()
            target = (windows[:, 1:] - mean) / std
            is_example = seed == args.example_seed and batch_starts[0] == 0
            if is_example:
                results["example"]["states"]["truth"] = windows[0, args.example_steps].cpu()

            for name, net in zip(args.names, nets, strict=True):
                net_mean, net_std = net.data_mean.to(device), net.data_std.to(device)
                with torch.inference_mode():
                    prediction = net((windows[:, 0] - net_mean) / net_std) * net_std + net_mean
                states = torch.cat((windows[:, :1], prediction), dim=1)
                prediction = (prediction - mean) / std
                results["errors"][name].append(relative_l2_error(grid, prediction, target).cpu())
                results["channel_errors"][name].append(channel_relative_l2_errors(grid, prediction, target).cpu())
                results["violations"][name].append(relative_change(states).cpu())
                if is_example:
                    results["example"]["states"][name] = states[0, args.example_steps].cpu()

        print(f"seed {seed}: {len(starts)} forecasts", flush=True)

    results["seeds"] = torch.cat(results["seeds"])
    results["start_indices"] = torch.cat(results["start_indices"])
    for key in ("errors", "channel_errors", "violations"):
        results[key] = {name: torch.cat(values) for name, values in results[key].items()}

    torch.save(results, args.out)
    summarize(results, lead_steps=sorted({1, 2, 4, num_steps} & set(range(1, num_steps + 1))))
    return results


if __name__ == "__main__":
    main(parse_args())
