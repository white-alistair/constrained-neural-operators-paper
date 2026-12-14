"""
Figures and numbers of the experiments section of the paper, from the evaluation of the two models on the test set.

    python make_figures.py [--results FILE] [--checkpoint FILE] [--trajectory FILE] [--out DIRECTORY]

Reads the results written by `evaluate.py` (README.md, step 3): one 100-day forecast (400 steps) from the end of the
spin-up of each test trajectory, by the unconstrained and by the constrained model, in this order. Writes
relative_improvement.pdf, constraint_norm.pdf, trajectory.pdf, forecast.pdf, correction.pdf and jacobian.pdf to the
output directory, and prints the rows of the table of errors and the numbers quoted in the text. jacobian.pdf is
typeset with LaTeX, which has to be installed.

Intervals are 95% bootstrap intervals of the ratio of mean errors, resampling the test trajectories.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import torch

from constrained_neural_operators.figures import plot_3x3_grid
from constrained_neural_operators.models import load_model

STEPS_PER_DAY = 4
COLUMN_WIDTH = 3.2  # inches
FULL_WIDTH = 6.67

plt.rcParams.update({"font.size": 8, "font.family": "STIXGeneral", "mathtext.fontset": "stix", "savefig.dpi": 300})


def trajectory_means(results, name):
    """Errors of one model averaged over the forecasts of each test trajectory, [trajectories, steps]"""
    seeds = results["seeds"]
    return torch.stack([results["errors"][name][seeds == seed].mean(dim=0) for seed in seeds.unique()]).double()


def relative_difference(results):
    """Mean errors of both models, and the error with constraints relative to without in percent, with interval"""
    unconstrained, constrained = results["names"]
    base, constrained = trajectory_means(results, unconstrained), trajectory_means(results, constrained)
    count = len(base)
    samples = torch.randint(count, (2000, count), generator=torch.Generator().manual_seed(0))
    difference = 100 * (constrained.mean(0) / base.mean(0) - 1)
    resampled = 100 * (constrained[samples].mean(1) / base[samples].mean(1) - 1)
    low, high = torch.quantile(resampled, torch.tensor([0.025, 0.975], dtype=resampled.dtype), dim=0)
    return base.mean(0), constrained.mean(0), difference, low, high


def scientific(value):
    """A number with three significant digits as LaTeX, for example $1.20 \\times 10^{-3}$"""
    mantissa, exponent = f"{float(value):.2e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def print_errors(results):
    print("Rows of the table of errors (three significant digits; * where the interval excludes zero)")
    base, constrained, difference, low, high = relative_difference(results)
    for step in (1, 2, 3, 4, 80, 160, 240, 320, 400):
        i = step - 1
        star = "*" if high[i] < 0 or low[i] > 0 else "\\phantom{*}"  # The phantom keeps the rows aligned
        lead = step / STEPS_PER_DAY
        print(
            f"  {step:3d} steps ({lead:g} {'day' if lead == 1 else 'days'}) & {scientific(base[i])} & "
            f"{scientific(constrained[i])} & ${difference[i]:+.2f}^{{{star}}}$ $[{low[i]:+.2f}, {high[i]:+.2f}]$"
            f"      (unrounded {base[i]:.6f}, {constrained[i]:.6f}; interval {low[i]:+.4f}, {high[i]:+.4f})"
        )
    days = np.arange(1, len(difference) + 1) / STEPS_PER_DAY
    best = int(difference.argmin())
    print(f"Largest reduction {difference[best]:+.2f}% [{low[best]:+.2f}, {high[best]:+.2f}] at day {days[best]:g}")
    excluded = (high < 0).numpy()
    print(f"  interval below zero at {excluded.sum()} of {len(excluded)} lead times; above zero at {(low > 0).sum()}")
    print("  days at which the interval includes zero: " + " ".join(f"{day:g}" for day in days[~excluded]))


def plot_relative_error(results, out):
    """Ratio of the mean errors with and without constraints (below 1: the constrained model is better)"""
    _, _, difference, low, high = relative_difference(results)
    days = np.arange(1, len(difference) + 1) / STEPS_PER_DAY
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.2), layout="constrained")
    ax.fill_between(days, 1 + low / 100, 1 + high / 100, alpha=0.3, label="95% bootstrap interval")
    ax.plot(days, 1 + difference / 100, label="Constrained / Unconstrained")
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set_xlim(0, days[-1])
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + 0.3 * (top - bottom))  # Room for the legend above the interval
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Relative L2 Error")
    ax.legend(loc="upper left")
    fig.savefig(f"{out}/relative_improvement.pdf")


def plot_constraint_norm(results, out):
    """Norm of the relative changes of mass, angular momentum and energy since the initial state, mean over forecasts"""
    unconstrained, constrained = results["names"]
    days = np.arange(1, results["num_steps"] + 1) / STEPS_PER_DAY
    print(
        f"Mean absolute relative change after {results['num_steps']} steps ("
        + ", ".join(results["constraint_names"])
        + "), and largest over all forecasts and steps"
    )
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.2), layout="constrained")
    for name, label in ((constrained, "Constrained"), (unconstrained, "Unconstrained"), ("truth", "Reference solver")):
        violations = results["violations"][name]
        if name != "truth":  # The reference solver is quoted in the text only
            ax.semilogy(days, torch.linalg.vector_norm(violations, dim=-1).mean(dim=0), label=label)
        final = violations[:, -1].abs().mean(dim=0)
        print(
            f"  {label:17s} " + ", ".join(f"{value:.1e}" for value in final) + f"; largest {violations.abs().max():.1e}"
        )
    ax.set_xlim(0, days[-1])
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("$\\|h(u)\\|$")
    ax.legend(loc="center right")
    fig.savefig(f"{out}/constraint_norm.pdf")


def plot_trajectory(trajectory, lats, out, days=(0, 5, 10, 15)):
    """Vorticity of the example test trajectory: the initial condition and the jet breaking up"""
    vorticity = 1e4 * trajectory[[day * STEPS_PER_DAY for day in days], 1].numpy()
    lons = np.linspace(0, 360, vorticity.shape[-1], endpoint=False)
    limit = np.abs(vorticity).max()
    fig = plt.figure(figsize=(COLUMN_WIDTH, 3.72), layout="constrained")
    # Little space between the globes, but enough between the rows for the titles of the second row
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.05, wspace=0.0, hspace=0.0)
    axes = []
    for i, day in enumerate(days):
        ax = fig.add_subplot(2, 2, i + 1, projection=ccrs.Orthographic(central_longitude=90, central_latitude=30))
        image = ax.pcolormesh(
            lons,
            lats,
            vorticity[i],
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            transform=ccrs.PlateCarree(),
            rasterized=True,
        )
        ax.set_title(f"Day {day}", pad=4)
        axes.append(ax)
    fig.colorbar(
        image, ax=axes, location="bottom", shrink=0.6, aspect=30, pad=0.02, label="Vorticity [$10^{-4}$ s$^{-1}$]"
    )
    fig.savefig(f"{out}/trajectory.pdf")


def plot_forecast(results, lats, out):
    """Zonal velocity of the example forecast: the ground truth, and both models at the same lead times"""
    example = results["example"]
    unconstrained, constrained = results["names"]
    rows = (("truth", "Ground truth"), (unconstrained, "Unconstrained"), (constrained, "Constrained"))
    velocity = [example["states"][name][:, 1].numpy() for name, _ in rows]  # The states are (geopotential, u, v)
    lons = np.linspace(0, 360, velocity[0].shape[-1], endpoint=False)
    limit = max(np.abs(fields).max() for fields in velocity)
    columns = len(example["steps"])
    fig = plt.figure(figsize=(FULL_WIDTH, 3 * (FULL_WIDTH - 0.9) / columns + 0.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.0, hspace=0.0)
    axes = []
    for i, (fields, (_, label)) in enumerate(zip(velocity, rows, strict=True)):
        for j, step in enumerate(example["steps"]):
            projection = ccrs.Orthographic(central_longitude=90, central_latitude=30)
            ax = fig.add_subplot(3, columns, i * columns + j + 1, projection=projection)
            image = ax.pcolormesh(
                lons,
                lats,
                fields[j],
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                transform=ccrs.PlateCarree(),
                rasterized=True,
            )
            if i == 0:
                ax.set_title(f"Day {step / STEPS_PER_DAY:g}", pad=4)
            if j == 0:
                ax.text(-0.06, 0.5, label, rotation=90, ha="right", va="center", transform=ax.transAxes)
            axes.append(ax)
    fig.colorbar(image, ax=axes, location="right", shrink=0.5, aspect=30, pad=0.02, label="Zonal velocity [m s$^{-1}$]")
    fig.savefig(f"{out}/forecast.pdf")


def example_prediction(checkpoint, trajectory, day=30):
    """
    The constraint layer of the constrained model and its standardized one-step prediction, before the layer is
    applied, from a state of the example test trajectory. The reference of the constraints is that state.
    """
    net = load_model(checkpoint, torch.device("cpu"))
    net.init_constraints(torch.device("cpu"))
    layer = net.constraints
    with torch.inference_mode():
        state = trajectory[day * STEPS_PER_DAY].unsqueeze(0)
        x = layer.standardize(layer.hvrtdiv2huv(state.float()))
        layer.set_reference(x)
        prediction = x + net.backbone(x * net.input_scale)
    return layer, prediction


def plot_correction(layer, prediction, out):
    """The correction c = Dh^+ h of the example prediction"""
    with torch.inference_mode():
        violation = layer.violation(prediction)[0]
        corrected = layer(prediction)
        correction = ((prediction - corrected) * layer.data_std)[0]
        remaining = layer.violation(corrected)[0]
        correction[0] /= layer.gravity  # Geopotential to height
    print("Correction example: relative violation before " + ", ".join(f"{value:.1e}" for value in violation))
    print("                                        after " + ", ".join(f"{value:.1e}" for value in remaining))

    lats = np.degrees(layer.grid.lats.numpy())
    lons = np.linspace(0, 360, correction.shape[-1], endpoint=False)
    fig = plt.figure(figsize=(FULL_WIDTH, 1.95), layout="constrained")
    for i, (title, unit) in enumerate((("$\\Delta h$", "mm"), ("$\\Delta u$", "mm/s"), ("$\\Delta v$", "mm/s"))):
        ax = fig.add_subplot(1, 3, i + 1, projection=ccrs.Orthographic(central_longitude=200, central_latitude=30))
        field = 1e3 * correction[i].numpy()
        limit = np.abs(field).max()
        image = ax.pcolormesh(
            lons, lats, field, cmap="RdBu_r", vmin=-limit, vmax=limit, transform=ccrs.PlateCarree(), rasterized=True
        )
        ax.set_title(title)
        fig.colorbar(image, ax=ax, shrink=0.9, label=unit)
        print(f"  {title} range {field.min():.3g} to {field.max():.3g} {unit}")
    fig.savefig(f"{out}/correction.pdf")


def plot_jacobian(layer, prediction, out):
    """
    The Jacobian Dh of the constraints (relative changes of mass, angular momentum and energy) at the example
    prediction, with respect to the grid-point values of height and winds
    """
    with torch.inference_mode():
        jacobian = layer.jacobian(layer.destandardize(prediction)).clone()
        jacobian[:, :, 0] *= layer.gravity  # Derivative with respect to height instead of geopotential
    for i, name in enumerate(layer.constraint_names):
        largest = ", ".join(f"{value:.2e}" for value in jacobian[0, i].abs().amax((-2, -1)))
        print(f"Jacobian of {name}: largest magnitudes (h, u, v) {largest}")
    with plt.rc_context():  # plot_3x3_grid sets its own style
        fig = plot_3x3_grid(
            layer.grid,
            jacobian,
            central_longitude=0.0,
            central_latitude=25.0,
            titles=[f"$\\partial {quantity} / \\partial {variable}$" for quantity in "MLE" for variable in "huv"],
            cmap="twilight_shifted",
        )
        fig.savefig(f"{out}/jacobian.pdf", dpi=600, bbox_inches="tight", pad_inches=0.015)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures and numbers of the experiments section of the paper")
    parser.add_argument("--results", default="artifacts/results/test_100days.pt", help="Results of evaluate.py")
    parser.add_argument(
        "--checkpoint", default="artifacts/checkpoints/finetune_constrained.ckpt", help="The constrained model"
    )
    parser.add_argument(
        "--trajectory",
        default="data/test/galewsky_gaussian_T85_128x256_120days_seed800.pt",
        help="The test trajectory shown in the examples",
    )
    parser.add_argument("--out", default="paper/figures", help="Directory to write the figures to")
    args = parser.parse_args()

    results = torch.load(args.results, map_location="cpu", weights_only=False)
    print(
        f"{len(results['seeds'])} forecasts of {results['num_steps']} steps, "
        f"{len(results['seeds'].unique())} trajectories"
    )
    print_errors(results)
    plot_relative_error(results, args.out)
    plot_constraint_norm(results, args.out)

    trajectory = torch.load(args.trajectory, weights_only=True)
    layer, prediction = example_prediction(args.checkpoint, trajectory)
    lats = np.degrees(layer.grid.lats.numpy())
    plot_trajectory(trajectory, lats, args.out)
    plot_forecast(results, lats, args.out)
    plot_correction(layer, prediction, args.out)
    plot_jacobian(layer, prediction, args.out)
