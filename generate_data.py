import argparse
import os

import torch
from torch_harmonics.examples import ShallowWaterSolver

from constrained_neural_operators.solver import integrate, random_galewsky_initial_condition, solver_grid_name
from constrained_neural_operators.utils import setup_random_seed


def generate_data(args):
    """Generate trajectories of the unforced shallow water equations from random Galewsky initial conditions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # For a Gaussian grid, quadratic truncation is exact, (3/2) * T = n_lat
    # For an equiangular grid, cubic truncation is exact, 2 * T = n_lat
    dt = 60  # seconds
    swe_solver = ShallowWaterSolver(
        args.nlat, args.nlon, dt, lmax=args.trunc + 1, mmax=args.trunc + 1, grid=solver_grid_name(args.grid)
    ).to(device)

    os.makedirs(args.out_dir, exist_ok=True)

    for seed in range(args.start_seed, args.end_seed):
        path = os.path.join(
            args.out_dir,
            f"galewsky_{args.grid}_T{args.trunc}_{args.nlat}x{args.nlon}_{args.sim_days}days_seed{seed}.pt",
        )
        if os.path.exists(path):
            print(f"seed {seed}: {path} exists, skipping", flush=True)
            continue
        print(f"seed {seed}", flush=True)

        setup_random_seed(seed)
        u0 = random_galewsky_initial_condition(swe_solver)

        sol = integrate(swe_solver, u0, args.sim_days, args.dt_hours)

        # Write to a temporary file first so that a killed job never leaves a truncated trajectory behind
        torch.save(sol.cpu(), path + ".tmp")
        os.replace(path + ".tmp", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate shallow water trajectories from random initial conditions")
    parser.add_argument("--grid", type=str, default="gaussian", help="Grid (equiangular or gaussian)")
    parser.add_argument("--trunc", type=int, default=85, help="Maximum spherical harmonic degree")
    parser.add_argument("--nlat", type=int, default=128, help="Number of latitude points")
    parser.add_argument("--nlon", type=int, default=256, help="Number of longitude points")
    parser.add_argument("--sim-days", type=int, required=True, help="Number of simulation days")
    parser.add_argument("--dt-hours", type=int, default=6, help="Time between saved snapshots in hours")
    parser.add_argument("--start-seed", type=int, required=True, help="First seed (inclusive)")
    parser.add_argument("--end-seed", type=int, required=True, help="Last seed (exclusive)")
    parser.add_argument("--out-dir", type=str, default="data/swe", help="Directory to save trajectories to")

    generate_data(parser.parse_args())
