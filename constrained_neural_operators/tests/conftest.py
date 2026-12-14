import pytest
import torch
from torch_harmonics.examples import ShallowWaterSolver

from constrained_neural_operators.solver import integrate, random_galewsky_initial_condition
from constrained_neural_operators.utils import setup_random_seed

NLAT, NLON, TRUNC = 32, 64, 21


@pytest.fixture(scope="session")
def trajectories():
    """Three short low-resolution shallow water trajectories, each of shape [13, 3, 32, 64] (6-hourly, 3 days)."""
    solver = ShallowWaterSolver(NLAT, NLON, 300, lmax=TRUNC + 1, mmax=TRUNC + 1, grid="legendre-gauss")
    result = []
    for seed in range(3):
        setup_random_seed(seed)
        result.append(integrate(solver, random_galewsky_initial_condition(solver), 3, 6))
    return result


@pytest.fixture(scope="session")
def data_dir(trajectories, tmp_path_factory):
    """Directory containing the trajectories as traj_seed{seed}.pt"""
    path = tmp_path_factory.mktemp("data")
    for seed, traj in enumerate(trajectories):
        torch.save(traj, path / f"traj_seed{seed}.pt")
    return path
