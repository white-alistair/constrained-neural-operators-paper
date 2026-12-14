import random

import pytest
import torch
from torch_harmonics.examples import ShallowWaterSolver

from constrained_neural_operators.constraints import ShallowWaterConstraints
from constrained_neural_operators.data import (
    Trajectories,
    change_statistics,
    channel_statistics,
    load_trajectories,
    trajectory_paths,
)
from constrained_neural_operators.grids import SphericalGrid
from constrained_neural_operators.solver import random_galewsky_initial_condition
from constrained_neural_operators.utils import setup_random_seed

LENGTHS = (10, 15, 12)
C, H, W = 3, 4, 8


@pytest.fixture
def raw():
    torch.manual_seed(0)
    return [torch.randn(length, C, H, W) for length in LENGTHS]


@pytest.fixture
def data(raw):
    return Trajectories(raw, torch.zeros(1, C, 1, 1), torch.ones(1, C, 1, 1))


def test_statistics_match_concatenated_data(raw):
    mean, std = channel_statistics(raw)
    all_data = torch.cat(raw)
    assert mean.shape == std.shape == (1, C, 1, 1)
    torch.testing.assert_close(mean.flatten(), all_data.mean(dim=(0, 2, 3)), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(std.flatten(), all_data.std(dim=(0, 2, 3)), atol=1e-6, rtol=1e-5)


def test_change_statistics(raw):
    """The scale of the change between consecutive snapshots, never taken across two trajectories."""
    changes = torch.cat([trajectory[1:] - trajectory[:-1] for trajectory in raw])
    std = change_statistics(raw)
    assert std.shape == (1, C, 1, 1)
    torch.testing.assert_close(std.flatten(), changes.std(dim=(0, 2, 3)), atol=1e-6, rtol=1e-5)


def test_trajectories_are_converted_to_winds(trajectories, data_dir):
    """Loaded as winds, the trajectories give back their vorticity and divergence, and they are barely divergent."""
    template = str(data_dir / "traj_seed{seed}.pt")
    stored = load_trajectories(template, [0, 2], num_spinup_steps=2)
    winds = load_trajectories(template, [0, 2], num_spinup_steps=2, variables="winds")
    assert [w.shape for w in winds] == [s.shape for s in stored] and winds[0].dtype == torch.float32
    torch.testing.assert_close(winds[0][:, 0], stored[0][:, 0])

    nlat, nlon = stored[0].shape[-2:]
    transforms = ShallowWaterConstraints(
        SphericalGrid(nlat, nlon, "gaussian", dtype=torch.float64), nlat, nlat, dtype=torch.float64
    )
    for wind, original in zip(winds, stored, strict=True):
        recovered = transforms.huv2hvrtdiv(wind.double())
        scale = original.double().abs().amax(dim=(0, 2, 3), keepdim=True)
        assert ((recovered - original.double()).abs() / scale).max() < 1e-4
    # The jet of the initial condition is some tens of metres per second
    assert 5 < winds[0][:, 1].abs().max() < 150


def test_data_is_standardized(raw):
    mean, std = torch.tensor([1.0, 2.0, 3.0]).view(1, C, 1, 1), torch.tensor([2.0, 3.0, 4.0]).view(1, C, 1, 1)
    data = Trajectories(raw, mean, std)
    torch.testing.assert_close(data.data, (torch.cat(raw) - mean) / std)


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_gpu)])
def test_samples_are_the_same_wherever_the_data_is_held(raw, device):
    mean, std = torch.tensor([1.0, 2.0, 3.0]).view(1, C, 1, 1), torch.tensor([2.0, 3.0, 4.0]).view(1, C, 1, 1)
    on_device = Trajectories(raw, mean, std, device)
    in_main_memory = Trajectories(raw, mean, std, device, on_device=False)
    assert on_device.data.device.type == device
    assert in_main_memory.data.device.type == "cpu"

    for indices in on_device.batches(num_steps=2, batch_size=4, shuffle_seed=0):
        for a, b in zip(on_device.get(indices, 2), in_main_memory.get(indices, 2), strict=True):
            assert a.device.type == b.device.type == device
            assert torch.equal(a, b)


@pytest.mark.parametrize("num_steps", [1, 2, 5])
def test_samples_never_cross_trajectories(raw, data, num_steps):
    indices = data.sample_indices(num_steps)
    assert len(indices) == sum(length - num_steps for length in LENGTHS)

    x, y = data.get(indices, num_steps)
    assert y.shape == (len(indices), num_steps, C, H, W)
    i = 0
    for traj in raw:
        for t in range(len(traj) - num_steps):
            assert torch.equal(x[i], traj[t])
            assert torch.equal(y[i], traj[t + 1 : t + num_steps + 1])
            i += 1


def test_ordered_batches_cover_every_sample_once(data):
    batches = data.batches(num_steps=2, batch_size=4)
    assert torch.equal(torch.cat(batches), data.sample_indices(2))
    assert all(len(batch) == 4 for batch in batches[:-1])


def test_shuffled_batches_are_split_between_processes(data):
    num_steps, batch_size, world_size = 1, 4, 2
    shards = [
        data.batches(num_steps, batch_size, shuffle_seed=7, rank=rank, world_size=world_size) for rank in range(2)
    ]

    # Every process gets the same number of full batches, and no sample is used twice in an epoch
    assert len(shards[0]) == len(shards[1]) == len(data.sample_indices(num_steps)) // (batch_size * world_size)
    assert all(len(batch) == batch_size for shard in shards for batch in shard)
    used = torch.cat([torch.cat(shard) for shard in shards])
    assert len(used.unique()) == len(used)
    assert set(used.tolist()) <= set(data.sample_indices(num_steps).tolist())

    # The order depends on the seed only
    again = data.batches(num_steps, batch_size, shuffle_seed=7, rank=0, world_size=world_size)
    assert all(torch.equal(a, b) for a, b in zip(shards[0], again, strict=True))
    other = data.batches(num_steps, batch_size, shuffle_seed=8, rank=0, world_size=world_size)
    assert not all(torch.equal(a, b) for a, b in zip(shards[0], other, strict=True))


def test_load_trajectories(raw, tmp_path):
    for seed, traj in enumerate(raw):
        torch.save(traj.double(), tmp_path / f"traj_seed{seed}.pt")
    template = str(tmp_path / "traj_seed{seed}.pt")

    assert trajectory_paths(template, [1, 3]) == [str(tmp_path / "traj_seed1.pt"), str(tmp_path / "traj_seed2.pt")]
    loaded = load_trajectories(template, [1, 3], num_spinup_steps=4)
    assert [len(traj) for traj in loaded] == [LENGTHS[1] - 4, LENGTHS[2] - 4]
    assert loaded[0].dtype == torch.float32
    assert torch.equal(loaded[0], raw[1][4:])


def test_mean_depth_of_the_initial_condition_is_drawn_on_its_own():
    """
    The mean depth is the third random number, whatever the jet: it is not left to the balance with the jet, which
    would lower it by the mean kinetic energy (some 10-20 m for these jets).
    """
    nlat, nlon = 32, 64
    solver = ShallowWaterSolver(nlat, nlon, 300, lmax=22, mmax=22, grid="legendre-gauss")
    weights = SphericalGrid(nlat, nlon, "gaussian", dtype=torch.float64).quad_weights.flatten()
    weights = (weights / weights.sum()).view(-1, 1) / nlon
    for seed in range(4):
        setup_random_seed(seed)
        geopotential = solver.spec2grid(random_galewsky_initial_condition(solver))[0]
        setup_random_seed(seed)
        random.uniform(70, 90), random.uniform(100, 140)
        expected = solver.havg + random.uniform(-10, 10)
        mean_depth = (geopotential * weights).sum() / solver.gravity
        assert abs(mean_depth - expected) < 1e-6
