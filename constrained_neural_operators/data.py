import torch

from constrained_neural_operators.constraints import VARIABLES, ShallowWaterConstraints
from constrained_neural_operators.grids import SphericalGrid


def trajectory_paths(path_template, seeds):
    """Trajectory files for the seeds in the half-open range `seeds = [first, last)`."""
    return [path_template.format(seed=seed) for seed in range(*seeds)]


def winds_converter(nlat, nlon, grid_type="gaussian", device="cpu"):
    """
    A function that converts states from (geopotential, relative vorticity, divergence), the variables the
    trajectories are stored in, to (geopotential, u, v). Works in double precision on `device`.
    """
    transforms = ShallowWaterConstraints(
        SphericalGrid(nlat, nlon, grid_type, dtype=torch.float64), lmax=nlat, mmax=nlat, dtype=torch.float64
    ).to(device)

    def convert(states):
        with torch.no_grad():
            return transforms.hvrtdiv2huv(states.to(device, torch.float64))

    return convert


def load_trajectories(
    path_template, seeds, num_spinup_steps=0, variables="vorticity_divergence", grid_type="gaussian", device="cpu"
):
    """
    Load trajectories as single-precision tensors of shape [T, C, H, W], without their first `num_spinup_steps`
    snapshots.

    The files hold (geopotential, relative vorticity, divergence). With `variables="winds"` the trajectories are
    converted to (geopotential, u, v), on `device`, and returned on the CPU like the others.
    """
    if variables not in VARIABLES:
        raise ValueError(f"Unknown variables '{variables}', expected one of {VARIABLES}")
    convert = None
    trajectories = []
    for path in trajectory_paths(path_template, seeds):
        trajectory = torch.load(path, weights_only=True)[num_spinup_steps:]
        if variables == "winds":
            convert = convert or winds_converter(*trajectory.shape[-2:], grid_type, device)
            trajectory = convert(trajectory).cpu()
        trajectories.append(trajectory.float())
    return trajectories


def channel_statistics(trajectories):
    """
    Mean and (unbiased) standard deviation of each channel over all trajectories, accumulated in double precision.

    Returns:
        tuple: Mean and standard deviation, each of shape [1, C, 1, 1]
    """
    count = 0
    total = 0.0
    total_sq = 0.0
    for traj in trajectories:
        traj = traj.double()
        count += traj.numel() // traj.shape[1]
        total = total + traj.sum(dim=(0, 2, 3))
        total_sq = total_sq + (traj**2).sum(dim=(0, 2, 3))
    mean = total / count
    var = (total_sq - count * mean**2) / (count - 1)
    return mean.float().view(1, -1, 1, 1), var.sqrt().float().view(1, -1, 1, 1)


def change_statistics(trajectories):
    """
    Standard deviation of the change of each channel from one snapshot to the next, over all trajectories.

    Returns:
        torch.Tensor: Shape [1, C, 1, 1]
    """
    return channel_statistics(trajectory[1:] - trajectory[:-1] for trajectory in trajectories)[1]


class Trajectories:
    """
    Standardized snapshots of several trajectories, held as one tensor.

    A sample consists of a snapshot and the `num_steps` snapshots that follow it in the same trajectory.

    Args:
        trajectories: List of tensors of shape [T, C, H, W]
        mean, std: Statistics used to standardize the data, each of shape [1, C, 1, 1]
        device: Device the samples are returned on
        on_device (bool): Hold the data on `device` as well. This is the fastest, but on a GPU the data then takes
            memory the model may need: 63 MB per trajectory of 160 six-hourly steps on the 128 x 256 grid. Otherwise
            the data is held in main memory and every batch is copied to `device`. The samples are the same.
    """

    def __init__(self, trajectories, mean, std, device="cpu", on_device=True):
        self.device = torch.device(device)
        storage = self.device if on_device else torch.device("cpu")
        self.lengths = [len(traj) for traj in trajectories]
        self.data = torch.empty(sum(self.lengths), *trajectories[0].shape[1:], device=storage)

        mean, std = mean.to(storage), std.to(storage)
        start = 0
        for traj in trajectories:
            self.data[start : start + len(traj)] = (traj.to(storage) - mean) / std
            start += len(traj)

    def sample_indices(self, num_steps):
        """Positions in `self.data` of all snapshots that are followed by `num_steps` others in their trajectory."""
        indices = []
        start = 0
        for length in self.lengths:
            indices.append(torch.arange(start, start + length - num_steps))
            start += length
        return torch.cat(indices)

    def batches(self, num_steps, batch_size, shuffle_seed=None, rank=0, world_size=1):
        """
        Split the samples into batches, given as lists of positions in `self.data`.

        Without `shuffle_seed` the samples are in order and the last batch may be smaller. With `shuffle_seed` they
        are shuffled and divided between `world_size` processes, of which this is number `rank`: every process must
        be given the same seed, and the remainder is dropped so that all of them get the same number of full batches.
        """
        indices = self.sample_indices(num_steps)
        if shuffle_seed is None:
            return list(indices.split(batch_size))

        generator = torch.Generator().manual_seed(shuffle_seed)
        indices = indices[torch.randperm(len(indices), generator=generator)]
        num_batches = len(indices) // (batch_size * world_size)
        return list(indices[rank::world_size][: num_batches * batch_size].split(batch_size))

    def get(self, indices, num_steps):
        """
        Returns:
            tuple: Inputs of shape [batch, C, H, W] and targets of shape [batch, num_steps, C, H, W]
        """
        indices = indices.to(self.data.device)
        x = self.data[indices]
        y = torch.stack([self.data[indices + step] for step in range(1, num_steps + 1)], dim=1)
        return x.to(self.device), y.to(self.device)
