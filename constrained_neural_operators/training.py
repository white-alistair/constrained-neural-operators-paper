"""
Training loop.

Runs on a single device, or on several GPUs of one node when launched with torchrun:

    torchrun --nproc_per_node=4 train.py configs/<name>.yaml

In that case the effective batch size is `batch_size` times the number of processes.
"""

import datetime
import math
import os
import time
from dataclasses import dataclass

import torch
import wandb

from constrained_neural_operators.config import Config
from constrained_neural_operators.data import (
    Trajectories,
    change_statistics,
    channel_statistics,
    load_trajectories,
)
from constrained_neural_operators.grids import SphericalGrid
from constrained_neural_operators.models import build_model, model_state_dict
from constrained_neural_operators.utils import setup_random_seed

LOG_EVERY_N_STEPS = 50


@dataclass
class Distributed:
    """The role of this process in a (possibly distributed) training run."""

    rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self):
        return self.rank == 0


def setup_distributed():
    """Read the environment set by torchrun and join the process group. Without torchrun this is a single process."""
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if world_size > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")

    return Distributed(rank, world_size, device)


def average_gradients(parameters, world_size):
    """Replace the gradient of every parameter by its mean over all processes.

    This is what DistributedDataParallel is for, but it silently corrupts the gradients of complex parameters
    (torch 2.5.1): the imaginary parts are dropped and the real parts end up at the wrong entries. Nearly all weights
    of the SFNO are complex, so the gradients are exchanged here as real numbers instead.
    """
    for param in parameters:
        if param.grad is not None:
            grad = torch.view_as_real(param.grad) if param.is_complex() else param.grad
            torch.distributed.all_reduce(grad)
            grad /= world_size


def check_weights_in_sync(parameters):
    """Raise if the processes do not all hold the same weights.

    The weights are never exchanged: the processes stay in step only because they start equal and apply the same
    averaged gradients. Should that ever fail, training would go on with gradients from different models and only
    the first process's weights would be validated and saved, so it is checked once per epoch.
    """
    checksums = torch.stack([(torch.view_as_real(p) if p.is_complex() else p).double().sum() for p in parameters])
    lowest, highest = checksums.clone(), checksums.clone()
    torch.distributed.all_reduce(lowest, op=torch.distributed.ReduceOp.MIN)
    torch.distributed.all_reduce(highest, op=torch.distributed.ReduceOp.MAX)
    if not torch.equal(lowest, highest):
        raise RuntimeError("The weights of the processes have diverged")


def learning_rate(config, progress):
    """Learning rate after a fraction `progress` of the run: a cosine from the initial to the final value."""
    initial, final = config.learning_rate, config.final_learning_rate
    return final + 0.5 * (initial - final) * (1 + math.cos(math.pi * min(progress, 1.0)))


def relative_l2_loss(model, grid, x, y):
    """Relative L2 loss of the rollout from `x` against the targets `y` of shape [batch, steps, C, H, W]."""
    prediction = model(x)
    if prediction.shape != y.shape:
        # Without this check a mismatch in the number of steps would broadcast silently
        raise ValueError(f"Prediction has shape {tuple(prediction.shape)} but target has {tuple(y.shape)}")
    return grid.l2loss(prediction, y, relative=True)


@torch.no_grad()
def validate(net, grid, data, batch_size):
    """Mean loss over all samples of a dataset."""
    total, count = 0.0, 0
    for indices in data.batches(net.num_steps, batch_size):
        total += relative_l2_loss(net, grid, *data.get(indices, net.num_steps)).item() * len(indices)
        count += len(indices)
    return total / count


def train(config: Config, resume=False):
    """
    Train a model according to `config` and write its checkpoint to `{checkpoint_dir}/{name}.ckpt` after every epoch.

    With `resume`, a run that was interrupted continues after the last epoch it completed. The checkpoint holds
    everything that determines the rest of the run, so the result is the same as without the interruption.

    Returns:
        str: The path of the checkpoint
    """
    dist = setup_distributed()
    device = dist.device

    # Every process uses the same seed, so that all of them create the same initial model
    setup_random_seed(config.rng_seed)

    checkpoint_path = os.path.join(config.checkpoint_dir, f"{config.name}.ckpt")
    # The checkpoint to start from: that of this run if it was interrupted, otherwise that of an earlier run, if any
    start_checkpoint = None
    start_epoch = 0
    if os.path.exists(checkpoint_path):
        if not resume:
            raise FileExistsError(f"{checkpoint_path} exists. Choose another name, or remove it to train again.")
        start_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        # Parameters that were added after the checkpoint was written have their default values in it
        if Config(**start_checkpoint["config"]).as_dict() != config.as_dict():
            raise ValueError(f"The configuration of {checkpoint_path} differs from that of this run")
        start_epoch = start_checkpoint["epoch"]
    elif config.init_checkpoint:
        start_checkpoint = torch.load(config.init_checkpoint, map_location="cpu", weights_only=False)
        initial = Config(**start_checkpoint["config"])
        if (initial.variables, initial.data_scale) != (config.variables, config.data_scale):
            raise ValueError(f"{config.init_checkpoint} was trained on other variables or with another data scale")

    # The model is tied to the standardization of the data it was first trained on
    def load(seeds):
        return load_trajectories(
            config.path_template, seeds, config.num_spinup_steps, config.variables, config.grid_type, device
        )

    trajectories = load(config.train_seeds)
    if start_checkpoint:
        data_mean, data_std = start_checkpoint["data_mean"], start_checkpoint["data_std"]
        input_scale = start_checkpoint.get("input_scale")
    else:
        data_mean, data_std = channel_statistics(trajectories)
        input_scale = None
        if config.data_scale == "change":
            # The network still sees inputs of unit variance
            field_std, data_std = data_std, change_statistics(trajectories)
            input_scale = data_std / field_std
        elif config.data_scale != "field":
            raise ValueError(f"Unknown data scale '{config.data_scale}', expected 'field' or 'change'")
    train_data = Trajectories(trajectories, data_mean, data_std, device, config.data_on_device)
    del trajectories

    net = build_model(config.as_dict(), data_mean, data_std, input_scale).to(device)
    if start_checkpoint:
        net.load_state_dict(start_checkpoint["model"])
    net.num_steps = config.num_steps
    if config.constraints:
        net.init_constraints(device)

    # Every process starts from the same weights (same seed or same checkpoint) and applies the same averaged
    # gradients, so the weights stay identical without being exchanged. The buffers are constants (and the reference
    # state of the constraints, which is set in every forward pass).
    grid = SphericalGrid(config.nlat, config.nlon, config.grid_type).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if start_epoch > 0:
        optimizer.load_state_dict(start_checkpoint["optimizer"])
    del start_checkpoint

    run = None
    if dist.is_main:
        val_data = Trajectories(load(config.val_seeds), data_mean, data_std, device, config.data_on_device)
        os.makedirs(config.checkpoint_dir, exist_ok=True)

        num_parameters = sum(param.numel() * (2 if param.is_complex() else 1) for param in net.parameters())
        print("\n".join(f"{name}: {value}" for name, value in config.as_dict().items()))
        print(f"\nparameters: {num_parameters:,}")
        print(f"batch size: {config.batch_size} x {dist.world_size} processes")
        print(f"samples: {len(train_data.sample_indices(config.num_steps))} training, ", end="")
        print(f"{len(val_data.sample_indices(config.num_steps))} validation\n", flush=True)
        if start_epoch > 0:
            print(f"resuming after epoch {start_epoch - 1}", flush=True)

        if config.wandb:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run = wandb.init(
                name=config.name,
                id=f"{config.name}_{timestamp}",
                mode="offline",
                project=config.wandb_project,
                entity=config.wandb_entity,
                config={**config.as_dict(), "world_size": dist.world_size},
            )

    steps_per_epoch = len(train_data.sample_indices(config.num_steps)) // (config.batch_size * dist.world_size)
    global_step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, config.num_epochs):
        # Shuffling depends on the seed and the epoch only, and is the same in every process
        batches = train_data.batches(
            config.num_steps,
            config.batch_size,
            shuffle_seed=config.rng_seed * 100_000 + epoch,
            rank=dist.rank,
            world_size=dist.world_size,
        )

        epoch_start_time = time.time()
        loss_sum = 0.0
        for batch_idx, indices in enumerate(batches):
            lr = learning_rate(config, (epoch + batch_idx / len(batches)) / config.num_epochs)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            loss = relative_l2_loss(net, grid, *train_data.get(indices, config.num_steps))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in epoch {epoch}, batch {batch_idx}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if dist.world_size > 1:
                average_gradients(net.parameters(), dist.world_size)
            optimizer.step()

            global_step += 1
            if dist.is_main:
                loss_sum += loss.item()
                if run is not None and global_step % LOG_EVERY_N_STEPS == 0:
                    run.log({"train_rel_l2_loss": loss.item(), "epoch": epoch, "learning_rate": lr}, step=global_step)
        train_epoch_time = time.time() - epoch_start_time

        if dist.world_size > 1:
            check_weights_in_sync(net.parameters())

        if not dist.is_main:
            continue

        val_start_time = time.time()
        val_loss = validate(net, grid, val_data, config.batch_size)
        val_epoch_time = time.time() - val_start_time

        # Written to a temporary file first, so that an interrupted job never leaves a truncated checkpoint behind
        torch.save(
            dict(
                model=model_state_dict(net),
                optimizer=optimizer.state_dict(),
                config=config.as_dict(),
                data_mean=data_mean,
                data_std=data_std,
                input_scale=input_scale,
                epoch=epoch + 1,  # number of completed epochs
                val_loss=val_loss,
                world_size=dist.world_size,
            ),
            checkpoint_path + ".tmp",
        )
        os.replace(checkpoint_path + ".tmp", checkpoint_path)

        train_loss = loss_sum / len(batches)
        if run is not None:
            run.log(
                {
                    "epoch": epoch,
                    "train_rel_l2_loss_epoch": train_loss,
                    "val_rel_l2_loss": val_loss,
                    "train_epoch_time": train_epoch_time,
                    "val_epoch_time": val_epoch_time,
                },
                step=global_step,
            )
        print(
            f"epoch {epoch:3d}  train {train_loss:.5f}  val {val_loss:.5f}  lr {lr:.2e}  "
            f"{train_epoch_time:.0f}s + {val_epoch_time:.0f}s",
            flush=True,
        )

    if run is not None:
        run.finish()
    if dist.world_size > 1:
        torch.distributed.destroy_process_group()

    return checkpoint_path
