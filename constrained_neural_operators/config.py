from dataclasses import asdict, dataclass, fields

import yaml


@dataclass
class Config:
    """
    Configuration of one training run.
    """

    # Run
    name: str = "run"  # The checkpoint is written to {checkpoint_dir}/{name}.ckpt
    rng_seed: int = 1
    checkpoint_dir: str = "checkpoints"
    init_checkpoint: str | None = None  # Start from the weights (and data statistics) of this checkpoint
    wandb: bool = True
    wandb_project: str = "constrained-neural-operators"
    wandb_entity: str | None = None

    # Data: trajectory files {path_template}.format(seed=...) for the seeds in the half-open ranges [first, last)
    path_template: str | None = None
    train_seeds: list | None = None
    val_seeds: list | None = None
    num_spinup_steps: int = 0  # Snapshots dropped from the start of each trajectory
    data_on_device: bool = True

    # Model (SFNO)
    nlat: int = 128
    nlon: int = 256
    grid_type: str = "gaussian"
    embed_dim: int = 128
    num_layers: int = 8
    activation: str = "relu"
    scale_factor: int = 1
    hard_thresholding_fraction: float = 1.0
    pos_embed: str = "lat"

    # The variables the model predicts: (geopotential, relative vorticity, divergence), as stored in the trajectory
    # files, or "winds" for (geopotential, u, v)
    variables: str = "vorticity_divergence"
    # What every variable is divided by, after subtracting its mean, for the loss and the constraints: its standard
    # deviation ("field") or the standard deviation of its change over one step ("change").
    data_scale: str = "field"

    # Training
    num_steps: int = 1  # Autoregressive steps in the loss
    constraints: bool = False  # Enforce conservation of mass, angular momentum and energy after every step
    num_epochs: int = 50
    batch_size: int = 16  # Per process: the effective batch size is batch_size x number of processes
    learning_rate: float = 1e-3  # Cosine schedule from learning_rate to final_learning_rate
    final_learning_rate: float = 1e-5
    weight_decay: float = 0.01

    def as_dict(self):
        return asdict(self)


def load_config(path, **overrides):
    """
    Load a configuration from a YAML file.

    Args:
        path (str): YAML file with any of the fields of `Config`
        **overrides: Values that take precedence over the file. Overrides that are None are ignored.
    """
    with open(path) as f:
        values = yaml.safe_load(f) or {}
    values.update({key: value for key, value in overrides.items() if value is not None})

    unknown = set(values) - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {', '.join(sorted(unknown))}")

    config = Config(**values)
    missing = [name for name in ("path_template", "train_seeds", "val_seeds") if getattr(config, name) is None]
    if missing:
        raise ValueError(f"Missing configuration parameters: {', '.join(missing)}")
    return config
