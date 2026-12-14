import torch
from torch_harmonics.examples.sfno import SphericalFourierNeuralOperatorNet

from constrained_neural_operators.constraints import ShallowWaterConstraints
from constrained_neural_operators.grids import SphericalGrid


def drop_imaginary_zonal_mean(module, inputs):
    """
    Forward pre-hook for the inverse spherical harmonic transforms of the SFNO: make the coefficients of order
    m = 0, the zonal means, real.

    The spectral convolutions multiply all coefficients by complex weights, which gives the zonal means an imaginary
    part. For a real field that part has no meaning and the inverse FFT is supposed to ignore it. On the CPU and in
    double precision it does, but the GPU's single-precision routine (torch 2.5.1, at the batch sizes of training)
    turns it into an oscillation at the grid scale in longitude, which autograd knows nothing about. Without this
    hook the model is therefore a different function on the GPU than on the CPU, and its gradients on the GPU are
    wrong.
    """
    (spectrum,) = inputs
    return (torch.cat([spectrum[..., :1].real.to(spectrum.dtype), spectrum[..., 1:]], dim=-1),)


class SFNONet(torch.nn.Module):
    """
    Autoregressive Spherical Fourier Neural Operator with optional hard constraints.

    Each step predicts the increment to the current state. If constraints are enabled, the new state is then
    corrected so that its mass, angular momentum and energy match those of a reference state.

    Args:
        nlat, nlon (int): Grid size
        grid_type (str): "gaussian" or "equiangular"
        embed_dim, num_layers, activation, scale_factor, hard_thresholding_fraction, pos_embed: See
            `torch_harmonics.examples.sfno.SphericalFourierNeuralOperatorNet`
        data_mean, data_std (torch.Tensor): Statistics used to standardize the data, each of shape [1, 3, 1, 1]
        input_scale (torch.Tensor, optional): Factor per variable, shape [1, 3, 1, 1], applied to the standardized
            state before it enters the network. Needed if `data_std` is not the standard deviation of the fields:
            the ratio of the two then gives the network inputs of unit variance all the same.
    """

    def __init__(
        self,
        nlat,
        nlon,
        grid_type,
        embed_dim,
        num_layers,
        activation,
        scale_factor,
        hard_thresholding_fraction,
        pos_embed,
        data_mean,
        data_std,
        variables="vorticity_divergence",
        input_scale=None,
    ):
        super().__init__()
        self.img_size = (nlat, nlon)
        self.grid_type = grid_type
        self.variables = variables
        # Not learned, and saved next to the other statistics rather than with the weights
        self.register_buffer("input_scale", torch.ones_like(data_std) if input_scale is None else input_scale, False)
        self.data_mean = data_mean
        self.data_std = data_std

        self.backbone = SphericalFourierNeuralOperatorNet(
            img_size=(nlat, nlon),
            in_chans=3,
            out_chans=3,
            embed_dim=embed_dim,
            num_layers=num_layers,
            scale_factor=scale_factor,
            hard_thresholding_fraction=hard_thresholding_fraction,
            activation_function=activation,
            big_skip=False,
            pos_embed=pos_embed,
            grid="legendre-gauss" if grid_type == "gaussian" else "equiangular",
        )

        for transform in {id(t): t for t in (self.backbone.itrans, self.backbone.itrans_up)}.values():
            transform.register_forward_pre_hook(drop_imaginary_zonal_mean)

        self.num_steps = 1
        self.constraints = None
        # If True, the reference state of the constraints is the input of each forward call. Disable this to keep
        # the reference fixed over several calls, e.g. to the initial condition of a long rollout.
        self.reset_reference = True

    def init_constraints(self, device=None):
        """Enable the constraints, see `ShallowWaterConstraints`."""
        lmax = self.backbone.trans_down.lmax
        self.constraints = ShallowWaterConstraints(
            grid=SphericalGrid(*self.img_size, self.grid_type),
            lmax=lmax,
            mmax=lmax,
            data_mean=self.data_mean,
            data_std=self.data_std,
            variables=self.variables,
        ).to(device)

    def forward(self, x):
        """
        Roll the model out for `self.num_steps` steps.

        Args:
            x (torch.Tensor): Standardized initial state, shape [batch, 3, nlat, nlon]

        Returns:
            torch.Tensor: Predicted states, shape [batch, num_steps, 3, nlat, nlon]
        """
        if self.constraints is not None and self.reset_reference:
            self.constraints.set_reference(x)

        predictions = []
        for _ in range(self.num_steps):
            x = x + self.backbone(x * self.input_scale)
            if self.constraints is not None:
                x = self.constraints(x)
            predictions.append(x)

        return torch.stack(predictions, dim=1)


MODEL_FIELDS = (
    "nlat",
    "nlon",
    "grid_type",
    "embed_dim",
    "num_layers",
    "activation",
    "scale_factor",
    "hard_thresholding_fraction",
    "pos_embed",
)


def build_model(config, data_mean, data_std, input_scale=None):
    """Create a model from a configuration dictionary (see `Config`) and the statistics of its training data."""
    return SFNONet(
        **{name: config[name] for name in MODEL_FIELDS},
        data_mean=data_mean,
        data_std=data_std,
        input_scale=input_scale,
        # Checkpoints from before this parameter existed hold models for vorticity and divergence
        variables=config.get("variables", "vorticity_divergence"),
    )


def model_state_dict(net):
    """
    State of a model for checkpointing. The constraints have no learnable state and are rebuilt when needed, so
    they are left out. A checkpoint therefore loads into a model with or without constraints.
    """
    return {key: value for key, value in net.state_dict().items() if not key.startswith("constraints.")}


def load_model(checkpoint_path, device="cpu"):
    """
    Rebuild a trained model from a checkpoint written by `training.train`.

    Returns:
        SFNONet: The model in eval mode, without constraints and with `num_steps = 1`
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    net = build_model(
        checkpoint["config"],
        checkpoint["data_mean"],
        checkpoint["data_std"],
        checkpoint.get("input_scale"),
    )
    net.load_state_dict(checkpoint["model"])
    return net.to(device).eval()
