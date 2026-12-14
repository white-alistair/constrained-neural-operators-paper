"""Error and diagnostic metrics for fields on the sphere."""


def channel_relative_l2_errors(grid, prediction, target):
    """
    Relative L2 error of each channel, ||prediction - target|| / ||target|| with the L2 norm on the sphere.

    Args:
        grid (SphericalGrid): Grid providing the quadrature weights
        prediction, target (torch.Tensor): Shape [..., channels, nlat, nlon]

    Returns:
        torch.Tensor: Shape [..., channels]
    """
    error = grid.integrate_grid((prediction - target) ** 2, dimensionless=True).sqrt()
    norm = grid.integrate_grid(target**2, dimensionless=True).sqrt()
    return error / norm


def relative_l2_error(grid, prediction, target):
    """
    Relative L2 error over all channels: the sum of the channels' error norms divided by the sum of the channels'
    target norms. For standardized fields, whose norms are similar, this is close to the mean of the channels'
    relative errors.

    This is the quantity that is averaged in the training loss `SphericalGrid.l2loss(..., relative=True)`.

    Args:
        grid (SphericalGrid): Grid providing the quadrature weights
        prediction, target (torch.Tensor): Shape [..., channels, nlat, nlon]

    Returns:
        torch.Tensor: Shape [...]
    """
    error = grid.integrate_grid((prediction - target) ** 2, dimensionless=True).sqrt().sum(dim=-1)
    norm = grid.integrate_grid(target**2, dimensionless=True).sqrt().sum(dim=-1)
    return error / norm


def conserved_quantities(constraints, x):
    """
    Constrained integrals (e.g. mass, angular momentum, energy) of standardized states.

    Args:
        constraints (ShallowWaterConstraints): Defines the integrals and the standardization
        x (torch.Tensor): Standardized states, shape [..., channels, nlat, nlon]

    Returns:
        torch.Tensor: Shape [..., num_constraints]
    """
    batch_shape = x.shape[:-3]
    x = x.reshape(-1, *x.shape[-3:])
    values = constraints.constraints(constraints.to_winds(constraints.destandardize(x)))
    return values.reshape(*batch_shape, -1)
