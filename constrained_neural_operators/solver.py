"""
Initial condition and time integration for the spectral shallow water solver from torch-harmonics.

The prognostic state is the triple (geopotential, relative vorticity, divergence) in spectral space, as in
`torch_harmonics.examples.ShallowWaterSolver`.
"""

import random

import torch


def integrate(solver, uspec0, num_days, output_interval_hours):
    """
    Integrate the shallow water equations and return snapshots in grid space.

    Uses the same scheme as `ShallowWaterSolver.timestep`: third-order Adams-Bashforth (started with one forward
    Euler and one second-order step), followed by implicit hyperdiffusion of vorticity and divergence.

    Args:
        solver: `torch_harmonics.examples.ShallowWaterSolver`
        uspec0 (torch.Tensor): Initial state in spectral space, shape [3, lmax, mmax]
        num_days (int): Length of the integration in days
        output_interval_hours (int): Time between saved snapshots in hours

    Returns:
        torch.Tensor: Snapshots (geopotential, vorticity, divergence) in grid space, including the initial condition,
            shape [num_days * 24 / output_interval_hours + 1, 3, nlat, nlon], dtype float64.
    """
    dt = solver.dt

    steps_per_output = output_interval_hours * 3600 / dt
    if steps_per_output != int(steps_per_output):
        raise ValueError(
            f"Output interval of {output_interval_hours} h is not a multiple of the solver timestep {dt} s"
        )
    steps_per_output = int(steps_per_output)
    num_outputs = num_days * 24 // output_interval_hours
    num_steps = num_outputs * steps_per_output

    device = uspec0.device
    uspec = uspec0.clone()
    dudtspec = torch.zeros(3, *uspec.shape, dtype=uspec.dtype, device=device)
    inew, inow, iold = 0, 1, 2

    snapshots = torch.zeros(num_outputs + 1, 3, solver.nlat, solver.nlon, dtype=torch.float64, device=device)

    with torch.inference_mode():
        for step in range(num_steps + 1):
            if step % steps_per_output == 0:
                snapshots[step // steps_per_output] = solver.spec2grid(uspec)
            if step == num_steps:
                break

            dudtspec[inew] = solver.dudtspec(uspec)

            # Forward Euler, then second-order Adams-Bashforth, to start
            if step == 0:
                dudtspec[inow] = dudtspec[inew]
                dudtspec[iold] = dudtspec[inew]
            elif step == 1:
                dudtspec[iold] = dudtspec[inew]

            uspec = uspec + dt * (
                (23.0 / 12.0) * dudtspec[inew] - (16.0 / 12.0) * dudtspec[inow] + (5.0 / 12.0) * dudtspec[iold]
            )

            # Implicit hyperdiffusion for vorticity and divergence
            uspec[1:] = solver.hyperdiff * uspec[1:]

            inew, inow, iold = (inew - 1) % 3, (inow - 1) % 3, (iold - 1) % 3

    return snapshots


def _balanced_state(solver, uvgrid, hgrid):
    """
    Assemble the spectral state for a given wind field, with the geopotential obtained from the nonlinear balance
    equation plus the geopotential of the height field `hgrid`.
    """
    vrtdivspec = solver.vrtdivspec(uvgrid)
    vrtdivgrid = solver.spec2grid(vrtdivspec)

    tmp = uvgrid * (vrtdivgrid + solver.coriolis)
    tmpspec = solver.vrtdivspec(tmp)
    tmpspec[1] = solver.grid2spec(0.5 * torch.sum(uvgrid**2, dim=0))
    phispec = solver.invlap * tmpspec[0] - tmpspec[1] + solver.grid2spec(solver.gravity * hgrid)

    uspec = torch.zeros(3, solver.lmax, solver.mmax, dtype=vrtdivspec.dtype, device=vrtdivspec.device)
    uspec[0] = phispec
    uspec[1:] = vrtdivspec

    return torch.tril(uspec)


def random_galewsky_initial_condition(solver):
    """
    Barotropically unstable mid-latitude jet of Galewsky et al. (2004) with a randomly drawn jet speed (70-90 m/s),
    height perturbation amplitude (100-140 m) and mean depth (within 10 m of the solver's `havg`).

    The balance with the jet fixes the geopotential only up to a constant. Left as the balance equation returns it,
    the global mean falls with the kinetic energy of the jet, so that a model can read the strength of the jet off
    the mean depth (correlation -0.998 with the squared jet speed). The mean depth is therefore drawn on its own.

    The random numbers are drawn from Python's `random` module, the mean depth last: the jet and the perturbation
    of a seed are the same as without it.

    [1] Galewsky, Scott, Polvani; An initial-value problem for testing numerical models of the global shallow-water
        equations; Tellus A 56, 429-440 (2004); DOI: 10.1111/j.1600-0870.2004.00071.x
    """
    device = solver.lap.device

    umax = random.uniform(70, 90)
    hamp = random.uniform(100, 140)
    mean_depth = solver.havg + random.uniform(-10, 10)

    phi0 = torch.asarray(torch.pi / 7.0, device=device)
    phi1 = torch.asarray(0.5 * torch.pi - phi0, device=device)
    phi2 = 0.25 * torch.pi
    en = torch.exp(torch.asarray(-4.0 / (phi1 - phi0) ** 2, device=device))
    alpha = 1.0 / 3.0
    beta = 1.0 / 15.0

    lats, lons = torch.meshgrid(solver.lats, solver.lons, indexing="ij")

    u1 = (umax / en) * torch.exp(1.0 / ((lats - phi0) * (lats - phi1)))
    ugrid = torch.where(
        torch.logical_and(lats < phi1, lats > phi0), u1, torch.zeros(solver.nlat, solver.nlon, device=device)
    )
    vgrid = torch.zeros((solver.nlat, solver.nlon), device=device)
    hbump = (
        hamp
        * torch.cos(lats)
        * torch.exp(-(((lons - torch.pi) / alpha) ** 2))
        * torch.exp(-((phi2 - lats) ** 2) / beta)
    )

    # Zonal geopotential in balance with the jet, plus a localized bump (not balanced)
    uspec = _balanced_state(solver, torch.stack((ugrid, vgrid)), solver.havg + hbump)

    # The global mean is the coefficient of degree zero, in units of that of a field of ones
    ones = solver.grid2spec(torch.ones(solver.nlat, solver.nlon, dtype=ugrid.dtype, device=device))
    uspec[0, 0, 0] = solver.gravity * mean_depth * ones[0, 0]
    return uspec


def solver_grid_name(grid):
    """Translate this package's grid names ("gaussian", "equiangular") to those of torch-harmonics."""
    if grid == "gaussian":
        return "legendre-gauss"
    if grid == "equiangular":
        return "equiangular"
    raise ValueError("Grid must be either 'equiangular' or 'gaussian'")
