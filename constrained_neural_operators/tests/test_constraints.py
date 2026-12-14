import pytest
import torch

from constrained_neural_operators.constraints import ShallowWaterConstraints
from constrained_neural_operators.data import winds_converter
from constrained_neural_operators.grids import SphericalGrid

NLAT, NLON = 32, 64


def make_constraints(trajectory, dtype=torch.float32, variables="vorticity_divergence"):
    if variables == "winds":
        trajectory = winds_converter(NLAT, NLON)(trajectory)
    mean = trajectory.mean(dim=(0, 2, 3)).view(1, 3, 1, 1)
    std = trajectory.std(dim=(0, 2, 3)).view(1, 3, 1, 1)
    grid = SphericalGrid(NLAT, NLON, "gaussian", dtype=dtype)
    constraints = ShallowWaterConstraints(
        grid, lmax=NLAT, mmax=NLAT, data_mean=mean, data_std=std, variables=variables, dtype=dtype
    ).to(dtype)
    return constraints, ((trajectory - mean) / std).to(dtype)


def test_jacobian_matches_autograd(trajectories):
    constraints, x = make_constraints(trajectories[0], dtype=torch.float64)
    physical = constraints.hvrtdiv2huv(constraints.destandardize(x[4:6])).requires_grad_(True)

    analytical = constraints.constraint_jacobians(physical)
    assert analytical.shape == (2, 3, 3, NLAT, NLON)

    for i in range(3):
        (autograd,) = torch.autograd.grad(constraints.constraints(physical)[:, i].sum(), physical, retain_graph=True)
        torch.testing.assert_close(analytical[:, i], autograd, rtol=1e-10, atol=0)


def test_solver_conserves_mass_and_angular_momentum(trajectories):
    """
    The data generator conserves mass exactly. Angular momentum is only affected by the hyperdiffusion, which is
    strong at this toy resolution (the drift is about 1e-9 per step at T85).
    """
    constraints, x = make_constraints(trajectories[0], dtype=torch.float64)
    values = constraints.constraints(constraints.hvrtdiv2huv(constraints.destandardize(x)))
    drift = (values / values[0] - 1).abs().max(dim=0).values
    assert drift[0] < 1e-12
    assert drift[1] < 1e-4


@pytest.mark.parametrize("variables", ["vorticity_divergence", "winds"])
def test_projection_enforces_constraints(trajectories, variables):
    """After the correction, mass, angular momentum and energy match the reference to single precision."""
    constraints, x = make_constraints(trajectories[0], variables=variables)
    reference, target = x[4:8], x[5:9]
    torch.manual_seed(0)
    prediction = 1.01 * target + 0.01 * torch.randn_like(target)

    constraints.set_reference(reference)
    assert constraints.violation(prediction).abs().max() > 1e-4
    corrected = constraints(prediction)
    assert constraints.violation(corrected).abs().max() < 2e-6


def test_projection_matches_least_squares(trajectories):
    """The correction is the minimum-norm solution of the linearised constraints."""
    constraints, x = make_constraints(trajectories[0], dtype=torch.float64)
    constraints.set_reference(x[4:6])
    physical = constraints.hvrtdiv2huv(constraints.destandardize(1.01 * x[5:7]))

    jac = constraints.jacobian(physical).flatten(start_dim=-3)
    rhs = constraints.g(physical)
    correction = constraints.minimum_norm_solution(jac, rhs)

    # Reference solution from a rank-revealing least-squares solver, with rows scaled to comparable magnitude
    scale = jac.norm(dim=-1, keepdim=True)
    expected = torch.linalg.lstsq(jac / scale, (rhs / scale.squeeze(-1)).unsqueeze(-1), driver="gelsd").solution
    torch.testing.assert_close(correction, expected.squeeze(-1), rtol=1e-8, atol=1e-12)


def test_projection_is_identity_when_constraints_hold(trajectories):
    """A state that already satisfies the constraints is not modified."""
    constraints, x = make_constraints(trajectories[0])
    constraints.set_reference(x[4:6])
    torch.testing.assert_close(constraints(x[4:6]), x[4:6], rtol=0, atol=1e-5)


def test_conserved_quantities_do_not_depend_on_the_variables(trajectories):
    """The same states, given as vorticity and divergence or as winds, have the same mass, momentum and energy."""
    as_vorticity, x = make_constraints(trajectories[0], dtype=torch.float64)
    as_winds, x_winds = make_constraints(trajectories[0], dtype=torch.float64, variables="winds")
    as_vorticity.set_reference(x[:1])
    as_winds.set_reference(x_winds[:1])
    torch.testing.assert_close(as_winds.reference, as_vorticity.reference, rtol=1e-12, atol=0)
    torch.testing.assert_close(as_winds.violation(x_winds[1:]), as_vorticity.violation(x[1:]), rtol=0, atol=1e-12)


@pytest.mark.parametrize("variables", ["vorticity_divergence", "winds"])
def test_projection_gradient_matches_finite_differences(trajectories, variables):
    """The derivative of a function of the corrected state along a random direction, from autograd and directly."""
    constraints, x = make_constraints(trajectories[0], dtype=torch.float64, variables=variables)
    constraints.set_reference(x[4:6])
    torch.manual_seed(0)
    prediction = (1.01 * x[5:7]).requires_grad_(True)
    weights, direction = torch.randn_like(prediction), torch.randn_like(prediction)

    def function(state):
        return (constraints(state) * weights).sum()

    function(prediction).backward()
    from_gradient = (prediction.grad * direction).sum()
    with torch.no_grad():
        eps = 1e-6
        finite_difference = (function(prediction + eps * direction) - function(prediction - eps * direction)) / (
            2 * eps
        )
    torch.testing.assert_close(from_gradient, finite_difference, rtol=1e-6, atol=0)


def test_velocity_conversion_round_trip(trajectories):
    constraints, x = make_constraints(trajectories[0], dtype=torch.float64)
    physical = constraints.destandardize(x[4:6])
    round_trip = constraints.huv2hvrtdiv(constraints.hvrtdiv2huv(physical))
    # The transforms use single-precision Legendre polynomials, so compare relative to the scale of each field
    error = (round_trip - physical).abs().amax(dim=(0, 2, 3)) / physical.abs().amax(dim=(0, 2, 3))
    assert error.max() < 1e-5


def test_constraint_buffers_are_not_checkpointed(trajectories):
    constraints, _ = make_constraints(trajectories[0])
    assert "reference" not in constraints.state_dict()
    assert "data_mean" not in constraints.state_dict()
