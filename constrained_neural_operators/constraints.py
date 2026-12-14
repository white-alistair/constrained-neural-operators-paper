"""
Hard constraints on global integrals of the shallow water equations.

Given a reference state u_ref, a constraint module maps a predicted state u to the nearby state

    u - J(u)^+ g(u),    g(u) = C(u) / C(u_ref) - 1,

where C are the constrained integrals (e.g. mass, angular momentum, energy), J is the Jacobian of g and J^+ its
Moore-Penrose pseudoinverse. This is one Gauss-Newton step towards the manifold {u : C(u) = C(u_ref)}, i.e. the
smallest correction (in the Euclidean norm of the physical grid-point values) that removes the linearised violation.
"""

import torch
import torch.nn as nn
import torch_harmonics as harmonics

# The variables a state can be given in: (geopotential, relative vorticity, divergence) or (geopotential, u, v)
VARIABLES = ("vorticity_divergence", "winds")


class ShallowWaterConstraints(nn.Module):
    """
    Conservation of mass, axial absolute angular momentum and total energy on the sphere.

    The integrals are evaluated on (geopotential, u, v). States are given in `variables`: either in those variables
    ("winds"), or as (geopotential, relative vorticity, divergence) ("vorticity_divergence"), which requires a
    spherical harmonic transform in each direction. Inputs and outputs of `forward` are standardized states of shape
    [batch, 3, nlat, nlon].

    `forward` takes one Gauss-Newton step towards the constraints: of the infinitely many corrections that satisfy
    the three linearised constraints, it applies the smallest in the grid-point values of (geopotential, u, v).

    Args:
        grid (SphericalGrid): Grid providing the quadrature weights
        lmax (int): Maximum degree of the spherical harmonic transforms used to convert to and from winds
        mmax (int): Maximum order of the spherical harmonic transforms
        data_mean, data_std: Statistics used to standardize the data, broadcastable to [batch, 3, nlat, nlon]
        omega (float): Rotation rate of the sphere in rad/s
        gravity (float): Gravitational acceleration in m/s^2
        variables (str): "vorticity_divergence" or "winds", the variables of the states
    """

    constraint_names = ("mass", "angular_momentum", "energy")

    def __init__(
        self,
        grid,
        lmax,
        mmax,
        data_mean=0.0,
        data_std=1.0,
        omega=7.292e-5,
        gravity=9.80616,
        variables="vorticity_divergence",
        dtype=torch.float32,
    ):
        super().__init__()
        if variables not in VARIABLES:
            raise ValueError(f"Unknown variables '{variables}', expected one of {VARIABLES}")
        self.grid = grid
        self.variables = variables

        # None of the buffers are learned or data dependent, so they are kept out of checkpoints
        def register(name, value):
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype), persistent=False)

        register("omega", omega)
        register("gravity", gravity)
        register("data_mean", data_mean)
        register("data_std", data_std)

        # Area elements and distance from the rotation axis, shape [nlat, nlon]
        dlon = 2 * torch.pi / grid.nlon
        cos_theta = grid.cos_theta.view(-1, 1).expand(-1, grid.nlon)
        register("dA", grid.quad_weights.view(-1, 1).expand(-1, grid.nlon) * dlon * grid.radius**2)
        register("r_cos_theta", grid.radius * cos_theta)

        # Reference values of the constrained integrals, shape [batch, 3] once set
        register("reference", torch.ones(3))

        # Spherical harmonic transforms
        nlat, nlon = grid.nlat, grid.nlon
        quadrature = "legendre-gauss" if grid.grid_type == "gaussian" else "equiangular"
        self.sht = harmonics.RealSHT(nlat, nlon, lmax=lmax, mmax=mmax, grid=quadrature)
        self.isht = harmonics.InverseRealSHT(nlat, nlon, lmax=lmax, mmax=mmax, grid=quadrature)
        self.vsht = harmonics.RealVectorSHT(nlat, nlon, lmax=lmax, mmax=mmax, grid=quadrature)
        self.ivsht = harmonics.InverseRealVectorSHT(nlat, nlon, lmax=lmax, mmax=mmax, grid=quadrature)

        # Eigenvalues of the Laplacian and its inverse
        l = torch.arange(0, lmax).reshape(lmax, 1).double().expand(lmax, mmax)
        lap = -l * (l + 1) / float(grid.radius) ** 2
        invlap = torch.zeros_like(lap)
        invlap[1:] = 1 / lap[1:]
        register("lap", lap)
        register("invlap", invlap)

    def hvrtdiv2huv(self, hvrtdiv_grid):
        """Convert from vorticity-divergence form to velocity form via spherical harmonics."""
        h_grid = hvrtdiv_grid[..., 0:1, :, :]
        vrtdiv_spec = self.sht(hvrtdiv_grid[..., 1:3, :, :])
        uv_grid = self.ivsht(self.invlap * vrtdiv_spec / self.grid.radius)
        return torch.cat((h_grid, uv_grid), dim=-3)

    def huv2hvrtdiv(self, huv_grid):
        """Convert from velocity form to vorticity-divergence form via spherical harmonics."""
        h_grid = huv_grid[..., 0:1, :, :]
        uv_spec = self.vsht(huv_grid[..., 1:3, :, :])
        vrtdiv_grid = self.isht(self.grid.radius * self.lap * uv_spec)
        return torch.cat((h_grid, vrtdiv_grid), dim=-3)

    def to_winds(self, state):
        """Physical states in the variables of this layer as (geopotential, u, v)."""
        return state if self.variables == "winds" else self.hvrtdiv2huv(state)

    def from_winds(self, huv_grid):
        """(geopotential, u, v) in the variables of this layer."""
        return huv_grid if self.variables == "winds" else self.huv2hvrtdiv(huv_grid)

    def constraints(self, x):
        """
        Mass, axial absolute angular momentum and total energy of states in velocity form.

        Args:
            x (torch.Tensor): (geopotential, u, v), shape [batch, 3, nlat, nlon]

        Returns:
            torch.Tensor: Shape [batch, 3]
        """
        phi, u, v = x[:, 0], x[:, 1], x[:, 2]
        absolute_u = u + self.omega * self.r_cos_theta

        integrand = torch.stack(
            [
                phi,
                phi * self.r_cos_theta * absolute_u,
                0.5 * phi * (u**2 + v**2) / self.gravity + 0.5 * phi**2 / self.gravity,
            ],
            dim=1,
        )
        return torch.sum(integrand * self.dA, dim=(-2, -1))

    def constraint_jacobians(self, x):
        """
        Jacobians of the constrained integrals with respect to the grid-point values of states in velocity form.

        Args:
            x (torch.Tensor): (geopotential, u, v), shape [batch, 3, nlat, nlon]

        Returns:
            torch.Tensor: Shape [batch, 3, 3, nlat, nlon], indexed by [batch, constraint, variable, lat, lon]
        """
        phi, u, v = x[:, 0], x[:, 1], x[:, 2]
        absolute_u = u + self.omega * self.r_cos_theta
        zeros = torch.zeros_like(phi)

        mass = torch.stack([torch.ones_like(phi), zeros, zeros], dim=1)
        angular_momentum = torch.stack([self.r_cos_theta * absolute_u, phi * self.r_cos_theta, zeros], dim=1)
        energy = torch.stack(
            [(0.5 * (u**2 + v**2) + phi) / self.gravity, phi * u / self.gravity, phi * v / self.gravity], dim=1
        )
        return torch.stack([mass, angular_momentum, energy], dim=1) * self.dA

    def g(self, x):
        """Relative constraint violation of states in velocity form, shape [batch, 3]."""
        return self.constraints(x) / self.reference - 1

    def jacobian(self, x):
        """Jacobian of `g`, shape [batch, 3, 3, nlat, nlon]."""
        return self.constraint_jacobians(x) / self.reference.view(-1, 3, 1, 1, 1)

    def standardize(self, x):
        return (x - self.data_mean) / self.data_std

    def destandardize(self, x):
        return (x * self.data_std) + self.data_mean

    def set_reference(self, x0):
        """Set the reference values of the constraints from a standardized state."""
        self.reference = self.constraints(self.to_winds(self.destandardize(x0)))

    def violation(self, x):
        """Relative constraint violation of a standardized state, shape [batch, 3]."""
        return self.g(self.to_winds(self.destandardize(x)))

    @staticmethod
    def minimum_norm_solution(jac, rhs):
        """
        Minimum-norm solution of the underdetermined systems `jac @ c = rhs`.

        Solved through the Gram matrix (one row and column per constraint), which is formed and inverted in double
        precision. Rows are normalised first, which leaves the solution unchanged but makes the conditioning of the
        Gram matrix independent of the units of the constraints.

        Args:
            jac (torch.Tensor): Shape [batch, num_constraints, n], full row rank
            rhs (torch.Tensor): Shape [batch, num_constraints]

        Returns:
            torch.Tensor: Shape [batch, n]
        """
        dtype = jac.dtype
        jac = jac.double()
        row_norms = torch.linalg.vector_norm(jac, dim=-1, keepdim=True)
        jac = jac / row_norms
        rhs = rhs.double() / row_norms.squeeze(-1)

        gram = jac @ jac.mT
        multipliers = torch.linalg.solve(gram, rhs)
        return (jac.mT @ multipliers.unsqueeze(-1)).squeeze(-1).to(dtype)

    def forward(self, x):
        huv = self.to_winds(self.destandardize(x))

        jac = self.jacobian(huv)
        correction = self.minimum_norm_solution(jac.flatten(start_dim=-3), self.g(huv)).reshape_as(huv)

        # The conversion back and the standardization are linear, so only the correction needs to be transformed.
        # This leaves the state untouched wherever the constraints are already satisfied, rather than passing all
        # of it through a round trip of spherical harmonic transforms.
        return x - self.from_winds(correction) / self.data_std
