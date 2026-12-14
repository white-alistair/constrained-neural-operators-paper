import numpy as np
import torch
import torch.nn as nn
from torch_harmonics.quadrature import clenshaw_curtiss_weights, legendre_gauss_weights


class SphericalGrid(nn.Module):
    """
    Implements quadrature and loss functions on spherical surfaces.
    """

    def __init__(
        self,
        nlat,
        nlon,
        grid_type,
        radius=6.37122e6,
        dtype=torch.float32,
    ):
        """
        Initialize SphericalGrid with latitude/longitude dimensions and grid type.

        Args:
            nlat (int): Number of latitude points
            nlon (int): Number of longitude points
            grid_type (str): Grid type - "equiangular", "legendre-gauss", or "lobatto"
            radius (float): Radius of the sphere in meters
        """
        super().__init__()

        self.nlat = nlat
        self.nlon = nlon
        self.grid_type = grid_type
        self.register_buffer("radius", torch.tensor(radius, dtype=dtype))

        # Compute quadrature weights based on grid type
        if self.grid_type == "gaussian":
            cost, quad_weights = legendre_gauss_weights(self.nlat, -1, 1)
        elif self.grid_type == "equiangular":
            cost, quad_weights = clenshaw_curtiss_weights(self.nlat, -1, 1)
        else:
            raise ValueError("Grid type must be one of: gaussian, equiangular")

        lats = -torch.as_tensor(np.arcsin(cost), dtype=dtype)
        lons = torch.linspace(0, 2 * np.pi, self.nlon + 1, dtype=dtype)[:nlon]
        cos_theta = torch.cos(lats).reshape(1, -1, 1)
        self.register_buffer("lats", lats)
        self.register_buffer("lons", lons)
        self.register_buffer("cos_theta", torch.as_tensor(cos_theta, dtype=dtype))
        self.register_buffer("quad_weights", torch.tensor(quad_weights, dtype=dtype).reshape(-1, 1))

    def integrate_grid(self, ugrid, dimensionless=False, polar_opt=0):
        """
        Integrate a field over the spherical grid.

        Args:
            ugrid (torch.Tensor): Field to integrate
            dimensionless (bool): If True, use unit radius
            polar_opt (int): Number of polar points to exclude from integration

        Returns:
            torch.Tensor: Integrated value
        """
        dlon = 2 * torch.pi / self.nlon
        r = 1 if dimensionless else self.radius

        if polar_opt > 0:
            out = torch.sum(
                ugrid[..., polar_opt:-polar_opt, :] * self.quad_weights[polar_opt:-polar_opt] * dlon * r**2,
                dim=(-2, -1),
            )
        else:
            out = torch.sum(ugrid * self.quad_weights * dlon * r**2, dim=(-2, -1))

        return out

    def l2loss(self, prd, tar, relative=False):
        """
        Compute L2 loss on the sphere between predicted and target fields.

        Args:
            prd (torch.Tensor): Predicted field
            tar (torch.Tensor): Target field
            relative (bool): If True, normalize by target field magnitude

        Returns:
            torch.Tensor: L2 loss value
        """
        loss = self.integrate_grid((prd - tar) ** 2, dimensionless=True).sqrt().sum(dim=-1)  # Sum over channels

        if relative:
            loss = loss / self.integrate_grid(tar**2, dimensionless=True).sqrt().sum(dim=-1)

        loss = loss.mean()  # Average over timesteps and batch

        return loss
