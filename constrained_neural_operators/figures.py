import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import torch
from tueplots import figsizes, fonts, fontsizes


def plot_on_axis(grid, ax, data, vmax=None, vmin=None, title=None, antialiased=False, cmap="twilight_shifted"):
    """
    Plot a field on the sphere onto an axis with an orthographic projection.

    Args:
        grid: Grid object containing coordinate information
        ax: matplotlib axis to plot on
        data: Data to plot, [nlat, nlon]
        vmax: Maximum value for color scaling
        vmin: Minimum value for color scaling
        title: Title for the plot
        antialiased: Whether to use antialiasing
        cmap: Colormap to use

    Returns:
        im: The image object created by pcolormesh
    """
    lons = (grid.lons.squeeze() - torch.pi).cpu()
    lats = grid.lats.squeeze().cpu()
    Lons, Lats = np.meshgrid(lons, lats)

    im = ax.pcolormesh(
        Lons * 180 / np.pi,
        Lats * 180 / np.pi,
        data.cpu(),
        cmap=cmap,
        transform=ccrs.PlateCarree(),
        antialiased=antialiased,
        vmax=vmax,
        vmin=vmin,
        rasterized=True,
    )
    ax.grid(False)

    if title:
        ax.set_title(title, y=1.05)

    return im


def plot_3x3_grid(
    grid,
    data_tensor,
    central_longitude=0.0,
    central_latitude=25.0,
    vmax=None,
    vmin=None,
    titles=None,
    antialiased=False,
    cmap="twilight_shifted",
):
    """
    A 3x3 grid of globes, each with its own color bar, for the fields of a tensor. Sets the style of the figure
    (size, fonts typeset with LaTeX) in `plt.rcParams`.

    Args:
        grid: Grid object containing coordinate information
        data_tensor: Tensor of shape [1, 3, 3, nlat, nlon] containing the data to plot
        central_longitude: Central longitude for projection
        central_latitude: Central latitude for projection
        vmax: Maximum value for color scaling
        vmin: Minimum value for color scaling
        titles: List of 9 titles for each subplot (optional)
        antialiased: Whether to use antialiasing
        cmap: Colormap to use

    Returns:
        fig: The figure object
    """
    plt.rcParams.update(figsizes.icml2024_full(nrows=3, ncols=3, height_to_width_ratio=1))
    plt.rcParams.update(fonts.icml2024_tex())
    plt.rcParams.update(fontsizes.icml2024())

    colorbar_kwargs = {"orientation": "vertical", "pad": 0.1, "aspect": 25, "shrink": 0.8}

    assert data_tensor.shape[:3] == (1, 3, 3), f"Expected tensor shape [1, 3, 3, nlat, nlon], got {data_tensor.shape}"

    fig = plt.figure()
    for i in range(3):
        for j in range(3):
            ax = fig.add_subplot(331 + i * 3 + j, projection=ccrs.Orthographic(central_longitude, central_latitude))
            title = titles[i * 3 + j] if titles and len(titles) > i * 3 + j else None
            image = plot_on_axis(
                grid, ax, data_tensor[0, i, j], vmax=vmax, vmin=vmin, title=title, antialiased=antialiased, cmap=cmap
            )
            fig.colorbar(image, ax=ax, **colorbar_kwargs)

    return fig
