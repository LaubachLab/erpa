"""Plotting imports for ERPA.

This subpackage imports functions for trajectory plots, event-window grids,
and functional-data summary plots. Single-trial figures come from
``plot_erpa_trial``, which shares the Viewer's renderer. Plotting functions require the optional plotting
dependencies.

Notes
-----
Install plotting dependencies with ``pip install erpa[plotting]``.

Trajectory plotting functions can use either recorded arena coordinates or a
figure orientation with response ports shown at the top. Figure orientation does
not change analytical coordinates.

For native-frame metrics, FDA shape analysis, extremes, and tertile plots, use
``from erpa.plotting import trajectory_analysis``.
"""

from erpa.colors import OKABE_ITO, OKABE_ITO_COLORS, OKABE_CYCLE

from erpa.plotting.trajectories import plot_trajectories
from erpa.plotting.curves import (
    plot_fpca_modes,
    plot_shape_modes,
)
from erpa.plotting.corr_clustermap import corr_clustermap

__all__ = [
    "OKABE_ITO",
    "OKABE_ITO_COLORS",
    "OKABE_CYCLE",
    "plot_trajectories",
    "plot_fpca_modes",
    "plot_shape_modes",
    "corr_clustermap",
]

from .trajectory_window_plots import plot_trajectory_grid_windowed, plot_centroid_window
__all__ += ["plot_trajectory_grid_windowed", "plot_centroid_window"]
