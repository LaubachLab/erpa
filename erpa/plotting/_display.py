"""Display orientation and axis styling shared by the plotting modules.

Orientation changes displayed coordinates only. Analytical coordinates in trial
dictionaries are never changed.
"""
from __future__ import annotations

from typing import Dict, Literal

import numpy as np
from numpy.typing import ArrayLike

OrientationName = Literal["raw", "paper"]


class ViewTransform:
    """Display transform for arena coordinates.

    The transform applies an integer number of 90 degree rotations about the
    origin, followed by optional horizontal and vertical flips. The same linear
    transform is applied to points and direction vectors, so transformed heading
    directions stay aligned with transformed trajectories. Rotations and flips
    move and negate coordinates exactly; a missing x never spreads into y.

    Parameters
    ----------
    n_rot : int, optional
        Number of counterclockwise 90 degree rotations. Values are reduced
        modulo 4.
    flip_u : bool, optional
        If True, flip the horizontal display axis.
    flip_v : bool, optional
        If True, flip the vertical display axis.
    """

    def __init__(self, n_rot: int = 1, flip_u: bool = False, flip_v: bool = False) -> None:
        self.n_rot = n_rot % 4
        self.flip_u = flip_u
        self.flip_v = flip_v

    def _matrix(self) -> np.ndarray:
        """Return the 2D linear transform as an integer-valued matrix."""
        return self.apply(np.eye(2)).T

    def apply(self, xy: ArrayLike) -> np.ndarray:
        """Apply the transform to points or vectors whose last dimension is 2."""
        xy = np.asarray(xy, dtype=float)
        u, v = xy[..., 0], xy[..., 1]
        for _ in range(self.n_rot):
            u, v = -v, u  # one counterclockwise quarter turn
        if self.flip_u:
            u = -u
        if self.flip_v:
            v = -v
        return np.stack([u, v], axis=-1)


# Identity transform: recorded arena coordinates, the "raw" orientation.
RAW_VIEW = ViewTransform(n_rot=0)

# Ports-top orientation: places the response ports across the top of the arena,
# with choice_L on the left. It swaps the x and y coordinates.
PORTS_TOP = ViewTransform(n_rot=3, flip_v=True)

# Display orientations selectable by name in the trajectory plotters.
ORIENTATIONS: Dict[OrientationName, ViewTransform] = {
    "raw": RAW_VIEW,
    "paper": PORTS_TOP,
}


def despine(ax) -> None:
    """Remove the top and right spines from an axes object."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
