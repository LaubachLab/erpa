"""Port-geometry diagnostics used by continuous trajectory measures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike


_EPS = np.finfo(float).eps


def as_point(value: ArrayLike, name: str) -> np.ndarray:
    """Check that a value is one finite ``(x, y)`` position and return it.

    Parameters
    ----------
    value : array_like
        A position with two numbers, usually in pixels.
    name : str
        Name used in the error message.

    Returns
    -------
    numpy.ndarray, shape (2,)
        The position.

    Raises
    ------
    ValueError
        If ``value`` does not contain exactly two finite numbers.

    Examples
    --------
    >>> from erpa_dynamics.geometry import as_point
    >>> as_point([900, 350], "center port")
    array([900., 350.])
    """
    point = np.asarray(value, dtype=float).reshape(-1)
    if point.size != 2 or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must be a finite two-dimensional point.")
    return point


def safe_unit(vector: ArrayLike) -> tuple[np.ndarray, float]:
    """Return the direction and length of a vector, or NaN when it has none.

    Parameters
    ----------
    vector : array_like
        A two-number vector.

    Returns
    -------
    unit : numpy.ndarray, shape (2,)
        Vector of length 1 in the same direction. NaN when the input is not
        two finite numbers or has almost no length.
    norm : float
        Length of the input, in its own units. NaN in the same cases.

    Examples
    --------
    >>> from erpa_dynamics.geometry import safe_unit
    >>> safe_unit([3.0, 4.0])
    (array([0.6, 0.8]), 5.0)
    >>> safe_unit([0.0, 0.0])
    (array([nan, nan]), nan)
    """
    values = np.asarray(vector, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(values))
    if values.size != 2 or not np.isfinite(norm) or norm <= _EPS:
        return np.full(2, np.nan), float("nan")
    return values / norm, norm


@dataclass(frozen=True)
class PortGeometryDiagnostics:
    """Distances and angles that describe a three-port layout.

    ``diagnose_port_geometry`` returns this record. Distances are in the
    units of the port positions, usually pixels.

    Attributes
    ----------
    center_to_left_distance : float
        Distance from the center port to the left choice port.
    center_to_right_distance : float
        Distance from the center port to the right choice port.
    choice_port_span : float
        Distance between the two choice ports.
    choice_vector_angle_deg : float
        Angle at the center port between the lines to the two choice ports,
        in degrees.
    departure_from_collinearity_deg : float
        How far that angle is from a straight line, in degrees.
    cross_track_projection_ratio : float
        Sine of that angle, from 0 for ports in a straight line to 1 for a
        right angle.
    tolerance : float
        Value below which the layout counts as nearly in a straight line.
    nearly_collinear : bool
        True when ``cross_track_projection_ratio`` is below ``tolerance``.
        Then the side toward which a cross-axis movement points cannot be
        told from the port layout alone.

    Examples
    --------
    >>> from erpa_dynamics.geometry import diagnose_port_geometry
    >>> ports = {"center": (900, 350), "choice_L": (900, 180), "choice_R": (900, 520)}
    >>> diagnostics = diagnose_port_geometry(ports)
    >>> diagnostics.choice_port_span, diagnostics.nearly_collinear
    (340.0, True)
    """

    center_to_left_distance: float
    center_to_right_distance: float
    choice_port_span: float
    choice_vector_angle_deg: float
    departure_from_collinearity_deg: float
    cross_track_projection_ratio: float
    tolerance: float
    nearly_collinear: bool

    def as_dict(self) -> dict[str, float | bool]:
        """Return the diagnostics as a plain record.

        Use this to save the values to JSON or add them to a table.

        Returns
        -------
        dict
            Each field name with its value.

        Examples
        --------
        >>> import pandas as pd
        >>> from erpa_dynamics.geometry import diagnose_port_geometry
        >>> ports = {"center": (840, 350), "choice_L": (900, 180), "choice_R": (900, 520)}
        >>> row = diagnose_port_geometry(ports).as_dict()
        >>> round(row["choice_vector_angle_deg"], 1), row["nearly_collinear"]
        (141.1, False)
        >>> pd.DataFrame([row]).shape
        (1, 8)
        """
        return {
            "center_to_left_distance": self.center_to_left_distance,
            "center_to_right_distance": self.center_to_right_distance,
            "choice_port_span": self.choice_port_span,
            "choice_vector_angle_deg": self.choice_vector_angle_deg,
            "departure_from_collinearity_deg": self.departure_from_collinearity_deg,
            "cross_track_projection_ratio": self.cross_track_projection_ratio,
            "tolerance": self.tolerance,
            "nearly_collinear": self.nearly_collinear,
        }


def diagnose_port_geometry(
    ports: Mapping[str, ArrayLike],
    *,
    cross_track_sign_tolerance: float = 0.05,
) -> PortGeometryDiagnostics:
    """Check whether the port layout fixes the sign of cross-axis movement.

    Cross-axis movement is perpendicular to the direct line from the center
    port to the chosen port. It can be read as movement toward the unchosen
    port only when the unchosen port lies off that line. When the three
    ports sit nearly in a straight line, small errors in port position
    decide the sign. This function measures how far the layout is from a
    straight line.

    Parameters
    ----------
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, usually
        in pixels.
    cross_track_sign_tolerance : float, optional
        Value of ``cross_track_projection_ratio`` below which the layout is
        marked as nearly straight. Default is 0.05.

    Returns
    -------
    PortGeometryDiagnostics
        Distances, angles, and the straight-line check.

    Raises
    ------
    ValueError
        If the tolerance is negative or not finite, or if two ports
        coincide.

    Examples
    --------
    Ports on one wall form a straight line. A center port set back from the
    wall does not.

    >>> from erpa_dynamics.geometry import diagnose_port_geometry
    >>> wall = {"center": (900, 350), "choice_L": (900, 180), "choice_R": (900, 520)}
    >>> diagnose_port_geometry(wall).nearly_collinear
    True
    >>> set_back = {"center": (840, 350), "choice_L": (900, 180), "choice_R": (900, 520)}
    >>> round(diagnose_port_geometry(set_back).departure_from_collinearity_deg, 1)
    38.9
    """
    tolerance = float(cross_track_sign_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("cross_track_sign_tolerance must be finite and nonnegative.")

    center = as_point(ports["center"], "ports['center']")
    left = as_point(ports["choice_L"], "ports['choice_L']")
    right = as_point(ports["choice_R"], "ports['choice_R']")

    left_unit, left_distance = safe_unit(left - center)
    right_unit, right_distance = safe_unit(right - center)
    _, choice_span = safe_unit(right - left)
    if not all(np.isfinite([left_distance, right_distance, choice_span])):
        raise ValueError("Port geometry is degenerate.")

    cosine = float(np.clip(np.dot(left_unit, right_unit), -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cosine)))
    departure_deg = float(min(angle_deg, abs(180.0 - angle_deg)))

    # For either choice direction, this absolute ratio equals |sin(theta)|,
    # where theta is the angle between the two center-to-choice vectors.
    right_cross_axis = np.array([-right_unit[1], right_unit[0]])
    projection_ratio = float(abs(np.dot(left_unit, right_cross_axis)))

    return PortGeometryDiagnostics(
        center_to_left_distance=left_distance,
        center_to_right_distance=right_distance,
        choice_port_span=choice_span,
        choice_vector_angle_deg=angle_deg,
        departure_from_collinearity_deg=departure_deg,
        cross_track_projection_ratio=projection_ratio,
        tolerance=tolerance,
        nearly_collinear=bool(projection_ratio < tolerance),
    )


__all__ = [
    "PortGeometryDiagnostics",
    "as_point",
    "diagnose_port_geometry",
    "safe_unit",
]
