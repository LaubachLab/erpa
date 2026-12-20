"""Signed task-coordinate frames shared by scalar and continuous measures.

All angles are radians in the saved arena coordinates, never plot coordinates.
The chosen-mirrored frame uses the choice-axis perpendicular as zero, NOT the
bearing from the animal to the chosen port.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def wrap(angle):
    """Wrap angles into the range from -pi up to, but not including, pi.

    Use this to bring any angle, or any difference between two angles, back
    into one turn centered on zero. Missing values stay missing.

    Parameters
    ----------
    angle : float or array_like
        Angles in radians. Values may lie outside one turn.

    Returns
    -------
    numpy.ndarray
        The same angles in radians, wrapped to ``[-pi, pi)``. The shape
        matches the input. Missing values (NaN) are kept.

    Examples
    --------
    A heading of 270 degrees is the same direction as -90 degrees.

    >>> import numpy as np
    >>> from erpa.core.angular_frames import wrap
    >>> np.rad2deg(wrap(np.deg2rad([270.0, -190.0, 45.0, np.nan]))).round(1)
    array([-90., 170.,  45.,  nan])
    """
    a = np.asarray(angle, dtype=float)
    return (a + np.pi) % (2 * np.pi) - np.pi


def _binary(value, name):
    if pd.isna(value) or value not in (0, 1):
        raise ValueError(f"{name} must be 0 (left) or 1 (right), got {value!r}.")
    return int(value)


def axis_geometry(ports):
    """Describe the directions defined by the two choice ports.

    The choice axis runs from the left choice port to the right choice port.
    Its perpendicular is the reference direction for all task-frame angles.
    In the standard arena this perpendicular points from the animal toward
    the wall of ports. Only the port positions define these directions. The
    animal's position and choice play no part.

    Parameters
    ----------
    ports : dict
        Port positions in image coordinates, in pixels. Must contain
        ``"choice_L"`` and ``"choice_R"``, each an ``(x, y)`` pair.

    Returns
    -------
    u : numpy.ndarray, shape (2,)
        Unit vector from the left port toward the right port.
    n : numpy.ndarray, shape (2,)
        Unit vector perpendicular to ``u``, equal to ``(u_y, -u_x)``. In
        image coordinates, where y increases downward, this is a clockwise
        turn of ``u`` as seen on screen.
    alpha : float
        Direction of ``n`` in radians, measured in image coordinates.

    Raises
    ------
    ValueError
        If either choice port is missing, not finite, or if the two ports
        coincide.

    Examples
    --------
    Ports along the top of the image at y = 100 pixels. The animal starts
    below them, so facing the ports means facing up on screen.

    >>> import numpy as np
    >>> from erpa.core.angular_frames import axis_geometry
    >>> ports = {"center": (350.0, 160.0),
    ...          "choice_L": (180.0, 100.0), "choice_R": (520.0, 100.0)}
    >>> u, n, alpha = axis_geometry(ports)
    >>> u.tolist(), n.tolist()
    ([1.0, 0.0], [0.0, -1.0])
    >>> float(np.rad2deg(alpha))
    -90.0
    """
    left, right = (np.asarray(ports[k], float) for k in ("choice_L", "choice_R"))
    if left.shape != (2,) or right.shape != (2,) or not np.isfinite([left, right]).all():
        raise ValueError("Both saved choice ports must be finite (x,y) points.")
    span = np.linalg.norm(right - left)
    if span <= 0:
        raise ValueError("Choice ports must not coincide.")
    u = (right - left) / span
    n = np.array([u[1], -u[0]])
    return u, n, float(np.arctan2(n[1], n[0]))


def angular_frames(head, path, ports, choice, target=None):
    """Express head and movement directions relative to the choice ports.

    Angles are measured from the perpendicular to the choice axis, the line
    between the left and right choice ports. Zero means facing straight
    toward the port wall. Plus or minus pi means facing straight away.

    The angles are reported in up to three signed frames. In the ``axis``
    frame a positive angle turns toward the right port. In the ``chosen``
    frame a positive angle turns toward the port the animal chose. In the
    ``target`` frame a positive angle turns toward the rewarded port. The
    zero direction is the perpendicular in every frame. It is never the
    direct line from the animal to a port.

    Parameters
    ----------
    head : float or array_like
        Head direction in each video frame, in radians, in image
        coordinates.
    path : float or array_like
        Movement direction of the body centroid in each frame, in radians,
        in image coordinates.
    ports : dict
        Port positions in pixels. Must contain ``"choice_L"`` and
        ``"choice_R"``.
    choice : int
        Chosen side, 0 for left or 1 for right.
    target : int or None, optional
        Rewarded side, 0 for left or 1 for right. None or a missing value
        skips the ``target`` frame. Default is None.

    Returns
    -------
    dict of str to numpy.ndarray
        Angles in radians, wrapped to ``[-pi, pi)``. For each frame name
        ``axis``, ``chosen``, and, when given, ``target``, there are three
        entries. ``head_angle_<frame>_rad`` is the head direction.
        ``path_angle_<frame>_rad`` is the movement direction.
        ``head_path_misalignment_<frame>_rad`` is head direction minus
        movement direction. A last entry,
        ``head_path_alignment_invariant``, is the cosine of the head-path
        difference. It runs from -1 to 1, has no units, and is the same in
        every frame.

    Raises
    ------
    ValueError
        If ``choice`` or ``target`` is not 0 or 1, or if the ports are
        invalid.

    Notes
    -----
    The sign of the misalignment shows which way the head is rotated
    relative to the path. It does not by itself mean the animal is moving
    toward the chosen port.

    Examples
    --------
    The head points 30 degrees toward the right port while the body moves
    straight at the port wall. The animal chose the left port.

    >>> import numpy as np
    >>> from erpa.core.angular_frames import angular_frames
    >>> ports = {"choice_L": (900.0, 180.0), "choice_R": (900.0, 520.0)}
    >>> out = angular_frames(head=np.deg2rad(30.0), path=0.0, ports=ports, choice=0)
    >>> round(float(np.rad2deg(out["head_angle_axis_rad"])), 1)
    30.0
    >>> round(float(np.rad2deg(out["head_angle_chosen_rad"])), 1)
    -30.0
    >>> round(float(out["head_path_alignment_invariant"]), 3)
    0.866
    """
    _, _, alpha = axis_geometry(ports)
    head, path = np.broadcast_arrays(np.asarray(head, float), np.asarray(path, float))
    h, p = wrap(head - alpha), wrap(path - alpha)
    delta = wrap(head - path)
    signs = {"axis": 1, "chosen": 2 * _binary(choice, "choice") - 1}
    if target is not None and not pd.isna(target):
        signs["target"] = 2 * _binary(target, "target") - 1
    result = {}
    for frame, sign in signs.items():
        result[f"head_angle_{frame}_rad"] = wrap(sign * h)
        result[f"path_angle_{frame}_rad"] = wrap(sign * p)
        result[f"head_path_misalignment_{frame}_rad"] = wrap(sign * delta)
    # This is an invariant quantity, not a chosen-sign-coded quantity.
    result["head_path_alignment_invariant"] = np.cos(delta)
    return result
