"""Scalars sampled at center entry.

Note: ``vel_init`` indexes the saved ``trial["lin_vel"]`` array.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from erpa.core.angular_signals import EntryMeasureConfig, angular_measures_for_trial

# Six retained entry-frame angular measures (all carry the ``_init`` suffix).
SCALAR_ENTRY_ANGLE_COLUMNS = (
    "head_angle_chosen_rad",
    "head_angle_target_rad",
    "path_angle_chosen_rad",
    "path_angle_target_rad",
    "heading_error_chosen_rad",
    "head_path_alignment",
)
ENTRY_SCALAR_MAP = {name: f"{name}_init" for name in SCALAR_ENTRY_ANGLE_COLUMNS}
ENTRY_MEASURE_COLUMNS = ("vel_init", "dev_unc_init", *ENTRY_SCALAR_MAP.values())


def _entry_index(trial, n):
    value = trial.get("events", {}).get("center_entry")
    if value is None or isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number != int(number) or not 0 <= number < n:
        return None
    return int(number)


def entry_scalar_measures(
    trial: Mapping[str, Any],
    ports: Mapping,
    *,
    center: np.ndarray,
    axis: np.ndarray,
    side_sign: float,
    projected_chosen_distance: float,
    deviation_position: np.ndarray | None = None,
    config: EntryMeasureConfig | None = None,
) -> dict[str, float]:
    """Measure position, speed, and direction at the moment of center entry.

    Every trial gets a full set of values. When a value cannot be measured
    it is NaN. The trial is never dropped.

    ``dev_unc_init`` is the position along the decision axis at center
    entry, as a fraction of the center-to-chosen-port distance. Positive
    values lie toward the chosen port. The six direction measures are read
    at the center-entry frame from ``angular_measures_for_trial``. A
    direction is missing when the animal was not moving fast enough to
    define it.

    Parameters
    ----------
    trial : dict
        One trial from ``build_trials`` or ``load_session``.
    ports : dict
        Positions of ``"choice_L"`` and ``"choice_R"``, in pixels.
    center : numpy.ndarray, shape (2,)
        Center-port position, in pixels.
    axis : numpy.ndarray, shape (2,)
        Unit vector of the decision axis, from left port to right port.
    side_sign : float
        +1 when the chosen port lies in the positive direction of ``axis``,
        -1 otherwise.
    projected_chosen_distance : float
        Distance from the center port to the chosen port along ``axis``, in
        pixels.
    deviation_position : numpy.ndarray or None, optional
        Position used for ``dev_unc_init``, in pixels. None uses the centroid
        at center entry.
    config : EntryMeasureConfig or None, optional
        Smoothing and speed settings. None uses the defaults.

    Returns
    -------
    dict
        The eight entry measures:

        * ``vel_init``: centroid speed at center entry, in the units of
          ``trial["lin_vel"]``, normally cm/s.
        * ``dev_unc_init``: position along the decision axis, as a fraction
          of the center-to-chosen-port distance.
        * ``head_angle_chosen_rad_init``, ``head_angle_target_rad_init``,
          ``path_angle_chosen_rad_init``, ``path_angle_target_rad_init``:
          head and movement direction relative to the choice-axis
          perpendicular, in radians. Positive turns toward the chosen or
          rewarded port.
        * ``heading_error_chosen_rad_init``: angle between the head and the
          direct line to the chosen port, in radians.
        * ``head_path_alignment_init``: cosine of the head-to-movement
          angle, from -1 to 1.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import build_trials, compute_session_series
    >>> rng = np.random.default_rng(1)
    >>> ports = {"center": np.array([900.0, 350.0]),                 # pixels
    ...          "choice_L": np.array([900.0, 180.0]),
    ...          "choice_R": np.array([900.0, 520.0])}
    >>> behavior = pd.DataFrame({"trial": np.arange(1, 13),
    ...     "time": 10.0 + 6.0 * np.arange(12), "sampling": 0.3,
    ...     "rt": rng.uniform(0.4, 0.7, 12).round(3), "target": np.arange(12) % 2})
    >>> behavior["choice"] = np.where(behavior.trial.isin([4, 9]),
    ...                               1 - behavior.target, behavior.target)
    >>> behavior["error"] = (behavior.choice != behavior.target).astype(int)
    >>> keys, x, y, head = [0.0], [820.0], [350.0], [0.0]
    >>> for row in behavior.itertuples():
    ...     enter = (row.time - 6.0) * 25.0          # video frame of center entry
    ...     leave = enter + row.sampling * 25.0
    ...     arrive = leave + row.rt * 25.0
    ...     s = 1 if row.choice else -1              # +1 for the right port
    ...     dip, bow = rng.uniform(0.0, 30.0), rng.uniform(10.0, 40.0)   # pixels
    ...     keys += [enter - 15, enter, leave, leave + 4, (leave + arrive) / 2, arrive, arrive + 40]
    ...     x += [820.0, 860.0, 860.0, 855.0, 860.0 - bow, 860.0, 820.0]
    ...     y += [350.0, 350.0, 350.0, 350.0 - s * dip, 350.0 + s * 85.0, 350.0 + s * 170.0, 350.0]
    ...     head += [0.0, 0.0, 0.0, -s * 0.3, s * 0.8, s * 0.5, 0.0]       # radians
    >>> frame = np.arange(int(keys[-1]) + 50)
    >>> cx, cy, h = (np.interp(frame, keys, v) for v in (x, y, head))
    >>> ear = 8.0 * np.c_[np.sin(h), -np.cos(h)]          # half the ear-to-ear line
    >>> pose = {"leftear": (np.c_[cx, cy] + ear)[:, :, None],
    ...         "rightear": (np.c_[cx, cy] - ear)[:, :, None]}
    >>> series = compute_session_series(pose, framerate=25.0,
    ...     posterior_nodes=("leftear", "rightear"), heading_node=None,
    ...     pixel_to_cm=4.0 / 170.0)
    >>> trials = build_trials(behavior, series, frame0_time=4.0, sync_time_s=10.0)
    >>> from erpa.spatiotemporal.entry import entry_scalar_measures
    >>> from erpa.spatiotemporal.spatial import decision_axis
    >>> center, axis, d_right, d_left = decision_axis(ports)
    >>> trial = trials[1]                                # chose the right port
    >>> out = entry_scalar_measures(trial, ports, center=center, axis=axis,
    ...     side_sign=1.0, projected_chosen_distance=d_right)
    >>> round(out["vel_init"], 2)                     # cm/s
    0.78
    >>> round(out["dev_unc_init"], 2)                 # entered on the center line
    0.0
    >>> round(out["head_path_alignment_init"], 2)     # head points where it moves
    1.0
    """
    cfg = config or EntryMeasureConfig()
    out = {name: np.nan for name in ENTRY_MEASURE_COLUMNS}
    xy = np.asarray(trial.get("centroid", []), dtype=float)
    if xy.ndim != 2 or xy.shape[1:] != (2,) or not len(xy):
        return out
    j = _entry_index(trial, len(xy))
    if j is None:
        return out

    lv = np.asarray(trial.get("lin_vel", []), dtype=float)
    if lv.ndim == 1 and j < len(lv) and np.isfinite(lv[j]):
        out["vel_init"] = float(lv[j])

    point = (
        xy[j] if deviation_position is None else np.asarray(deviation_position, float)
    )
    if (
        point.shape == (2,)
        and np.isfinite(point).all()
        and np.isfinite(projected_chosen_distance)
        and projected_chosen_distance > 0
    ):
        # + = toward chosen port, - = toward unchosen port
        out["dev_unc_init"] = float(
            side_sign * ((point - center) @ axis) / projected_chosen_distance
        )

    try:
        angular = angular_measures_for_trial(trial, ports, cfg)
    except ValueError:
        # The six direction measures stay NaN when the trial cannot support them.
        return out
    out.update(
        {
            ENTRY_SCALAR_MAP[name]: float(angular[name][j])
            for name in SCALAR_ENTRY_ANGLE_COLUMNS
        }
    )
    return out
