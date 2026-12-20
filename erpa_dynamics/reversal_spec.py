"""Shared reversal settings and signal definitions (no plotting or backend imports)."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

REVERSAL_ALGORITHM = "gap_aware_deadband_confirmation_v1"


@dataclass(frozen=True)
class ReversalConfig:
    """Settings for counting direction reversals during the decision movement.

    A reversal is a switch in the sign of a signal, such as velocity along
    the choice axis or head turning rate. Each signal has a dead band around
    zero. A new direction counts only once the signal leaves the band on the
    other side. Missing frames and time gaps reset the direction. They never
    create a reversal. These values are working settings. They have not
    been validated as cutoffs.

    Parameters
    ----------
    choice_axis_floor_norm_s : float, optional
        Dead band for velocity along the choice axis, in port spacings per
        second. Default is 0.05.
    head_yaw_floor_rad_s : float, optional
        Dead band for head turning rate, in radians per second.
        Default is 0.10.
    curvature_floor_rad_px : float, optional
        Dead band for path curvature, in radians per pixel. Default is 0.001.
    min_path_speed_px_s : float, optional
        Slowest centroid speed at which path curvature is defined, in pixels
        per second. Default is 2.0.
    min_run_samples : int, optional
        Frames in a row outside the dead band needed to accept a new
        direction. The reversal is placed where it is confirmed. Default
        is 1.
    max_gap_frames : float, optional
        Largest gap between samples, as a multiple of the frame interval,
        that does not reset the direction. Must be larger than 1.
        Default is 1.5.
    endpoint_tolerance_frames : float, optional
        How far, in frames, the data may fall short of the decision-window
        ends and still count as complete. Default is 1.05.
    min_valid_fraction : float, optional
        Fraction of the decision window, from 0 to 1, that must contain usable
        samples for a count to be reported. Default is 1.0.
    movement_direction_floor : float, optional
        Dead band for the movement-direction contrast, which runs from -2 to
        2 and has no unit. Default is 0.1.
    heading_direction_floor : float, optional
        Dead band for the head-direction contrast, which runs from -2 to 2.
        Default is 0.1.
    cross_track_floor_norm_s : float, optional
        Dead band for cross-axis velocity, in port spacings per second.
        Default is 0.05.
    radial_floor_norm_s : float, optional
        Dead band for speed toward or away from a port, in port spacings per
        second. Default is 0.05.

    Raises
    ------
    ValueError
        If a dead band is negative or not finite, or another setting is out
        of range.

    Examples
    --------
    >>> from erpa_dynamics.reversal_spec import ReversalConfig
    >>> ReversalConfig().head_yaw_floor_rad_s
    0.1

    Require two frames in a row before a new direction counts.

    >>> strict = ReversalConfig(min_run_samples=2, head_yaw_floor_rad_s=0.2)
    >>> strict.min_run_samples, strict.head_yaw_floor_rad_s
    (2, 0.2)
    """

    choice_axis_floor_norm_s: float = 0.05
    head_yaw_floor_rad_s: float = 0.10
    curvature_floor_rad_px: float = 0.001
    min_path_speed_px_s: float = 2.0
    min_run_samples: int = 1
    max_gap_frames: float = 1.5
    endpoint_tolerance_frames: float = 1.05
    min_valid_fraction: float = 1.0
    movement_direction_floor: float = 0.1
    heading_direction_floor: float = 0.1
    cross_track_floor_norm_s: float = 0.05
    radial_floor_norm_s: float = 0.05

    def __post_init__(self):
        for name in (
            "choice_axis_floor_norm_s",
            "head_yaw_floor_rad_s",
            "curvature_floor_rad_px",
            "min_path_speed_px_s",
            "movement_direction_floor",
            "heading_direction_floor",
            "cross_track_floor_norm_s",
            "radial_floor_norm_s",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if (
            isinstance(self.min_run_samples, bool)
            or int(self.min_run_samples) != self.min_run_samples
            or self.min_run_samples < 1
        ):
            raise ValueError("min_run_samples must be a positive integer.")
        if not np.isfinite(self.max_gap_frames) or self.max_gap_frames <= 1:
            raise ValueError("max_gap_frames must be > 1.")
        if (
            not np.isfinite(self.endpoint_tolerance_frames)
            or self.endpoint_tolerance_frames < 0
        ):
            raise ValueError(
                "endpoint_tolerance_frames must be finite and nonnegative."
            )
        if (
            not np.isfinite(self.min_valid_fraction)
            or not 0 <= self.min_valid_fraction <= 1
        ):
            raise ValueError("min_valid_fraction must be between zero and one.")


@dataclass(frozen=True)
class ReversalMeasure:
    """Definition of one kind of direction reversal.

    Attributes
    ----------
    name : str
        Short name, for example ``"head_yaw"``.
    source : str
        Frame-by-frame signal whose sign changes are counted.
    floor_attribute : str
        Name of the ``ReversalConfig`` setting that contains its dead band.
    speed_gate : bool
        True when the signal is defined only above the speed threshold.
    label : str
        Readable name.
    description : str
        One-sentence definition.
    prefix : str
        Start of the output column names, ``"decision_<name>"``.
    count : str
        Name of the full count column.
    event : str
        Name of the frame-by-frame event column.
    short_count : str
        Short name of the count column used in trial tables.

    Examples
    --------
    >>> from erpa_dynamics.reversal_spec import select_reversal_measures
    >>> yaw = select_reversal_measures(["head_yaw"])[0]
    >>> yaw.source, yaw.floor_attribute
    ('head_yaw_rate', 'head_yaw_floor_rad_s')
    >>> yaw.count, yaw.short_count
    ('decision_head_yaw_reversal_count', 'head_yaw_rev_count')
    """
    name: str
    source: str
    floor_attribute: str
    speed_gate: bool
    label: str
    description: str

    @property
    def prefix(self):
        """Start of the output column names, ``"decision_<name>"``."""
        return "decision_" + self.name

    @property
    def count(self):
        """Name of the full count column, ``"decision_<name>_reversal_count"``."""
        return self.prefix + "_reversal_count"

    @property
    def event(self):
        """Name of the frame-by-frame event column, ``"decision_<name>_reversal_event"``."""
        return self.prefix + "_reversal_event"

    @property
    def short_count(self):
        """Short name of the count column used in trial tables, such as ``"head_yaw_rev_count"``."""
        return SHORT_REVERSAL_COUNT_NAMES[self.name]


SHORT_REVERSAL_COUNT_NAMES = {
    "choice_axis": "choice_ax_rev_count",
    "head_yaw": "head_yaw_rev_count",
    "path_curvature": "path_curv_rev_count",
    "movement_direction": "mov_dir_rev_count",
    "heading_direction": "head_dir_rev_count",
    "cross_track": "xtrack_rev_count",
    "radial_chosen": "rad_cho_rev_count",
    "radial_unchosen": "rad_unc_rev_count",
}

DEFAULT_SCALAR_REVERSAL_FAMILIES = (
    "choice_axis",
    "movement_direction",
    "radial_unchosen",
    "head_yaw",
    "heading_direction",
)


REVERSAL_MEASURES = (
    ReversalMeasure(
        "choice_axis",
        "choice_axis_velocity_norm_s",
        "choice_axis_floor_norm_s",
        False,
        "Choice-axis",
        "Direction switches in chosen-coded choice-axis velocity.",
    ),
    ReversalMeasure(
        "head_yaw",
        "head_yaw_rate",
        "head_yaw_floor_rad_s",
        False,
        "Head-yaw",
        "Switches in the direction of signed head rotation.",
    ),
    ReversalMeasure(
        "path_curvature",
        "curvature_rad_px",
        "curvature_floor_rad_px",
        True,
        "Path-curvature",
        "Switches in signed path curvature, not total turning.",
    ),
    ReversalMeasure(
        "movement_direction",
        "movement_choice_contrast",
        "movement_direction_floor",
        False,
        "Movement-direction",
        "Switches in relative movement alignment favoring chosen versus unchosen.",
    ),
    ReversalMeasure(
        "heading_direction",
        "heading_choice_contrast",
        "heading_direction_floor",
        False,
        "Heading-direction",
        "Switches in relative head alignment favoring chosen versus unchosen; not yaw reversals.",
    ),
    ReversalMeasure(
        "cross_track",
        "cross_track_velocity_norm_s",
        "cross_track_floor_norm_s",
        True,
        "Cross-track",
        "Direction switches perpendicular to the direct center-to-chosen path.",
    ),
    ReversalMeasure(
        "radial_chosen",
        "radial_speed_chosen_norm_s",
        "radial_floor_norm_s",
        True,
        "Radial-chosen",
        "Switches between approach to and retreat from the chosen port.",
    ),
    ReversalMeasure(
        "radial_unchosen",
        "radial_speed_unchosen_norm_s",
        "radial_floor_norm_s",
        True,
        "Radial-unchosen",
        "Switches between approach to and retreat from the unchosen port.",
    ),
)


def select_reversal_measures(families=None):
    """Choose reversal kinds by short name, in the order given.

    Parameters
    ----------
    families : str or sequence of str or None, optional
        Short names such as ``"choice_axis"`` or ``"head_yaw"``. None
        selects every kind.

    Returns
    -------
    tuple of ReversalMeasure
        The definitions, in the order requested.

    Raises
    ------
    ValueError
        If a name is unknown or repeated.

    Examples
    --------
    >>> from erpa_dynamics.reversal_spec import select_reversal_measures
    >>> [m.short_count for m in select_reversal_measures(["head_yaw", "choice_axis"])]
    ['head_yaw_rev_count', 'choice_ax_rev_count']
    >>> len(select_reversal_measures())
    8
    """
    if families is None:
        return REVERSAL_MEASURES
    names = [families] if isinstance(families, str) else list(families)
    lookup = {m.name: m for m in REVERSAL_MEASURES}
    if not names or len(set(names)) != len(names):
        raise ValueError("Select at least one reversal family without duplicates.")
    unknown = set(names) - set(lookup)
    if unknown:
        raise ValueError(
            f"Unknown reversal families: {sorted(unknown)}; choose {list(lookup)}."
        )
    return tuple(lookup[n] for n in names)
