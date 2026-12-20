"""Canonical continuous-measure schema for ERPA Dynamics.

This module is the single source of truth for public names, display metadata,
named output profiles, speed-gating status, and wrapped-angle
handling. The numerical calculations are in :mod:`erpa_dynamics.continuous`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from erpa._identity import ANIMAL_COLUMNS, SESSION_COLUMNS


@dataclass(frozen=True)
class ContinuousMeasureInfo:
    """Description of one frame-by-frame measure.

    Every frame-by-frame measure has one of these records. Together they
    set names, units, plot labels, and handling rules in one place.

    Attributes
    ----------
    label : str
        Readable name for plots and tables.
    unit_template : str
        Unit, where ``{coord}`` stands for the position unit, usually
        pixels, and ``{linear}`` for the distance unit, usually cm.
        ``continuous_measure_catalog`` fills them in.
    family : str
        Kind of measure, for example ``"position"``, ``"propulsion"``, or
        ``"orientation"``.
    description : str
        One-sentence definition.
    angle_derivative_order : int or None, optional
        0 for an angle, 1 for a turning rate, and so on. None for a measure
        that is not an angle.
    gated_by_speed : bool, optional
        True when the measure is missing in frames where the animal moves
        slower than the speed threshold.
    wrapped_angle : bool, optional
        True when the measure is an angle wrapped to ``[-pi, pi)``.
    plot_kind : str, optional
        How the Viewer draws it, for example ``"line"``.
    coordinate_frame : str, optional
        The reference from which the measure is taken.
    viewer_family : str or None, optional
        Group heading in the Viewer. None uses the family.

    Examples
    --------
    >>> from erpa_dynamics.schema import MEASURE_INFO
    >>> info = MEASURE_INFO["head_yaw_rate"]
    >>> info.label, info.unit_template, info.angle_derivative_order
    ('Head yaw rate', 'rad/s', 1)
    """

    label: str
    unit_template: str
    family: str
    description: str
    angle_derivative_order: int | None = None
    gated_by_speed: bool = False
    wrapped_angle: bool = False
    plot_kind: str = "line"
    coordinate_frame: str = "saved arena"
    viewer_family: str | None = None


IDENTIFIER_COLUMNS = ("idx", "trial", "choice")
# Copy available trial labels without inferring values for absent fields.
TRIAL_METADATA_COLUMNS = (
    "trial_type",
    "cue",
    "target",
    "error",
    *SESSION_COLUMNS,
    *ANIMAL_COLUMNS,
    "trial_uid",
)
TIME_COLUMNS = ("frame", "time_abs_s", "time_s")
EVENT_TIME_COLUMNS = (
    "center_entry_time_s",
    "center_exit_time_s",
    "choice_entry_time_s",
)
METADATA_COLUMNS = (
    IDENTIFIER_COLUMNS + TRIAL_METADATA_COLUMNS + TIME_COLUMNS + EVENT_TIME_COLUMNS
)

UNCHOSEN_AXIS_POSITION_MEASURE = "deviation_unchosen_axis_norm"
UNCHOSEN_AXIS_VELOCITY_MEASURE = "unchosen_axis_velocity_norm_s"
PRIMARY_UNCHOSEN_DEVIATION_MEASURE = UNCHOSEN_AXIS_POSITION_MEASURE


MEASURE_INFO: dict[str, ContinuousMeasureInfo] = {
    "frame": ContinuousMeasureInfo(
        "Frame",
        "frame",
        "metadata",
        "Index within the saved trial arrays; not necessarily an absolute video frame.",
        None,
        False,
        False,
        viewer_family="Metadata",
    ),
    "time_abs_s": ContinuousMeasureInfo(
        "Absolute time",
        "s",
        "metadata",
        "Recorded or reconstructed trial time.",
        None,
        False,
        False,
        viewer_family="Metadata",
    ),
    "time_s": ContinuousMeasureInfo(
        "Event-relative time",
        "s",
        "metadata",
        "Time relative to the configured start event.",
        None,
        False,
        False,
        viewer_family="Metadata",
    ),
    "center_entry_time_s": ContinuousMeasureInfo(
        "Center-entry time",
        "s",
        "metadata",
        "Time of center entry relative to the configured start event.",
        None,
        False,
        False,
        viewer_family="Metadata",
    ),
    "center_exit_time_s": ContinuousMeasureInfo(
        "Center-exit time",
        "s",
        "metadata",
        "Time of center exit relative to the configured start event.",
        None,
        False,
        False,
        viewer_family="Metadata",
    ),
    "choice_entry_time_s": ContinuousMeasureInfo(
        "Choice-entry time",
        "s",
        "metadata",
        "Time of choice entry relative to the configured start event.",
        None,
        False,
        False,
        viewer_family="Metadata",
    ),
    "x_raw": ContinuousMeasureInfo(
        "Raw centroid x",
        "{coord}",
        "position",
        "Unsmoothed centroid x position.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "y_raw": ContinuousMeasureInfo(
        "Raw centroid y",
        "{coord}",
        "position",
        "Unsmoothed centroid y position.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "x": ContinuousMeasureInfo(
        "Centroid x",
        "{coord}",
        "position",
        "Smoothed centroid x position.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "y": ContinuousMeasureInfo(
        "Centroid y",
        "{coord}",
        "position",
        "Smoothed centroid y position.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "centroid_vx_px_s": ContinuousMeasureInfo(
        "Centroid x velocity",
        "{coord}/s",
        "propulsion",
        "Horizontal centroid velocity.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "centroid_vy_px_s": ContinuousMeasureInfo(
        "Centroid y velocity",
        "{coord}/s",
        "propulsion",
        "Vertical centroid velocity.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "centroid_speed_px_s": ContinuousMeasureInfo(
        "Centroid speed",
        "{coord}/s",
        "propulsion",
        "Magnitude of centroid velocity.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "lin_speed_raw": ContinuousMeasureInfo(
        "Raw linear speed",
        "{linear}/s",
        "propulsion",
        "Unsmoothed package or centroid-derived linear speed.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "lin_speed": ContinuousMeasureInfo(
        "Linear speed",
        "{linear}/s",
        "propulsion",
        "Smoothed saved ERPA scalar speed (cm/s).",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "axis_position_norm": ContinuousMeasureInfo(
        "Choice-axis position",
        "normalized distance",
        "position",
        "Position on the left-right decision axis.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "choice_axis_progress_norm": ContinuousMeasureInfo(
        "Chosen-axis progress",
        "normalized distance",
        "position",
        "Progress along the choice axis toward the selected port.",
        None,
        False,
        False,
        viewer_family="Position",
    ),
    "deviation_unchosen_axis_norm": ContinuousMeasureInfo(
        "Unchosen-axis position",
        "normalized distance",
        "position",
        "Signed choice-axis position; positive values point toward the ultimately unchosen port.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "deviation_from_center_entry_norm": ContinuousMeasureInfo(
        "Deviation from center-entry baseline",
        "normalized distance",
        "position",
        "Change in unchosen-axis position relative to its interpolated value at center entry.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "deviation_from_center_exit_norm": ContinuousMeasureInfo(
        "Deviation from center-exit baseline",
        "normalized distance",
        "position",
        "Change in unchosen-axis position relative to its interpolated value at center exit.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "along_chosen_norm": ContinuousMeasureInfo(
        "Direct-path progress",
        "normalized distance",
        "position",
        "Progress along the center-to-chosen path.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "cross_track_offset_norm": ContinuousMeasureInfo(
        "Cross-track offset",
        "normalized distance",
        "position",
        "Signed displacement perpendicular to the direct center-to-chosen path.",
        None,
        False,
        False,
        viewer_family="Position",
    ),
    "choice_axis_velocity_norm_s": ContinuousMeasureInfo(
        "Chosen-axis velocity",
        "normalized distance/s",
        "propulsion",
        "Velocity along the choice axis toward chosen.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "unchosen_axis_velocity_norm_s": ContinuousMeasureInfo(
        "Unchosen-axis velocity",
        "normalized distance/s",
        "propulsion",
        "Velocity along the choice axis toward the ultimately unchosen port; exactly the negative of chosen-axis velocity.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "along_chosen_velocity_norm_s": ContinuousMeasureInfo(
        "Direct-path velocity",
        "normalized distance/s",
        "propulsion",
        "Velocity along the direct center-to-chosen path.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "cross_track_velocity_norm_s": ContinuousMeasureInfo(
        "Cross-track velocity",
        "normalized distance/s",
        "redirection",
        "Rate of change of cross-track offset.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "distance_chosen_norm": ContinuousMeasureInfo(
        "Distance to chosen",
        "normalized distance",
        "position",
        "Distance from centroid to the chosen port.",
        None,
        False,
        False,
        viewer_family="Position",
    ),
    "distance_unchosen_norm": ContinuousMeasureInfo(
        "Distance to unchosen",
        "normalized distance",
        "position",
        "Distance from centroid to the unchosen port.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "proximity_choice_contrast": ContinuousMeasureInfo(
        "Proximity choice contrast",
        "normalized distance",
        "position",
        "Distance to unchosen minus distance to chosen.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "proximity_choice_rate": ContinuousMeasureInfo(
        "Proximity-choice contrast rate",
        "normalized distance/s",
        "propulsion",
        "Time derivative of chosen proximity contrast.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "distance_from_center_norm": ContinuousMeasureInfo(
        "Distance from center",
        "normalized distance",
        "position",
        "Straight-line distance from the center port.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "distance_from_direct_choice_path_norm": ContinuousMeasureInfo(
        "Distance from direct choice path",
        "normalized distance",
        "position",
        "Absolute orthogonal distance from the direct center-to-chosen path.",
        None,
        False,
        False,
        viewer_family="Centroid",
    ),
    "radial_speed_chosen_norm_s": ContinuousMeasureInfo(
        "Radial velocity toward chosen",
        "normalized distance/s",
        "propulsion",
        "Rate of approach to the chosen port.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "radial_speed_unchosen_norm_s": ContinuousMeasureInfo(
        "Radial velocity toward unchosen",
        "normalized distance/s",
        "propulsion",
        "Rate of approach to the unchosen port.",
        None,
        False,
        False,
        viewer_family="Translation and approach",
    ),
    "path_angle": ContinuousMeasureInfo(
        "Movement direction",
        "rad",
        "redirection",
        "Direction of centroid displacement.",
        0,
        True,
        True,
        viewer_family="Path direction and turning",
    ),
    "path_turn_angle": ContinuousMeasureInfo(
        "Path turning angle",
        "rad/frame",
        "redirection",
        "Wrapped framewise change in movement direction.",
        0,
        True,
        True,
        viewer_family="Path direction and turning",
    ),
    "path_turn_rate": ContinuousMeasureInfo(
        "Path turning rate",
        "rad/s",
        "redirection",
        "Time derivative of movement direction.",
        1,
        True,
        False,
        viewer_family="Path direction and turning",
    ),
    "abs_path_turn_rate": ContinuousMeasureInfo(
        "Absolute path turning rate",
        "rad/s",
        "redirection",
        "Magnitude of path turning rate.",
        1,
        True,
        False,
        viewer_family="Path direction and turning",
    ),
    "curvature_rad_px": ContinuousMeasureInfo(
        "Path curvature",
        "rad/{coord}",
        "redirection",
        "Path turning rate divided by centroid speed.",
        None,
        True,
        False,
        viewer_family="Path direction and turning",
    ),
    "abs_curvature_rad_px": ContinuousMeasureInfo(
        "Absolute path curvature",
        "rad/{coord}",
        "redirection",
        "Magnitude of path curvature.",
        None,
        True,
        False,
        viewer_family="Path direction and turning",
    ),
    "path_choice_axis_angle_rad": ContinuousMeasureInfo(
        "Path angle relative to chosen axis",
        "rad",
        "redirection",
        "Signed movement-direction angle relative to the chosen decision axis.",
        0,
        True,
        True,
        viewer_family="Path direction and turning",
    ),
    "movement_to_chosen": ContinuousMeasureInfo(
        "Movement alignment with chosen",
        "cosine",
        "direction",
        "Cosine alignment of movement with the chosen port.",
        None,
        True,
        False,
        viewer_family="Path direction and turning",
    ),
    "movement_to_unchosen": ContinuousMeasureInfo(
        "Movement alignment with unchosen",
        "cosine",
        "direction",
        "Cosine alignment of movement with the unchosen port.",
        None,
        True,
        False,
        viewer_family="Path direction and turning",
    ),
    "movement_choice_contrast": ContinuousMeasureInfo(
        "Movement choice contrast",
        "Δcos",
        "direction",
        "Relative movement-direction alignment with chosen versus unchosen.",
        None,
        True,
        False,
        viewer_family="Path direction and turning",
    ),
    "movement_choice_rate": ContinuousMeasureInfo(
        "Movement-choice contrast rate",
        "1/s",
        "redirection",
        "Derivative of movement chosen-minus-unchosen contrast.",
        None,
        True,
        False,
        viewer_family="Path direction and turning",
    ),
    "head_angle": ContinuousMeasureInfo(
        "Head direction",
        "rad",
        "orientation",
        "Arena-referenced, wrapped angle of the ear-midpoint-to-nose vector; signed radians. Not eye gaze or body orientation.",
        0,
        False,
        True,
        viewer_family="Head orientation and turning",
    ),
    "head_turn_angle": ContinuousMeasureInfo(
        "Head turning angle",
        "rad/frame",
        "orientation",
        "Wrapped framewise change in head direction.",
        0,
        False,
        True,
        viewer_family="Head orientation and turning",
    ),
    "head_yaw_rate": ContinuousMeasureInfo(
        "Head yaw rate",
        "rad/s",
        "orientation",
        "Signed derivative of smoothed unwrapped head angle.",
        1,
        False,
        False,
        viewer_family="Head orientation and turning",
    ),
    "abs_head_yaw_rate": ContinuousMeasureInfo(
        "Absolute head yaw rate",
        "rad/s",
        "orientation",
        "Magnitude of head yaw rate.",
        1,
        False,
        False,
        viewer_family="Head orientation and turning",
    ),
    "heading_to_chosen_axis": ContinuousMeasureInfo(
        "Heading along chosen axis",
        "cosine",
        "orientation",
        "Cosine alignment with the signed choice axis.",
        None,
        False,
        False,
        viewer_family="Head orientation and turning",
    ),
    "heading_to_chosen": ContinuousMeasureInfo(
        "Heading alignment with chosen",
        "cosine",
        "orientation",
        "Cosine alignment of head direction with the chosen port.",
        None,
        False,
        False,
        viewer_family="Head orientation and turning",
    ),
    "heading_to_unchosen": ContinuousMeasureInfo(
        "Heading alignment with unchosen",
        "cosine",
        "orientation",
        "Cosine alignment of head direction with the unchosen port.",
        None,
        False,
        False,
        viewer_family="Head orientation and turning",
    ),
    "heading_choice_contrast": ContinuousMeasureInfo(
        "Heading choice contrast",
        "Δcos",
        "orientation",
        "Relative head alignment with chosen versus unchosen.",
        None,
        False,
        False,
        viewer_family="Head orientation and turning",
    ),
    "heading_choice_rate": ContinuousMeasureInfo(
        "Heading-choice contrast rate",
        "1/s",
        "orientation",
        "Time derivative of chosen-minus-unchosen cosine heading alignment.",
        None,
        False,
        False,
        viewer_family="Head orientation and turning",
    ),
    "heading_error_chosen_rad": ContinuousMeasureInfo(
        "Heading error to chosen",
        "rad",
        "orientation",
        "Signed angular error between head direction and the bearing to the chosen port.",
        0,
        False,
        True,
        viewer_family="Head orientation and turning",
    ),
    "heading_error_unchosen_rad": ContinuousMeasureInfo(
        "Heading error to unchosen",
        "rad",
        "orientation",
        "Signed angular error between head direction and the bearing to the unchosen port.",
        0,
        False,
        True,
        viewer_family="Head orientation and turning",
    ),
    "head_choice_axis_angle_rad": ContinuousMeasureInfo(
        "Head angle relative to chosen axis",
        "rad",
        "orientation",
        "Signed head-direction angle relative to the chosen decision axis.",
        0,
        False,
        True,
        viewer_family="Head orientation and turning",
    ),
    "head_path_misalignment": ContinuousMeasureInfo(
        "Head-path misalignment",
        "rad",
        "coordination",
        "Wrapped angle between head and movement directions.",
        0,
        True,
        True,
        viewer_family="Head–path coordination",
    ),
    "head_path_alignment": ContinuousMeasureInfo(
        "Head-path alignment",
        "cosine",
        "coordination",
        "Cosine of head-path misalignment.",
        None,
        True,
        False,
        viewer_family="Head–path coordination",
    ),
    "cumulative_path_px": ContinuousMeasureInfo(
        "Cumulative path length",
        "{coord}",
        "integrated",
        "Cumulative centroid path length from center entry through choice entry.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "cumulative_abs_head_turn_rad": ContinuousMeasureInfo(
        "Cumulative absolute head turning",
        "rad",
        "integrated",
        "Cumulative absolute framewise head turning from center entry through choice entry.",
        0,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "cumulative_abs_path_turn_rad": ContinuousMeasureInfo(
        "Cumulative absolute path turning",
        "rad",
        "integrated",
        "Cumulative absolute framewise path turning from center entry through choice entry.",
        0,
        True,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_cumulative_path_norm": ContinuousMeasureInfo(
        "Decision cumulative path length",
        "normalized distance",
        "integrated",
        "Cumulative path length from center entry onward.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_cumulative_abs_choice_axis_motion_norm": ContinuousMeasureInfo(
        "Decision cumulative choice-axis motion",
        "normalized distance",
        "integrated",
        "Cumulative absolute choice-axis displacement from center entry onward.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_cumulative_abs_xtrack_motion_norm": ContinuousMeasureInfo(
        "Decision cumulative cross-track motion",
        "normalized distance",
        "integrated",
        "Cumulative absolute cross-track displacement from center entry onward.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_cumulative_abs_path_turn_rad": ContinuousMeasureInfo(
        "Decision cumulative path turning",
        "rad",
        "integrated",
        "Cumulative absolute path turning from center entry onward.",
        0,
        True,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_cumulative_abs_head_turn_rad": ContinuousMeasureInfo(
        "Decision cumulative head turning",
        "rad",
        "integrated",
        "Cumulative absolute head turning from center entry onward.",
        0,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_cumulative_unchosen_path_norm": ContinuousMeasureInfo(
        "Decision path toward unchosen",
        "normalized distance",
        "integrated",
        "Cumulative path distance accrued while choice-axis velocity points toward the unchosen option.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_time_moving_unchosen_s": ContinuousMeasureInfo(
        "Time moving toward unchosen",
        "s",
        "integrated",
        "Cumulative decision time with unchosen-directed choice-axis velocity above the configured dead band.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_time_heading_unchosen_s": ContinuousMeasureInfo(
        "Time heading toward unchosen",
        "s",
        "integrated",
        "Cumulative decision time with heading choice contrast below zero.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_low_speed_time_s": ContinuousMeasureInfo(
        "Low-speed decision time",
        "s",
        "integrated",
        "Cumulative decision time below the configured path-speed threshold.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_choice_axis_reversal_count": ContinuousMeasureInfo(
        "Choice-axis reversal count",
        "count",
        "integrated",
        "Running count of robust sign reversals in choice-axis velocity after center entry.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "decision_head_yaw_reversal_count": ContinuousMeasureInfo(
        "Head-yaw reversal count",
        "count",
        "integrated",
        "Running count of robust sign reversals in head yaw rate after center entry.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "path_efficiency": ContinuousMeasureInfo(
        "Path efficiency",
        "ratio",
        "integrated",
        "Straight-line displacement from center divided by cumulative decision path length.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "excess_path_length_norm": ContinuousMeasureInfo(
        "Excess path length",
        "normalized distance",
        "integrated",
        "Decision path length in excess of straight-line displacement from center.",
        None,
        False,
        False,
        viewer_family="Accumulation and reversals",
    ),
    "post_peak_recovery_norm": ContinuousMeasureInfo(
        "Post-peak deviation recovery",
        "normalized distance",
        "descriptive",
        "Recovery from the trial-global maximum unchosen deviation; uses the whole trial and is intended for visualization only.",
        None,
        False,
        False,
        viewer_family="Retrospective recovery",
    ),
    "path_distance_after_peak_deviation_norm": ContinuousMeasureInfo(
        "Path distance after peak deviation",
        "normalized distance",
        "descriptive",
        "Cumulative path distance after the trial-global maximum unchosen deviation; uses the whole trial.",
        None,
        False,
        False,
        viewer_family="Retrospective recovery",
    ),
}

# Angular measures shared by extraction and the Viewer.
from .reversal_spec import REVERSAL_MEASURES

for frame, frame_label in (
    ("axis", "right-axis"),
    ("chosen", "chosen-mirrored"),
    ("target", "target-mirrored"),
):
    for subject, title, family in (
        ("head_angle", "Head angle", "orientation"),
        ("path_angle", "Path angle", "direction"),
        ("head_path_misalignment", "Head–path misalignment", "coordination"),
    ):
        key = f"{subject}_{frame}_rad"
        MEASURE_INFO[key] = ContinuousMeasureInfo(
            f"{title} ({frame_label})",
            "rad",
            family,
            (
                "Signed head-minus-path rotation in the indicated frame."
                if subject == "head_path_misalignment"
                else "Signed angle relative to the choice-axis perpendicular, NOT the animal-to-port bearing."
            ),
            0,
            subject != "head_angle",
            True,
            coordinate_frame=frame_label,
        )
MEASURE_INFO["head_to_chosen_cos"] = ContinuousMeasureInfo(
    "Head angle (chosen-mirrored): cosine",
    "cosine",
    "orientation",
    "Cosine of chosen-mirrored head angle relative to the choice-axis perpendicular.",
    None,
    False,
    False,
    coordinate_frame="chosen-mirrored",
    viewer_family="Head orientation and turning",
)
MEASURE_INFO["head_to_chosen_sin"] = ContinuousMeasureInfo(
    "Head angle (chosen-mirrored): sine",
    "sine",
    "orientation",
    "Sine of chosen-mirrored head angle relative to the choice-axis perpendicular.",
    None,
    False,
    False,
    coordinate_frame="chosen-mirrored",
    viewer_family="Head orientation and turning",
)
MEASURE_INFO["path_to_chosen_cos"] = ContinuousMeasureInfo(
    "Path angle (chosen-mirrored): cosine",
    "cosine",
    "direction",
    "Cosine of chosen-mirrored path angle relative to the choice-axis perpendicular.",
    None,
    True,
    False,
    coordinate_frame="chosen-mirrored",
    viewer_family="Path direction and turning",
)
MEASURE_INFO["path_to_chosen_sin"] = ContinuousMeasureInfo(
    "Path angle (chosen-mirrored): sine",
    "sine",
    "direction",
    "Sine of chosen-mirrored path angle relative to the choice-axis perpendicular.",
    None,
    True,
    False,
    coordinate_frame="chosen-mirrored",
    viewer_family="Path direction and turning",
)
MEASURE_INFO["head_path_alignment_invariant"] = ContinuousMeasureInfo(
    "Head–path alignment (invariant)",
    "cosine",
    "coordination",
    "Cosine of head-minus-path direction, unchanged under choice mirroring.",
    gated_by_speed=True,
)
MEASURE_INFO["path_error_chosen_rad"] = ContinuousMeasureInfo(
    "Path angle error to chosen port",
    "rad",
    "direction",
    "Wrapped movement direction minus instantaneous animal-to-chosen-port bearing.",
    0,
    True,
    True,
    coordinate_frame="animal-to-chosen-port bearing",
)
for m in REVERSAL_MEASURES:
    for name, event in ((m.count, False), (m.event, True)):
        MEASURE_INFO[name] = ContinuousMeasureInfo(
            m.label + (" reversal event" if event else " reversal count"),
            "0 / 1" if event else "count",
            "integrated",
            m.description
            + " Center entry through choice entry; gaps reset direction; post-choice counts are held. Total validity is reported separately.",
            gated_by_speed=m.speed_gate or m.name == "movement_direction",
            plot_kind="step",
        )

# The core profile removes exact sign aliases and most high-order derivatives
# while preserving position, propulsion, orientation, post-onset path shape,
# and integrated movement. Empirical validation established choice-axis
# position—not cross-track offset—as the primary unchosen-excursion signal for
# the current collinear rig.
MEASURE_PROFILES: dict[str, tuple[str, ...]] = {
    "core": (
        # Choice-related position and directional movement
        "deviation_unchosen_axis_norm",
        "unchosen_axis_velocity_norm_s",
        "cross_track_offset_norm",
        "proximity_choice_contrast",
        # Propulsion
        "lin_speed",
        "radial_speed_chosen_norm_s",
        # Orientation
        "head_angle",
        "head_yaw_rate",
        "heading_choice_contrast",
        "heading_choice_rate",
        # Post-onset movement shape
        "path_turn_rate",
        "curvature_rad_px",
        "movement_choice_contrast",
        # Integrated movement
        "cumulative_path_px",
        "cumulative_abs_head_turn_rad",
    ),
    "onset": (
        # Signals defined independently of path-direction speed gating
        "deviation_unchosen_axis_norm",
        "unchosen_axis_velocity_norm_s",
        "proximity_choice_contrast",
        "heading_choice_contrast",
        "heading_choice_rate",
        "head_yaw_rate",
        "lin_speed",
        "radial_speed_chosen_norm_s",
    ),
    "trajectory": (
        "deviation_unchosen_axis_norm",
        "deviation_from_center_entry_norm",
        "deviation_from_center_exit_norm",
        "unchosen_axis_velocity_norm_s",
        "along_chosen_norm",
        "along_chosen_velocity_norm_s",
        "cross_track_offset_norm",
        "cross_track_velocity_norm_s",
        "proximity_choice_contrast",
        "lin_speed",
        "radial_speed_chosen_norm_s",
        "path_angle",
        "path_turn_angle",
        "path_turn_rate",
        "curvature_rad_px",
        "movement_choice_contrast",
        "movement_choice_rate",
        "head_angle",
        "head_yaw_rate",
        "heading_choice_contrast",
        "heading_choice_rate",
        "head_path_misalignment",
        "head_path_alignment",
        "cumulative_path_px",
        "cumulative_abs_head_turn_rad",
        "cumulative_abs_path_turn_rad",
        "proximity_choice_rate",
        "distance_from_center_norm",
        "distance_from_direct_choice_path_norm",
        "radial_speed_unchosen_norm_s",
        "abs_curvature_rad_px",
        "path_choice_axis_angle_rad",
        "abs_head_yaw_rate",
        "heading_error_chosen_rad",
        "heading_error_unchosen_rad",
        "head_choice_axis_angle_rad",
        "decision_cumulative_path_norm",
        "decision_cumulative_abs_choice_axis_motion_norm",
        "decision_cumulative_abs_xtrack_motion_norm",
        "decision_cumulative_abs_path_turn_rad",
        "decision_cumulative_abs_head_turn_rad",
        "decision_cumulative_unchosen_path_norm",
        "decision_time_moving_unchosen_s",
        "decision_time_heading_unchosen_s",
        "decision_low_speed_time_s",
        "decision_choice_axis_reversal_count",
        "decision_head_yaw_reversal_count",
        "path_efficiency",
        "excess_path_length_norm",
        "post_peak_recovery_norm",
        "path_distance_after_peak_deviation_norm",
    ),
}

MEASURE_PROFILES["reversals"] = tuple(
    dict.fromkeys(
        [m.source for m in REVERSAL_MEASURES]
        + [
            "centroid_speed_px_s",
            "centroid_vx_px_s",
            "centroid_vy_px_s",
            "decision_cumulative_path_norm",
            "decision_cumulative_abs_path_turn_rad",
        ]
        + [key for m in REVERSAL_MEASURES for key in (m.count, m.event)]
    )
)
MEASURE_PROFILES["angular_frames"] = tuple(
    key
    for key in MEASURE_INFO
    if key.endswith(("_axis_rad", "_chosen_rad", "_target_rad"))
    or key == "head_path_alignment_invariant"
)

STANDARD_CONTINUOUS_MEASURES: tuple[str, ...] = (
    # Task-frame position & arena coordinates (6). The raw positions feed the
    # decision-path metrics and trajectory_paths.
    "x_raw",
    "y_raw",
    "x",
    "y",
    "choice_axis_progress_norm",
    "cross_track_offset_norm",
    # Smooth 1st-order propulsion & approach kinematics (7)
    "lin_speed",
    "centroid_speed_px_s",
    "choice_axis_velocity_norm_s",
    "cross_track_velocity_norm_s",
    "radial_speed_chosen_norm_s",
    "radial_speed_unchosen_norm_s",
    "proximity_choice_rate",
    # Ungated head orientation & turning (6)
    "head_yaw_rate",
    "abs_head_yaw_rate",
    "heading_choice_rate",
    "heading_choice_contrast",
    "heading_to_chosen",
    "heading_error_chosen_rad",
    # Canonical chosen-axis angles, port-bearing movement alignment, motif sin/cos projections & head-path coordination (14)
    "head_angle_chosen_rad",
    "path_angle_chosen_rad",
    "head_to_chosen_cos",
    "head_to_chosen_sin",
    "path_to_chosen_cos",
    "path_to_chosen_sin",
    "head_path_misalignment_chosen_rad",
    "head_path_alignment",
    "path_turn_rate",
    "abs_path_turn_rate",
    "movement_choice_rate",
    "movement_choice_contrast",
    "movement_to_chosen",
    "path_error_chosen_rad",
    # Compact integrated progress (7)
    "distance_chosen_norm",
    "decision_cumulative_path_norm",
    "decision_cumulative_abs_choice_axis_motion_norm",
    "decision_cumulative_abs_xtrack_motion_norm",
    "decision_cumulative_abs_path_turn_rad",
    "decision_cumulative_abs_head_turn_rad",
    "decision_cumulative_unchosen_path_norm",
)

MEASURE_PROFILES["standard"] = STANDARD_CONTINUOUS_MEASURES
MEASURE_PROFILES["motif"] = (
    "head_to_chosen_cos",
    "head_to_chosen_sin",
    "path_to_chosen_cos",
    "path_to_chosen_sin",
    "head_path_alignment",
    "abs_head_yaw_rate",
    "abs_path_turn_rate",
    "lin_speed",
)
MEASURE_PROFILES["diagnostics"] = tuple(
    name
    for name, info in MEASURE_INFO.items()
    if info.family != "metadata" and name not in STANDARD_CONTINUOUS_MEASURES
)

# "all" resolves dynamically to every measure in the registry.


def available_profile_names() -> tuple[str, ...]:
    """List the named sets of frame-by-frame measures.

    A profile is a named list of measures, such as ``"standard"`` or
    ``"reversals"``. ``"all"`` selects every measure.

    Returns
    -------
    tuple of str
        The profile names, with ``"all"`` last.

    Examples
    --------
    >>> from erpa_dynamics.schema import available_profile_names
    >>> available_profile_names()
    ('core', 'onset', 'trajectory', 'reversals', 'angular_frames', 'standard', 'motif', 'diagnostics', 'all')
    """
    return tuple((*MEASURE_PROFILES.keys(), "all"))


def resolve_measure_selection(
    selection: str | Sequence[str] | None = "standard",
    *,
    available: Sequence[str] | None = None,
    allow_missing: bool = False,
) -> tuple[str, ...]:
    """Turn a profile name or a list of measures into a list of measure names.

    Parameters
    ----------
    selection : str or sequence of str or None, optional
        A profile name, ``"all"``, one measure name, or a list of measure
        names. None means ``"standard"``. Default is ``"standard"``.
    available : sequence of str or None, optional
        Columns present in a table. When given, the result is limited to
        them.
    allow_missing : bool, optional
        With ``available``, drop requested measures that are not present.
        False raises an error instead. Default is False.

    Returns
    -------
    tuple of str
        Measure names, each once, in the order selected.

    Raises
    ------
    ValueError
        If a name is unknown, if a requested measure is missing while
        ``allow_missing`` is False, or if nothing remains.

    Examples
    --------
    >>> from erpa_dynamics.schema import resolve_measure_selection
    >>> len(resolve_measure_selection("standard"))
    40
    >>> resolve_measure_selection(["lin_speed", "head_yaw_rate", "lin_speed"])
    ('lin_speed', 'head_yaw_rate')
    >>> resolve_measure_selection("standard", available=["x", "y", "lin_speed"],
    ...                           allow_missing=True)
    ('x', 'y', 'lin_speed')
    """
    if selection is None:
        selection = "standard"

    if isinstance(selection, str):
        if selection == "all":
            requested = [
                name for name, info in MEASURE_INFO.items() if info.family != "metadata"
            ]
        elif selection in MEASURE_PROFILES:
            requested = list(MEASURE_PROFILES[selection])
        else:
            requested = [selection]
    else:
        requested = list(selection)

    canonical = tuple(dict.fromkeys(str(name) for name in requested))
    unknown = [name for name in canonical if name not in MEASURE_INFO]
    if unknown:
        raise ValueError(
            f"Unknown continuous measures: {unknown}. "
            f"Profiles are {available_profile_names()}."
        )

    if available is not None:
        available_canonical = {str(name) for name in available}
        missing = [name for name in canonical if name not in available_canonical]
        if missing and not allow_missing:
            raise ValueError(f"Continuous measures are not available: {missing}")
        canonical = tuple(name for name in canonical if name in available_canonical)

    if not canonical:
        raise ValueError("No continuous measures were selected.")
    return canonical


def continuous_measure_catalog(
    measures: pd.DataFrame | None = None,
    *,
    coordinate_unit: str | None = None,
    linear_unit: str | None = None,
    available_only: bool = False,
) -> pd.DataFrame:
    """List the frame-by-frame measures with their labels, units, and handling rules.

    Parameters
    ----------
    measures : pandas.DataFrame or None, optional
        A frame-by-frame table. When given, its columns mark which measures
        are available, and its saved units fill in the unit text. None
        describes every measure and marks all as available.
    coordinate_unit : str or None, optional
        Position unit, for example ``"px"``. Falls back to the table's saved
        unit, then to ``"px"``.
    linear_unit : str or None, optional
        Distance unit, for example ``"cm"``. Falls back to the table's saved
        unit, then to ``coordinate_unit``.
    available_only : bool, optional
        Leave out measures that are not in ``measures``. Default is False.

    Returns
    -------
    pandas.DataFrame
        One row per measure, with ``measure``, ``label``, ``unit``,
        ``family``, ``description``, ``angle_derivative_order``,
        ``gated_by_speed``, ``wrapped_angle``, ``plot_kind``,
        ``coordinate_frame``, ``profiles``, and ``available``.

    Examples
    --------
    >>> from erpa_dynamics.schema import continuous_measure_catalog
    >>> catalog = continuous_measure_catalog(coordinate_unit="px", linear_unit="cm")
    >>> rows = catalog["measure"].isin(["lin_speed", "head_yaw_rate"])
    >>> print(catalog.loc[rows, ["measure", "label", "unit"]].to_string(index=False))
          measure         label  unit
        lin_speed  Linear speed  cm/s
    head_yaw_rate Head yaw rate rad/s
    """
    attrs = measures.attrs if measures is not None else {}
    coord = str(coordinate_unit or attrs.get("coordinate_unit", "px"))
    linear = str(linear_unit or attrs.get("linear_unit", coord))
    available_columns = set(measures.columns) if measures is not None else set()
    rows: list[dict[str, object]] = []
    for name, info in MEASURE_INFO.items():
        available_flag = measures is None or name in available_columns
        if available_only and not available_flag:
            continue
        rows.append(
            {
                "measure": name,
                "label": info.label,
                "unit": info.unit_template.format(coord=coord, linear=linear),
                "family": info.family,
                "description": info.description,
                "angle_derivative_order": info.angle_derivative_order,
                "gated_by_speed": info.gated_by_speed,
                "wrapped_angle": info.wrapped_angle,
                "plot_kind": info.plot_kind,
                "coordinate_frame": info.coordinate_frame,
                "profiles": tuple(
                    profile
                    for profile, names in MEASURE_PROFILES.items()
                    if name in names
                ),
                "available": available_flag,
            }
        )
    return pd.DataFrame(rows)


def wrapped_angle_measures() -> tuple[str, ...]:
    """List the measures that are angles wrapped to one turn.

    These need special handling. To fill or resample them, unwrap the angle
    first, then wrap it again.

    Returns
    -------
    tuple of str
        Names of the wrapped-angle measures.

    Examples
    --------
    >>> from erpa_dynamics.schema import wrapped_angle_measures
    >>> names = wrapped_angle_measures()
    >>> "head_angle" in names, "lin_speed" in names
    (True, False)
    """
    return tuple(name for name, info in MEASURE_INFO.items() if info.wrapped_angle)


VIEWER_FAMILIES = {
    "metadata": "Metadata",
    "position": "Centroid",
    "propulsion": "Translation and approach",
    "direction": "Path direction and turning",
    "redirection": "Path direction and turning",
    "orientation": "Head orientation and turning",
    "coordination": "Head–path coordination",
    "integrated": "Accumulation and reversals",
    "descriptive": "Retrospective recovery",
}


def viewer_measure_catalog():
    """Describe every measure for the ERPA Viewer.

    Built from the same records as ``continuous_measure_catalog``, so the
    Viewer and the analysis code always agree.

    Returns
    -------
    dict
        One entry per measure, with ``label``, ``unit``, ``family``,
        ``description``, ``wrapped``, ``plot_kind``, ``gated_by_speed``, and
        ``coordinate_frame``.

    Examples
    --------
    >>> from erpa_dynamics.schema import viewer_measure_catalog
    >>> entry = viewer_measure_catalog()["lin_speed"]
    >>> entry["label"], entry["unit"], entry["family"]
    ('Linear speed', '{linear}/s', 'Translation and approach')
    """
    return {
        name: dict(
            label=info.label,
            unit=info.unit_template,
            family=info.viewer_family or VIEWER_FAMILIES.get(info.family, info.family),
            description=info.description,
            wrapped=info.wrapped_angle,
            plot_kind=info.plot_kind,
            gated_by_speed=info.gated_by_speed,
            coordinate_frame=info.coordinate_frame,
        )
        for name, info in MEASURE_INFO.items()
    }