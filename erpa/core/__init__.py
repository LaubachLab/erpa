"""Session loading and the trial pipeline.

The public entry point is load_session, which turns a SLEAP pose file and a
behavioral CSV into analysis-ready trials. Use estimate_frame_rate for CSV/H5
clock calibration and pass drift_ppm explicitly to load_session.
"""

from erpa.core.session import (
    load_session,
    build_trials,
    load_behavior_csv,
    compute_session_series,
    locate_ports,
    ports_array,
    estimate_frame0_time,
    prepare_figure_trials,
    solve_heading_sign,
)
from erpa.core.ports import (
    ports_from_h5,
    read_saved_port_geometry,
    resolve_port_geometry,
)
from erpa.core.pose_qc import PoseQC, flag_pose_gaps, decision_window_report, trace_matrix

__all__ = [
    "load_session",
    "build_trials",
    "load_behavior_csv",
    "compute_session_series",
    "locate_ports",
    "ports_array",
    "estimate_frame0_time",
    "prepare_figure_trials",
    "ports_from_h5",
    "read_saved_port_geometry",
    "resolve_port_geometry",
    "solve_heading_sign",
    "PoseQC",
    "flag_pose_gaps",
    "decision_window_report",
    "trace_matrix",
]

from erpa.core.drift import ClockDriftEstimate, estimate_clock_drift, estimate_frame_rate
__all__ += ["ClockDriftEstimate", "estimate_clock_drift", "estimate_frame_rate"]
