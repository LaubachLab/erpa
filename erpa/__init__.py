"""ERPA: Event-Related Pose Analysis.

The common entry points are re-exported here, so ``from erpa import
load_session`` works without naming a submodule. Everything else stays behind
its submodule: ``erpa.spatiotemporal``, ``erpa.fda``, ``erpa.plotting``,
``erpa.extras``, and the bundled ``erpa_dynamics`` namespace.
"""

__version__ = "2026.12.21"

from erpa.core import (  # noqa: E402  (version must be defined first)
    PoseQC,
    build_trials,
    compute_session_series,
    decision_window_report,
    flag_pose_gaps,
    load_behavior_csv,
    load_session,
    locate_ports,
    ports_array,
    ports_from_h5,
    prepare_figure_trials,
    read_saved_port_geometry,
    resolve_port_geometry,
    solve_heading_sign,
    trace_matrix,
)
from erpa.core.config import RigConfig

__all__ = [
    "__version__",
    "PoseQC",
    "RigConfig",
    "build_trials",
    "compute_session_series",
    "decision_window_report",
    "flag_pose_gaps",
    "load_behavior_csv",
    "load_session",
    "locate_ports",
    "ports_array",
    "ports_from_h5",
    "prepare_figure_trials",
    "read_saved_port_geometry",
    "resolve_port_geometry",
    "solve_heading_sign",
    "trace_matrix",
]

from erpa.core.drift import ClockDriftEstimate, estimate_clock_drift, estimate_frame_rate
__all__ += ["ClockDriftEstimate", "estimate_clock_drift", "estimate_frame_rate"]
