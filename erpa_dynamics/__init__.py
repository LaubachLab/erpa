"""ERPA Dynamics: continuous movement representations and analysis.

The bundled namespace accepts trial records and port geometry returned by
ERPA's session loader. Optional analysis backends remain lazily imported.
"""

from ._version import __version__
from .geometry import PortGeometryDiagnostics, diagnose_port_geometry
from .schema import (
    MEASURE_PROFILES,
    STANDARD_CONTINUOUS_MEASURES,
    PRIMARY_UNCHOSEN_DEVIATION_MEASURE,
    UNCHOSEN_AXIS_POSITION_MEASURE,
    UNCHOSEN_AXIS_VELOCITY_MEASURE,
    available_profile_names,
    continuous_measure_catalog,
    resolve_measure_selection,
)
from .continuous import (
    ContinuousMeasureConfig,
    build_continuous_measure_table,
    continuous_measures_for_trial,
)
from .analysis import (
    clean_continuous_table,
    clean_continuous_file,
    clean_scalar_table,
    clean_file,
)

__all__ = [
    "__version__",
    "ContinuousMeasureConfig",
    "PortGeometryDiagnostics",
    "MEASURE_PROFILES",
    "STANDARD_CONTINUOUS_MEASURES",
    "PRIMARY_UNCHOSEN_DEVIATION_MEASURE",
    "UNCHOSEN_AXIS_POSITION_MEASURE",
    "UNCHOSEN_AXIS_VELOCITY_MEASURE",
    "available_profile_names",
    "build_continuous_measure_table",
    "continuous_measure_catalog",
    "continuous_measures_for_trial",
    "diagnose_port_geometry",
    "resolve_measure_selection",
    "clean_scalar_table",
    "clean_continuous_table",
    "clean_continuous_file",
    "clean_file",
]

from .continuous.reversals import (
    ReversalConfig, REVERSAL_MEASURES, REVERSAL_ALGORITHM, signed_reversals,
    curvature_reversals, reversal_traces, summarize_reversals, append_reversal_summary,
    compact_reversal_summary,
)
from .analysis.trial_classes import four_trial_labels
__all__ += ["ReversalConfig", "REVERSAL_MEASURES", "REVERSAL_ALGORITHM",
            "signed_reversals", "curvature_reversals", "reversal_traces",
            "summarize_reversals", "append_reversal_summary",
            "four_trial_labels", "compact_reversal_summary"]

from .analysis.movement_motifs import (
    MOVEMENT_SIGNALS,
    MOVEMENT_UNITS,
    MovementTrials,
    movement_metrics,
    movement_labels,
    prepare_movement_trials,
    load_movement_trials,
    pack_trials,
    discover_lama,
    CLEAN_MOTIF_SIGNALS,
    CLEAN_MOTIF_UNITS,
    pack_continuous_trials,
    null_tightness,
    motif_separation,
    animal_generality,
    compare_motif_backends,
    loo_generalization,
    null_distance_cutoff,
    behavioral_specificity,
    evaluate_motif,
    evaluate_motif_curve,
    discover_stumpy,
    motif_members,
    best_trial_matches,
    summarize_matches,
    plot_motif,
    plot_trial_match,
)
__all__ += [
    "MOVEMENT_SIGNALS",
    "MOVEMENT_UNITS",
    "MovementTrials",
    "movement_metrics",
    "movement_labels",
    "prepare_movement_trials",
    "load_movement_trials",
    "pack_trials",
    "discover_lama",
    "CLEAN_MOTIF_SIGNALS",
    "CLEAN_MOTIF_UNITS",
    "pack_continuous_trials",
    "null_tightness",
    "motif_separation",
    "animal_generality",
    "compare_motif_backends",
    "loo_generalization",
    "null_distance_cutoff",
    "behavioral_specificity",
    "evaluate_motif",
    "evaluate_motif_curve",
    "discover_stumpy",
    "motif_members",
    "best_trial_matches",
    "summarize_matches",
    "plot_motif",
    "plot_trial_match",
]

from .analysis.erpa_packed_to_viewer import (
    COMPARISON_MEASURES, packed_to_viewer_frame, save_packed_for_viewer,
)
__all__ += ["COMPARISON_MEASURES", "packed_to_viewer_frame", "save_packed_for_viewer"]
