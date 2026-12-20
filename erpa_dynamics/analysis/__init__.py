"""Scalar cleanup, trial labels, turning statistics, and movement motifs."""

from .trial_classes import four_trial_labels
from .clean_scalars import clean_scalar_table, clean_file
from .clean_continuous import clean_continuous_table, clean_continuous_file

__all__ = [
    "four_trial_labels",
    "clean_scalar_table",
    "clean_file",
    "clean_continuous_table",
    "clean_continuous_file",
]

from .movement_motifs import (
    MOVEMENT_SIGNALS,
    MOVEMENT_UNITS,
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
    MovementTrials,
    movement_metrics,
    movement_labels,
    prepare_movement_trials,
    load_movement_trials,
    pack_trials,
    discover_lama,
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
    "MovementTrials",
    "movement_metrics",
    "movement_labels",
    "prepare_movement_trials",
    "load_movement_trials",
    "pack_trials",
    "discover_lama",
    "discover_stumpy",
    "motif_members",
    "best_trial_matches",
    "summarize_matches",
    "plot_motif",
    "plot_trial_match",
]

from .motif_surrogates import (
    SurrogateSearch,
    fixed_length_trials,
    phase_randomized_trials,
    pc_shuffled_trials,
    surrogate_search,
    surrogate_trial_cutoff,
)
__all__ += [
    "SurrogateSearch",
    "fixed_length_trials",
    "phase_randomized_trials",
    "pc_shuffled_trials",
    "surrogate_search",
    "surrogate_trial_cutoff",
]

from .erpa_packed_to_viewer import (
    COMPARISON_MEASURES, packed_to_viewer_frame, save_packed_for_viewer,
)
__all__ += ["COMPARISON_MEASURES", "packed_to_viewer_frame", "save_packed_for_viewer"]
