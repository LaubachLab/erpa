"""Continuous frame-level measures, event sampling, and reversal summaries."""

from .events import DEFAULT_EVENT_COLUMNS, sample_continuous_at_events
from ..schema import continuous_measure_catalog
from .measures import (
    ContinuousMeasureConfig,
    build_continuous_measure_table,
    continuous_measures_for_trial,
    wrap_angle,
)

__all__ = [
    "ContinuousMeasureConfig",
    "DEFAULT_EVENT_COLUMNS",
    "build_continuous_measure_table",
    "continuous_measure_catalog",
    "continuous_measures_for_trial",
    "sample_continuous_at_events",
    "wrap_angle",
]

from .reversals import (
    ReversalConfig, REVERSAL_MEASURES, REVERSAL_ALGORITHM,
    signed_reversals, curvature_reversals, reversal_traces,
    summarize_reversals, append_reversal_summary, compact_reversal_summary,
)
__all__ += ["ReversalConfig", "REVERSAL_MEASURES", "REVERSAL_ALGORITHM",
            "signed_reversals", "curvature_reversals", "reversal_traces",
            "summarize_reversals", "append_reversal_summary", "compact_reversal_summary"]
