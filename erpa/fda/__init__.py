"""Functional-data analysis APIs; optional backends load only when called.

fpca_summary and score_summary use the core numerical stack. Elastic
registration and 2D shape analysis load fdasrsf on demand, falling back to
pure-NumPy dynamic-programming SRVF solvers when fdasrsf is absent.
"""
from importlib import import_module

_EXPORTS = {
    'register_all': 'registration',
    'register_signals': 'registration',
    'physical_peak_times_s': 'registration',
    **{name: 'variability' for name in (
        'fpca_summary', 'shape_summary', 'decision_frame_paths')},
    **{name: 'grouping' for name in ('score_summary', 'align_scalar_metadata', 'select_trials')},
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(import_module('.' + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
