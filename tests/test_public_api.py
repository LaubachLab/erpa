"""Every advertised public name resolves, and re-exports are the same objects."""
import importlib

import pytest

PACKAGES = (
    "erpa", "erpa.core", "erpa.fda", "erpa.plotting", "erpa.trajectory_analysis",
    "erpa_dynamics", "erpa_dynamics.analysis", "erpa_dynamics.continuous",
)

# Names that the package root re-exports from a submodule.
REEXPORTS = {
    "erpa": ("erpa.core", ("estimate_clock_drift", "estimate_frame_rate", "ClockDriftEstimate",
                           "build_trials", "load_session")),
    "erpa_dynamics": ("erpa_dynamics.analysis", ("movement_metrics", "prepare_movement_trials",
                                                 "load_movement_trials", "discover_lama",
                                                 "discover_stumpy")),
}


@pytest.mark.parametrize("name", PACKAGES)
def test_every_name_in_all_resolves(name):
    module = importlib.import_module(name)
    exported = getattr(module, "__all__", ())
    assert exported, f"{name} advertises no public names"
    missing = [item for item in exported if not hasattr(module, item)]
    assert not missing, f"{name}.__all__ lists names that do not resolve: {missing}"


@pytest.mark.parametrize("root", REEXPORTS)
def test_package_roots_reexport_the_same_objects(root):
    source_name, names = REEXPORTS[root]
    package, source = importlib.import_module(root), importlib.import_module(source_name)
    for item in names:
        assert getattr(package, item) is getattr(source, item), item
        assert item in package.__all__
