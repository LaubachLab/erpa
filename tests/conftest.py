"""Fixtures shared by the ERPA test modules.

Synthetic builders that several modules import are located in the _builders package.
"""
import os
import sys

import h5py
import pandas as pd
import pytest

from _builders.drift import PORT_NODES, sync, write_session_files

# Draw figures off screen, so tests run on machines without a display.
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(autouse=True)
def close_figures():
    """Close Matplotlib figures after each test, if a test opened any."""
    yield
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


@pytest.fixture
def recordings(tmp_path):
    records = []
    for index, animal in enumerate(("001", "NA")):
        folder = tmp_path / animal
        folder.mkdir()
        pose, ports, behavior, table = write_session_files(folder, 0, duration_s=400, n_trials=8)
        # A different camera geometry/calibration must survive pooling unchanged.
        if index:
            for path in (pose, ports):
                with h5py.File(path, "r+") as h5:
                    h5["tracks"][...] = h5["tracks"][...] * 1.4 + 25
        # The synthetic trial file names its own animal; match the record.
        pd.read_csv(behavior).assign(animal_id=animal).to_csv(behavior, index=False)
        records.append(dict(sleap_file=pose, behavioral_csv=behavior, port_reference_h5=ports,
                            port_nodes=PORT_NODES, animal_id=animal, session_id="01",
                            sync_time_s=sync(table)))
    return records
