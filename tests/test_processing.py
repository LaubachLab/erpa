"""Processing a session end to end, saving it, and pooling animals.

Two synthetic animals with eight trials each stand in for real recordings. The
second animal has a different camera scale, so its pixel-to-cm factor differs.
"""
import hashlib

import h5py
import joblib
import numpy as np
import pandas as pd
import pytest

from erpa.preprocessing import merge_processed_sessions, select_session, trajectory_paths
from erpa.trajectory_analysis import SCALAR_METRICS
from _builders.drift import F0
from _builders.preprocessing import run


def test_excluded_and_failed_trials_are_absent_from_every_output(recordings, tmp_path):
    pytest.importorskip("fdasrsf")
    record = recordings[0]
    # Blank the first frame of trial 0 so that trial fails pose QC.
    with h5py.File(record["sleap_file"], "r+") as h5:
        h5["tracks"][..., int(F0 * 25)] = np.nan
    result = run(record, exclude_trials=[3], add_fda=True, fda_n_points=30)

    kept = set(range(8)) - {0, 3}
    assert {t["trial"] for t in result.session["trials"]} == kept
    assert set(result.scalars.trial) == kept
    assert set(result.continuous.trial) == kept
    qc = result.session["pose_qc"].trials.set_index("trial")
    assert not qc.loc[0, "keep"] and qc.loc[3, "excluded_by_user"]

    # The scalar table holds the path metrics as one block, plus the FDA lag.
    fields = result.scalars.columns.tolist()
    begin = fields.index(SCALAR_METRICS[0])
    assert fields[begin:begin + len(SCALAR_METRICS)] == list(SCALAR_METRICS)
    assert "lin_vel_lag" in fields

    outputs = result.save(tmp_path / "processed", stem="example")
    saved = joblib.load(outputs["example_ERPA.joblib"])
    assert [t["idx"] for t in saved["trials"]] == [1, 2, 4, 5, 6, 7]
    assert set(pd.read_csv(outputs["example_Scalars.csv"]).trial) == kept


def test_pooling_keeps_each_animal_intact_and_leaves_inputs_unchanged(recordings, tmp_path):
    inputs, originals = [], []
    for record in recordings:
        result = run(record)
        outputs = result.save(tmp_path / "processed" / record["animal_id"])
        inputs.append(next(p for p in outputs.values() if p.suffix == ".joblib"))
        originals.append(result.session)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (tmp_path / "processed").rglob("*") if p.is_file()}

    output = merge_processed_sessions(inputs, tmp_path / "combined")
    pooled = joblib.load(output["paths"]["AllAnimals_ERPA.joblib"])
    assert len(pooled["trials"]) == 16
    assert output["scalars"].trial_uid.is_unique
    assert set(output["scalars"].animal_id) == {"001", "NA"}

    # Each animal keeps its own ports, trials and calibration.
    scales = []
    for record, original in zip(recordings, originals):
        session = select_session(pooled, record["animal_id"], "01")
        scales.append(session["series"]["pixel_to_cm"])
        np.testing.assert_array_equal(session["ports"]["center"], original["ports"]["center"])
        for actual, expected in zip(session["trials"], original["trials"]):
            np.testing.assert_array_equal(actual["centroid"], expected["centroid"])
            np.testing.assert_array_equal(actual["t"], expected["t"])
    assert scales[0] == pytest.approx(scales[1] * 1.4)

    paths, _ = trajectory_paths(pooled, output["scalars"], output["continuous"])
    assert len(paths) == 16
    for path, digest in before.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
