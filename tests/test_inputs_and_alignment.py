"""The trial file, the rig settings and the alignment of trials to video frames.

These checks guard against silent misalignment. A bad trial file, a missing
body-point setting or a clock that drifts would all shift events away from the
frames where they happened.
"""

import re

import numpy as np
import pandas as pd
import pytest

from erpa import build_trials, estimate_clock_drift
from erpa.core.config import RigConfig
from erpa.core.session import load_behavior_csv
from _builders.drift import make_session, sync
from _builders.preprocessing import run


def _write_trial_file(path, **changes):
    """Write a four-trial behavior file, replacing or dropping (None) columns."""
    df = pd.DataFrame(
        dict(
            animal_id="A1",
            trial=[3, 4, 6, 7],
            time=[0.0, 3.0, 6.0, 9.0],
            sampling=[0.2, 0.3, 0.4, 1.0],
            rt=[0.3, 0.4, 0.5, 2.0],
            target=[0, 1, 0, 1],
            choice=[0, 1, 1, 1],
            error=[0, 0, 1, 0],
        )
    )
    for column, value in changes.items():
        if value is None:
            df = df.drop(columns=column)
        else:
            df[column] = value
    df.to_csv(path, index=False)


def test_trial_file_is_read_as_written(tmp_path):
    path = tmp_path / "behavior.csv"
    _write_trial_file(path)
    out = load_behavior_csv(path)
    assert out.trial.tolist() == [3, 4, 6, 7]
    assert out.animal_id.tolist() == ["A1"] * 4
    # Long trials are kept. The loader checks the file and never trims it.
    assert out.rt.tolist() == [0.3, 0.4, 0.5, 2.0]


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(error=None), r"missing required columns: \['error'\]"),
        (dict(trial=[3, 4, 4, 7]), r"unique; repeated: 4"),
        (dict(time=[0.0, 3.0, 3.0, 9.0]), r"time not increasing: 6"),
        (dict(choice=[0, 1, 1, None]), r"choice not 0 or 1: 7"),
    ],
)
def test_trial_file_errors_name_the_offending_trials(
    tmp_path, capsys, changes, message
):
    path = tmp_path / "behavior.csv"
    _write_trial_file(path, **changes)
    with pytest.raises(ValueError) as exc_info:
        load_behavior_csv(path)
    combined = f"{capsys.readouterr().out}\n{exc_info.value}"
    assert re.search(message, combined), combined


def test_rig_settings_must_name_the_body_points():
    with pytest.raises(TypeError, match="posterior_nodes' and 'heading_node"):
        RigConfig()
    with pytest.raises(ValueError, match="distinct"):
        RigConfig(posterior_nodes=("leftear", "leftear"), heading_node=None)
    config = RigConfig(
        posterior_nodes=["leftear", "rightear"],
        heading_node=None,
        centroid_nodes=["leftear", "rightear"],
    )
    assert config.posterior_nodes == config.centroid_nodes == ("leftear", "rightear")


def test_dropping_early_trials_does_not_shift_the_rest(recordings):
    record = recordings[0]
    full = run(record)
    path = record["behavioral_csv"]
    pd.read_csv(path, dtype={"animal_id": str}).iloc[2:].to_csv(path, index=False)
    trimmed = run(record)
    windows = {t["trial"]: t["window"] for t in full.session["trials"]}
    assert [t["trial"] for t in trimmed.session["trials"]] == list(windows)[2:]
    assert all(windows[t["trial"]] == t["window"] for t in trimmed.session["trials"])


@pytest.mark.parametrize("drift", [-90.0, 0.0, 120.0])
def test_clock_drift_estimate_recovers_the_planted_drift(drift):
    df, series, ports, f0 = make_session(drift_ppm=drift)
    estimate = estimate_clock_drift(
        df, series, ports, f0, sync_time_s=sync(df), n_boot=0
    )
    # The estimate scatters by 2 to 4 ppm (SD) on sessions of this length.
    assert abs(estimate.drift_ppm - drift) <= 15.0


def test_correcting_for_drift_puts_late_events_back_at_the_ports():
    df, series, ports, f0 = make_session(drift_ppm=100.0, n_trials=120)
    estimate = estimate_clock_drift(
        df, series, ports, f0, sync_time_s=sync(df), n_boot=0
    )
    fixed = build_trials(
        df,
        series,
        f0,
        sync_time_s=sync(df),
        pre_s=0.05,
        post_s=0.05,
        drift_ppm=estimate.drift_ppm,
    )
    nominal = build_trials(
        df, series, f0, sync_time_s=sync(df), pre_s=0.05, post_s=0.05
    )

    def median_distance_at_choice_entry(trials):
        """Pixels between the animal and the chosen port over the last 30 trials."""
        out = []
        for t in trials[-30:]:
            port = ports["choice_L"] if t["choice"] == 0 else ports["choice_R"]
            frame = t["window"][0] + int(t["events"]["choice_entry"])
            out.append(np.linalg.norm(series["centroid"][frame] - port))
        return float(np.median(out))

    # The synthetic animal stops about 69 px from the chosen port.
    assert median_distance_at_choice_entry(fixed) < 69.0 + 15.0
    assert median_distance_at_choice_entry(
        fixed
    ) < 0.7 * median_distance_at_choice_entry(nominal)
