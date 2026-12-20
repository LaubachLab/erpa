"""Trial measures on synthetic trials with known answers.

Each test builds a trial whose correct value can be worked out by hand. The
tests cover the angle conventions, the decision-path metrics and the split of
backward travel into its parts.
"""

import numpy as np
import pandas as pd
import pytest

from erpa import trajectory_analysis as ta
from erpa.spatiotemporal.entry import entry_scalar_measures
from erpa.spatiotemporal.measures import build_measure_table
from erpa.spatiotemporal.spatial import compute_trial_geometry, scalar_feature_matrix
from erpa_dynamics.analysis.trial_classes import four_trial_labels
from erpa_dynamics.continuous import continuous_measures_for_trial

# Port centers in pixels. The choice ports lie on the y axis, so +y points to choice_R.
PORTS = {
    "center": np.array([200.0, 0.0]),
    "choice_L": np.array([200.0, -100.0]),
    "choice_R": np.array([200.0, 100.0]),
}

ANGLE_NAMES = (
    "head_angle_chosen_rad",
    "head_angle_target_rad",
    "path_angle_chosen_rad",
    "path_angle_target_rad",
    "heading_error_chosen_rad",
    "head_path_alignment",
)


def _make_trial():
    """One 3.2 s trial at 25 Hz with a wavy path and a turning head."""
    t = np.arange(81, dtype=float) / 25.0
    return dict(
        idx=7,
        trial=42,
        target=0,
        choice=1,
        error=0,
        trial_type=1,
        cue=3,
        sampling=0.4,
        rt=1.0,
        framerate=25.0,
        t=t,
        events={"center_entry": 25, "center_exit": 35, "choice_entry": 60},
        centroid=np.column_stack(
            [
                100 + 30 * t + 6 * np.sin(5 * t),
                -40 + 20 * t + 8 * np.cos(3 * t),
            ]
        ),
        head_angle=(0.2 + 0.6 * np.sin(7 * t) + np.pi) % (2 * np.pi) - np.pi,
        lin_vel=30 + 5 * np.sin(6 * t),
        ang_vel=0.5 * np.cos(4 * t),
        animal="MW_SYNTHETIC",
        session_id="session_01",
    )


def _entry_angles(trial):
    """Angles at center entry from the scalar entry measures."""
    values = entry_scalar_measures(
        trial,
        PORTS,
        center=PORTS["center"],
        axis=np.array([0.0, 1.0]),
        side_sign=2 * trial["choice"] - 1,
        projected_chosen_distance=100.0,
    )
    return np.array([values[name + "_init"] for name in ANGLE_NAMES], dtype=float)


def _row_angles(source):
    """Angles from a row that names them with or without the _init suffix."""
    return np.array(
        [
            source[name + "_init"] if name + "_init" in source else source[name]
            for name in ANGLE_NAMES
        ],
        dtype=float,
    )


def _continuous_entry_angles(trial):
    """Angles on the center-entry frame of the continuous measures."""
    frame = continuous_measures_for_trial(
        trial, PORTS, measures=[*ANGLE_NAMES, "path_angle"]
    )
    row = frame.loc[frame["frame"] == trial["events"]["center_entry"]]
    assert len(row) == 1
    return _row_angles(row.iloc[0])


def test_every_route_to_the_entry_angles_gives_the_same_numbers():
    for choice in (0, 1):
        for target in (0, 1):
            trial = _make_trial()
            trial.update(choice=choice, target=target)
            expected = _continuous_entry_angles(trial)
            geometry, _ = compute_trial_geometry(trial, PORTS)
            matrix = scalar_feature_matrix([trial], PORTS).iloc[0]
            table = build_measure_table([trial], PORTS, add_fda=False).iloc[0]
            for source in (
                _entry_angles(trial),
                _row_angles(geometry),
                _row_angles(matrix),
                _row_angles(table),
            ):
                np.testing.assert_allclose(
                    source, expected, rtol=0, atol=1e-12, equal_nan=True
                )


def test_head_path_alignment_is_one_forward_zero_sideways_minus_one_backward():
    # The head points along +x. The body moves forward, sideways or backward.
    for direction, expected in ((0, 1.0), (np.pi / 2, 0.0), (np.pi, -1.0)):
        trial = _make_trial()
        t = trial["t"]
        trial["centroid"] = np.array([100.0, -20.0]) + 30 * t[:, None] * np.array(
            [np.cos(direction), np.sin(direction)]
        )
        trial["head_angle"][:] = 0
        angles = _entry_angles(trial)
        assert angles[ANGLE_NAMES.index("head_path_alignment")] == pytest.approx(
            expected, abs=1e-12
        )
        np.testing.assert_allclose(
            angles, _continuous_entry_angles(trial), rtol=0, atol=1e-12
        )


def test_mirroring_the_choice_flips_signed_angles_and_keeps_alignment():
    trial = _make_trial()
    trial["target"] = 1
    right = dict(zip(ANGLE_NAMES, _entry_angles(trial)))
    trial["choice"] = 0
    left = dict(zip(ANGLE_NAMES, _entry_angles(trial)))
    for subject in ("head_angle", "path_angle"):
        assert left[f"{subject}_chosen_rad"] == pytest.approx(
            -right[f"{subject}_chosen_rad"]
        )
        assert left[f"{subject}_target_rad"] == pytest.approx(
            right[f"{subject}_target_rad"]
        )
    assert left["head_path_alignment"] == pytest.approx(right["head_path_alignment"])


def test_dev_unc_is_positive_toward_the_chosen_port_for_both_choices():
    # Ports are 100 px from the center along y, so 20 px is 0.2 of the way.
    for choice, side in ((1, 1.0), (0, -1.0)):
        trial = _make_trial()
        trial["choice"] = choice
        entry, leave, arrive = (
            trial["events"][k] for k in ("center_entry", "center_exit", "choice_entry")
        )
        trial["centroid"][:] = [100.0, 20.0 * side]  # 0.2 toward the chosen port
        trial["centroid"][leave + 2] = [
            100.0,
            -30.0 * side,
        ]  # 0.3 toward the unchosen port
        trial["centroid"][arrive] = [100.0, 100.0 * side]
        scalar, geometry = compute_trial_geometry(trial, PORTS)
        assert scalar["dev_unc_init"] == pytest.approx(0.2, abs=1e-12)
        assert scalar["dev_unc_max"] == pytest.approx(-0.3, abs=1e-12)
        assert geometry.i_dev == 2
        assert scalar["t_dev"] == pytest.approx(2 / 25.0, abs=1e-12)

    # A negative dev_unc_max marks a trial that deviated toward the unchosen port.
    labels = four_trial_labels(
        pd.DataFrame({"t_dev": [0.02, 0.10], "dev_unc_max": [0.1, -0.2]})
    )
    assert labels["deviation"].tolist() == [False, True]
    assert labels["spatial_trial_type"].tolist() == [
        "direct_negative",
        "indirect_positive",
    ]


def test_a_straight_path_gives_the_textbook_metric_values():
    assert len(ta.SCALAR_METRICS) == 16
    catalog = ta.metric_catalog().set_index("metric")
    assert catalog.loc["straightness", "unit"] == "dimensionless"
    assert catalog.loc["pathdir_std_filt", "unit"] == "rad"
    assert catalog.loc["pre_leave_time_s", "unit"] == "s"

    # A straight run along the choice axis, sampled at 15 points, 25 Hz.
    t = np.linspace(0.0, 1.0, 15)
    m = ta.segment_metrics(np.column_stack([t, np.full_like(t, 0.4)]), fps=25.0)
    assert tuple(m) == ta.SCALAR_METRICS
    assert m["decision_path_len"] == pytest.approx(1.0)
    assert m["decision_excess_path_len"] == pytest.approx(0.0, abs=1e-12)
    assert m["straightness"] == pytest.approx(1.0)
    assert m["chord_bow_signed"] == pytest.approx(0.0, abs=1e-12)
    assert m["pathdir_std_filt"] == pytest.approx(0.0, abs=1e-12)
    assert m["choice_t50"] == pytest.approx(0.5)
    assert m["active_unchosen"] == pytest.approx(0.0)
    assert m["neg_dx"] == pytest.approx(0.0)
    # The first sample past a quarter of the way is sample 4.
    assert m["pre_leave_time_s"] == pytest.approx(4 / 25.0)


def test_chord_bow_is_positive_toward_the_port_wall_for_either_camera_layout():
    t = np.linspace(0.0, 1.0, 21)
    bow = 0.15 * np.sin(np.pi * t)
    # MW02 layout: port wall at cross_track 0, arena at positive values.
    toward_wall = np.column_stack([t, 0.4 - bow])
    into_arena = np.column_stack([t, 0.4 + bow])
    assert ta.segment_metrics(toward_wall, fps=25.0)[
        "chord_bow_signed"
    ] == pytest.approx(0.15, abs=1e-6)
    assert ta.segment_metrics(into_arena, fps=25.0)[
        "chord_bow_signed"
    ] == pytest.approx(-0.15, abs=1e-6)
    # Flipped layout: arena at negative values.
    toward_wall = np.column_stack([t, -0.4 + bow])
    into_arena = np.column_stack([t, -0.4 - bow])
    assert ta.segment_metrics(toward_wall, fps=25.0)[
        "chord_bow_signed"
    ] == pytest.approx(0.15, abs=1e-6)
    assert ta.segment_metrics(into_arena, fps=25.0)[
        "chord_bow_signed"
    ] == pytest.approx(-0.15, abs=1e-6)


def test_tracking_gaps_are_not_bridged():
    # The second piece starts behind the end of the first. Joining them would
    # invent a backward step.
    first = np.column_stack([np.linspace(0.0, 0.6, 5), np.full(5, 0.4)])
    second = np.column_stack([np.linspace(0.3, 1.0, 5), np.full(5, 0.4)])
    gapped = np.vstack([first, [np.nan, np.nan], second])
    values, qc = ta.trial_metrics(gapped, fps=25.0, return_qc=True)
    assert values["n_seg"] == 2 and values["n_pts"] == 10
    assert values["neg_dx"] == pytest.approx(0.0, abs=1e-12)
    assert values["decision_path_len"] == pytest.approx(0.6 + 0.7, abs=1e-12)
    # Each piece has 4 steps, fewer than the 5 needed for a direction spread.
    assert np.isnan(values["pathdir_std_filt"])
    assert qc.set_index("metric").loc["pathdir_std_filt", "status"] == "undefined"

def test_standard_continuous_profile_includes_movement_and_cumulative_measures():
    from erpa_dynamics.schema import (
        MEASURE_INFO,
        STANDARD_CONTINUOUS_MEASURES,
        resolve_measure_selection,
    )
    from erpa_dynamics.analysis import clean_continuous_table

    standard = resolve_measure_selection("standard")
    assert standard == STANDARD_CONTINUOUS_MEASURES
    assert len(standard) == 40
    expected_present = {
        "movement_to_chosen",
        "movement_choice_contrast",
        "movement_choice_rate",
        "path_error_chosen_rad",
        "decision_cumulative_abs_choice_axis_motion_norm",
        "decision_cumulative_abs_xtrack_motion_norm",
        "decision_cumulative_abs_path_turn_rad",
        "decision_cumulative_unchosen_path_norm",
    }
    assert expected_present <= set(standard)
    assert "decision_cumulative_abs_lateral_motion_norm" not in MEASURE_INFO
    assert MEASURE_INFO["decision_cumulative_abs_path_turn_rad"].gated_by_speed is True

    trial = _make_trial()
    frame = continuous_measures_for_trial(trial, PORTS, measures="standard")
    assert expected_present <= set(frame.columns)
    assert "decision_cumulative_abs_lateral_motion_norm" not in frame.columns

    # Legacy continuous tables with the old lateral name migrate cleanly to xtrack.
    legacy = pd.DataFrame(
        {
            "animal_id": "A",
            "session_id": "s1",
            "trial": 1,
            "frame": [0, 1, 2],
            "time_s": [0.0, 0.04, 0.08],
            "decision_cumulative_abs_lateral_motion_norm": [0.0, 0.05, 0.12],
        }
    )
    cleaned = clean_continuous_table(
        legacy, profile="standard", orient_wall_positive=False
    )
    assert "decision_cumulative_abs_xtrack_motion_norm" in cleaned.columns
    assert "decision_cumulative_abs_lateral_motion_norm" not in cleaned.columns
    assert cleaned["decision_cumulative_abs_xtrack_motion_norm"].tolist() == [
        0.0,
        0.05,
        0.12,
    ]


def test_viewer_display_resets_decision_cumulative_traces_at_center_entry():
    from pathlib import Path
    import matplotlib.pyplot as plt
    from erpa.extras.viewer.viewer_core import (
        SessionFiles,
        build_figure,
        display_signal_values,
        validate_session,
    )
    from erpa.plotting.plot_erpa_trial import figure_for_trial

    trial = _make_trial()
    frame = continuous_measures_for_trial(trial, PORTS, measures="standard")
    entry_mask = np.isclose(frame["time_s"], frame["center_entry_time_s"], atol=1e-12)
    assert int(entry_mask.sum()) == 1

    # Saved Parquet values retain the step into center_entry when pre_s > 0.
    saved_path = frame["decision_cumulative_path_norm"].to_numpy(float)
    assert saved_path[entry_mask][0] > 0.0

    # Display values reset to 0.0 through center_entry without modifying frame.
    shown_path = display_signal_values(
        frame, "decision_cumulative_path_norm", saved_path
    )
    assert shown_path[entry_mask][0] == 0.0
    assert np.all(
        shown_path[frame["time_s"] <= frame["center_entry_time_s"] + 1e-12] == 0.0
    )
    np.testing.assert_allclose(
        shown_path[frame["time_s"] >= frame["center_entry_time_s"] - 1e-12],
        saved_path[frame["time_s"] >= frame["center_entry_time_s"] - 1e-12]
        - saved_path[entry_mask][0],
        rtol=0,
        atol=1e-12,
    )

    # Verify both Viewer build_figure and notebook figure_for_trial draw zero at center_entry.
    scalars = build_measure_table([trial], PORTS, add_fda=False)
    saved_bundle = {
        "trials": [trial],
        "ports": PORTS,
        "series": {"pixel_to_cm": 0.04, "node_names": ["leftear", "rightear"]},
    }
    session_data = validate_session(
        SessionFiles(Path("."), "synthetic"),
        "Continuous",
        saved_bundle,
        scalars,
        frame.copy(),
    )
    for fig in (
        build_figure(
            session_data,
            session_data.keys[0],
            [
                "decision_cumulative_abs_choice_axis_motion_norm",
                "decision_cumulative_abs_xtrack_motion_norm",
            ],
        ),
        figure_for_trial(
            session_data,
            42,
            ["decision_cumulative_path_norm", "lin_speed"],
        ),
    ):
        try:
            line_x, line_y = fig.erpa_viewer_signal_axes[0].lines[0].get_data()
            at_zero = np.isclose(line_x, 0.0, atol=1e-12)
            assert int(at_zero.sum()) == 1
            assert line_y[at_zero][0] == 0.0
        finally:
            plt.close(fig)

    # Underlying signals DataFrame inside SessionData remains untouched.
    assert (
        session_data.signals.loc[entry_mask, "decision_cumulative_path_norm"].iloc[0]
        > 0.0
    )
