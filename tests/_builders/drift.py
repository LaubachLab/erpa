"""Synthetic sessions with known clock drift, as arrays or as H5 and CSV files."""
import h5py
import numpy as np
import pandas as pd


FPS = 25

F0 = 6.0  # video time of the first trial, seconds

PORTS = {
    "center": np.array([900.0, 350.0]),
    "choice_L": np.array([895.0, 180.0]),
    "choice_R": np.array([898.0, 520.0]),
}

EAR_NODES = ("leftear", "rightear")

# Four corner landmarks per port in the synthetic port-reference H5.
PORT_NODES = {
    port: tuple(f"{corner}_{port}" for corner in ("LL", "UL", "LR", "UR"))
    for port in ("center", "choice_L", "choice_R")
}


def sync(df):
    """Behavior-clock time of the first synthetic trial, the sync point for F0."""
    return float(df["time"].iloc[0])


def make_behavior(n_trials, duration_s, seed):
    """Trial table in the shared schema that ``load_behavior_csv`` returns."""
    rng = np.random.default_rng(seed)
    spacing = (duration_s - 300.0) / n_trials
    time = 10.0 + np.cumsum(rng.uniform(0.8, 1.2, n_trials) * spacing)
    choice = rng.integers(0, 2, n_trials)
    target = np.where(rng.random(n_trials) < 0.8, choice, 1 - choice)
    df = pd.DataFrame({
        "animal_id": "SYN", "trial": np.arange(n_trials), "time": time,
        "sampling": rng.uniform(0.08, 0.18, n_trials),
        "rt": rng.uniform(0.2, 0.6, n_trials),
        "trial_type": 0, "cue": 1, "target": target, "choice": choice,
        "retrieval": 1.0,
    })
    df["error"] = (df["target"] != df["choice"]).astype(int)
    return df


def make_centroid(df, drift_ppm, offset_s, duration_s, seed):
    """Centroid placed with the true clock: drift_ppm and offset_s against nominal."""
    rng = np.random.default_rng(seed + 1)
    n_frames = int(duration_s * FPS) + 1
    t0 = sync(df)

    def frame_of(t):
        return ((t - t0) * (1.0 + drift_ppm * 1e-6) + F0 + offset_s) * FPS

    keys, kx, ky = [0.0], [780.0], [350.0]
    for _, row in df.iterrows():
        f_in = frame_of(row["time"])
        f_out = frame_of(row["time"] + row["sampling"])
        f_ch = frame_of(row["time"] + row["sampling"] + row["rt"])
        chosen = PORTS["choice_L"] if row["choice"] == 0 else PORTS["choice_R"]
        inward = 30.0 if row["choice"] == 0 else -30.0   # lands a little toward the center
        start = np.array([760.0 + 40 * rng.random(), 300.0 + 100 * rng.random()])
        at_center = PORTS["center"] - np.array([65.0, 0.0]) + rng.normal(0, 2, 2)
        at_choice = chosen - np.array([62.0, -inward]) + rng.normal(0, 2, 2)
        for f, xy in ((f_in - 25, start), (f_in, at_center), (f_out, at_center),
                      (f_ch, at_choice), (f_ch + 15, np.array([780.0, 350.0]))):
            keys.append(f); kx.append(xy[0]); ky.append(xy[1])
    keys.append(n_frames - 1.0); kx.append(780.0); ky.append(350.0)
    frames = np.arange(n_frames)
    xy = np.column_stack([np.interp(frames, keys, kx), np.interp(frames, keys, ky)])
    return xy + rng.normal(0, 1.5, xy.shape)


def make_session(drift_ppm=0.0, offset_s=0.0, n_trials=150, duration_s=3600.0, seed=0):
    """Arrays-only session: (df, series, ports, frame0_time)."""
    df = make_behavior(n_trials, duration_s, seed)
    centroid = make_centroid(df, drift_ppm, offset_s, duration_s, seed)
    zeros = np.zeros(len(centroid))
    series = {"centroid": centroid, "framerate": FPS, "head_angle": zeros,
              "lin_vel": zeros, "ang_vel": zeros, "pixel_to_cm": 0.0236}
    return df, series, {k: v.copy() for k, v in PORTS.items()}, F0


def write_session_files(tmp_path, drift_ppm, duration_s=1200.0, n_trials=70, seed=3):
    """Write a SLEAP-style H5, a port-landmark H5 and a behavior CSV to disk."""
    df = make_behavior(n_trials, duration_s, seed)
    centroid = make_centroid(df, drift_ppm, 0.0, duration_s, seed)
    ears = np.stack([centroid + [0.0, -8.0], centroid + [0.0, 8.0]])         # (nodes, frames, xy)
    tracks = np.transpose(ears, (2, 0, 1))[None]                             # (track, xy, node, frame)
    sleap = tmp_path / "animal.analysis.h5"
    with h5py.File(sleap, "w") as f:
        f["tracks"] = tracks
        f["node_names"] = np.array([n.encode() for n in EAR_NODES])

    names, coords = [], []
    for port, nodes in PORT_NODES.items():
        for node, (dx, dy) in zip(nodes, ((-8, -8), (-8, 8), (8, -8), (8, 8))):
            names.append(node); coords.append(PORTS[port] + [dx, dy])
    coords = np.array(coords)                                                 # (nodes, xy)
    ref = np.repeat(coords.T[None, :, :, None], 20, axis=-1)                  # (1, xy, node, 20)
    ports_h5 = tmp_path / "ports.h5"
    with h5py.File(ports_h5, "w") as f:
        f["tracks"] = ref
        f["node_names"] = np.array([n.encode() for n in names])

    csv = tmp_path / "behavior.csv"
    df.to_csv(csv, index=False)
    return str(sleap), str(ports_h5), str(csv), df
