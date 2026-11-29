"""Synthetic smartwatch telemetry with ground-truth cognitive-fixation episodes.

The simulator is the dataset of the project: no public dataset provides
second-level HR / HRV / GSR streams labelled with *cognitive fixation* (mental
block) rather than generic stress.  The generator is therefore part of the
contribution and is fully described in the write-up.

Latent states
-------------
flow       : engaged work, physiology near the personal baseline
load       : cognitive load ramps up before a block (2-3 min)
fixation   : the mental block; HR elevated, HRV suppressed, GSR bursts,
             movement almost absent
recovery   : return to baseline
calm       : relaxed pause; HR *below* baseline, HRV high (an intentional
             false-alarm trap for absolute-deviation detectors)
active     : walking / standing up (coffee, toilet); HR up and HRV down with
             *no* cognitive block -- the motion confound that a naive HR-only
             detector cannot separate from fixation
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Tuple

import numpy as np
import pandas as pd

STATES = ("flow", "load", "fixation", "recovery", "calm", "active")
CAUSES = ("task_block", "decision_fatigue", "context_switch", "ambiguity")


@dataclass
class SimConfig:
    users: int = 10
    sessions_per_user: int = 4
    seed: int = 20261122
    dt: float = 5.0                     # seconds between samples
    episodes_range: Tuple[int, int] = (2, 4)
    fixation_min: Tuple[float, float] = (3.0, 7.0)
    artifact_p: float = 0.004           # motion-artifact probability per sample

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class UserProfile:
    user_id: int
    base_hr: float
    sd_hr: float
    base_hrv: float
    base_gsr: float
    gain: float          # reactivity multiplier
    drift: float         # slow fatigue drift, bpm / minute
    seed: int


def make_profiles(cfg: SimConfig) -> list[UserProfile]:
    rng = np.random.default_rng(cfg.seed)
    profiles = []
    for uid in range(cfg.users):
        profiles.append(
            UserProfile(
                user_id=uid,
                base_hr=float(rng.uniform(60.0, 80.0)),
                sd_hr=float(rng.uniform(4.5, 7.5)),
                base_hrv=float(rng.uniform(32.0, 58.0)),
                base_gsr=float(rng.uniform(3.5, 7.5)),
                gain=float(rng.uniform(0.85, 1.25)),
                drift=float(rng.uniform(0.02, 0.10)),
                seed=int(rng.integers(0, 2**31 - 1)),
            )
        )
    return profiles


def _build_schedule(cfg: SimConfig, rng: np.random.Generator) -> list[tuple[str, float]]:
    """Return a list of (state, duration_minutes) covering one focus session."""
    n_blocks = int(rng.integers(cfg.episodes_range[0], cfg.episodes_range[1] + 1))
    blocks: list[tuple[str, float]] = [("flow", float(rng.uniform(5.0, 9.0)))]
    if rng.random() < 0.8:
        blocks.append(("calm", float(rng.uniform(2.5, 5.0))))
    for _ in range(n_blocks):
        blocks.append(("flow", float(rng.uniform(3.0, 6.0))))
        if rng.random() < 0.45:
            blocks.append(("active", float(rng.uniform(3.0, 5.0))))
        blocks.append(("load", float(rng.uniform(2.0, 3.0))))
        blocks.append(("fixation", float(rng.uniform(*cfg.fixation_min))))
        blocks.append(("recovery", float(rng.uniform(1.5, 3.0))))
        if rng.random() < 0.35:
            blocks.append(("calm", float(rng.uniform(2.0, 4.0))))
    blocks.append(("flow", float(rng.uniform(2.5, 5.0))))

    total = sum(d for _, d in blocks)
    # keep sessions in a realistic 40-65 minute envelope
    while total > 65.0 and len(blocks) > 5:
        drop = next(
            (k for k in range(len(blocks) - 1, -1, -1) if blocks[k][0] == "calm"),
            len(blocks) - 2,
        )
        total -= blocks.pop(drop)[1]
    if total < 40.0:
        blocks.append(("flow", 40.0 - total))
    return blocks


def _state_effect(states: np.ndarray, progress: np.ndarray, gain: float) -> np.ndarray:
    """HR elevation (bpm) contributed by each latent state."""
    eff = np.zeros_like(progress, dtype=float)
    eff[states == "load"] = gain * 6.0 * progress[states == "load"]
    eff[states == "fixation"] = gain * (11.5 + 3.5 * progress[states == "fixation"])
    eff[states == "recovery"] = gain * 15.0 * (1.0 - progress[states == "recovery"])
    eff[states == "calm"] = -1.0 * (7.0 + 2.0 * progress[states == "calm"])
    bump = 1.0 - (2.0 * progress[states == "active"] - 1.0) ** 2
    eff[states == "active"] = gain * 21.0 * bump
    return eff


def _hrv_factor(states: np.ndarray, progress: np.ndarray) -> np.ndarray:
    f = np.ones_like(progress, dtype=float)
    f[states == "load"] = 1.0 - 0.10 * progress[states == "load"]
    f[states == "fixation"] = 1.0 - 0.28 - 0.10 * progress[states == "fixation"]
    f[states == "recovery"] = 1.0 - 0.18 * (1.0 - progress[states == "recovery"])
    f[states == "calm"] = 1.35
    f[states == "active"] = 1.0 - 0.20 * (1.0 - (2.0 * progress[states == "active"] - 1.0) ** 2)
    return f


def _activity_level(states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    act = np.full(states.shape, 25.0)
    act[states == "load"] = 23.0
    act[states == "fixation"] = 7.0
    act[states == "recovery"] = 16.0
    act[states == "calm"] = 4.0
    act[states == "active"] = 66.0
    act += rng.normal(0.0, 4.0, size=states.shape)
    return np.clip(act, 0.0, 100.0)


def simulate_session(
    profile: UserProfile,
    session_id: int,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate one focus session for one user. Returns (telemetry, episodes)."""
    schedule = _build_schedule(cfg, rng)
    durations = np.array([d for _, d in schedule])
    n = max(2, int(round(durations.sum() * 60.0 / cfg.dt)))
    state = np.empty(n, dtype=object)
    progress = np.zeros(n, dtype=float)

    counts = np.maximum(1, np.round(durations / durations.sum() * n).astype(int))
    counts[-1] = n - counts[:-1].sum()
    if counts[-1] <= 0:
        counts[-1] = 1

    idx = 0
    episodes = []
    for (name, _), cnt in zip(schedule, counts):
        cnt = int(cnt)
        end = min(n, idx + cnt)
        state[idx:end] = name
        progress[idx:end] = np.linspace(0.0, 1.0, max(1, end - idx), endpoint=False)
        idx = end
        if idx >= n:
            break
    state[idx:] = "flow"
    progress[idx:] = 0.0

    # --- episodes (ground truth) -------------------------------------------
    ep_id = 0
    i = 0
    while i < n:
        if state[i] == "load":
            load_start = i
            j = i
            while j < n and state[j] == "load":
                j += 1
            fix_start = j
            while j < n and state[j] == "fixation":
                j += 1
            fix_end = j
            if fix_end > fix_start:
                cause = CAUSES[int(rng.integers(0, len(CAUSES)))]
                episodes.append(
                    dict(
                        episode_id=ep_id,
                        session_id=session_id,
                        user_id=profile.user_id,
                        t_alert_start=load_start * cfg.dt,
                        t_onset=fix_start * cfg.dt,
                        t_end=fix_end * cfg.dt,
                        cause=cause,
                    )
                )
                ep_id += 1
            i = j
        else:
            i += 1

    minutes = np.arange(n) * cfg.dt / 60.0
    t = np.arange(n) * cfg.dt

    # --- heart rate --------------------------------------------------------
    drift = profile.drift * minutes
    effect = _state_effect(state.astype(str), progress, profile.gain)
    ar = np.zeros(n)
    for k in range(1, n):
        ar[k] = 0.72 * ar[k - 1] + rng.normal(0.0, 1.9)
    hr = profile.base_hr + drift + effect + ar + rng.normal(0.0, 1.6, n)

    artifacts = rng.random(n) < cfg.artifact_p
    hr[artifacts] += rng.normal(24.0, 8.0, int(artifacts.sum()))
    hr = np.clip(hr, 45.0, 185.0)

    # --- HRV (RMSSD, ms) ---------------------------------------------------
    hrv_factor = _hrv_factor(state.astype(str), progress)
    resid = np.clip(hr - profile.base_hr - drift, -20.0, 40.0)
    hrv = profile.base_hrv * hrv_factor * (1.0 - 0.010 * np.maximum(0.0, resid))
    hrv += rng.normal(0.0, 0.06 * profile.base_hrv, n)
    hrv = np.clip(hrv, 8.0, 120.0)

    # --- electrodermal activity (uS) --------------------------------------
    phasic = np.zeros(n)
    fixation_idx = np.where(state == "fixation")[0]
    if fixation_idx.size:
        burst = rng.random(fixation_idx.size) < 0.025
        for pos in fixation_idx[burst]:
            amp = float(rng.uniform(1.2, 3.4))
            decay = np.exp(-np.arange(0, min(12, n - pos)) / 3.0)
            phasic[pos : pos + decay.size] += amp * decay
    gsr = (
        profile.base_gsr
        + 0.16 * np.maximum(0.0, resid)
        + 0.9 * (state == "active")
        + phasic
        + rng.normal(0.0, 0.12, n)
    )
    gsr = np.clip(gsr, 0.5, 40.0)

    activity = _activity_level(state.astype(str), rng)

    start = pd.Timestamp("2026-11-22 09:00:00") + pd.Timedelta(
        minutes=float(rng.integers(0, 300))
    )
    df = pd.DataFrame(
        {
            "user_id": profile.user_id,
            "session_id": session_id,
            "t": t,
            "timestamp": start + pd.to_timedelta(t, unit="s"),
            "hr": np.round(hr, 1),
            "hrv_rmssd": np.round(hrv, 1),
            "gsr": np.round(gsr, 2),
            "activity": np.round(activity, 1),
            "state": state.astype(str),
            "motion_artifact": artifacts.astype(int),
        }
    )
    eps = pd.DataFrame(episodes)
    if not eps.empty:
        eps["duration_s"] = eps["t_end"] - eps["t_onset"]
    return df, eps


def simulate_dataset(cfg: SimConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate every user/session and return (telemetry, episodes)."""
    cfg = cfg or SimConfig()
    profiles = make_profiles(cfg)
    frames, eps = [], []
    for p in profiles:
        rng = np.random.default_rng(p.seed)
        for s in range(cfg.sessions_per_user):
            df, e = simulate_session(p, s, cfg, rng)
            frames.append(df)
            if not e.empty:
                eps.append(e)
    telemetry = pd.concat(frames, ignore_index=True)
    episodes = pd.concat(eps, ignore_index=True) if eps else pd.DataFrame()
    return telemetry, episodes


def dataset_summary(telemetry: pd.DataFrame, episodes: pd.DataFrame) -> dict:
    per_session = telemetry.groupby(["user_id", "session_id"])["t"].max()
    hours = per_session.sum() / 3600.0
    return {
        "samples": int(len(telemetry)),
        "users": int(telemetry["user_id"].nunique()),
        "sessions": int(
            telemetry.groupby(["user_id", "session_id"]).ngroups
        ),
        "hours": round(float(hours), 2),
        "episodes": int(len(episodes)),
        "episodes_per_session": round(len(episodes) / max(1, telemetry.groupby(["user_id", "session_id"]).ngroups), 2),
        "mean_episode_min": round(float(episodes["duration_s"].mean() / 60.0), 2),
        "mean_hr": round(float(telemetry["hr"].mean()), 1),
        "mean_hrv": round(float(telemetry["hrv_rmssd"].mean()), 1),
        "mean_gsr": round(float(telemetry["gsr"].mean()), 2),
        "artifacts": int(telemetry["motion_artifact"].sum()),
    }


def main() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    out = root / "data"
    out.mkdir(exist_ok=True)
    telemetry, episodes = simulate_dataset()
    telemetry.to_csv(out / "telemetry.csv", index=False)
    episodes.to_csv(out / "episodes.csv", index=False)
    import json

    (out / "dataset_summary.json").write_text(
        json.dumps(dataset_summary(telemetry, episodes), indent=2)
    )
    print(dataset_summary(telemetry, episodes))


if __name__ == "__main__":
    main()
