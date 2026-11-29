"""Cognitive Deviation Score (CDS) detectors and their baselines.

Four families are implemented behind one interface:

    static_hr   B1  classic wearable alert  (HR >= 100 bpm)
    timer       B2  fixed-interval reminder (every 15 min, no sensing)
    uni_z       A0  Part-I algorithm: |HR - mu| / sigma with a static baseline
    mc_cds      A1-A4 ablations of the adaptive multivariate CDS

`mc_cds` differs from Part I in four concrete ways (the ablation ladder):
    A1  signed, one-sided deviation with a robust rolling median/MAD baseline
    A2  + HRV and GSR fused into a weighted score
    A3  + a persistence term (3-minute mean of z_HR) that rejects motion spikes
    A4  + hysteresis on the threshold and a refractory cooldown
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

EPS = 1e-6


@dataclass
class DetectorConfig:
    method: str = "mc_cds"
    tau: float = 1.8
    tau_lo: float = 1.2
    cooldown_s: float = 480.0
    window_s: float = 900.0
    min_periods_s: float = 600.0
    warmup_s: float = 600.0
    persistence_s: float = 180.0
    static_hr: float = 100.0
    timer_s: float = 900.0
    weights: tuple[float, float, float, float] = (0.50, 0.25, 0.15, 0.10)
    signed: bool = True
    robust: bool = True
    multivariate: bool = True
    persistence: bool = True
    hysteresis: bool = True
    motion_gate: bool = False
    activity_max: float = 40.0
    static_mu: float | None = None
    static_sigma: float | None = None

    def with_tau(self, tau: float) -> "DetectorConfig":
        return replace(self, tau=float(tau))


def _dt(df: pd.DataFrame) -> float:
    if "t" in df and len(df) > 1:
        return float(np.median(np.diff(df["t"].to_numpy())))
    return 5.0


def _rolling_baseline(
    x: np.ndarray,
    window: int,
    min_periods: int,
    robust: bool,
    floor: float,
    static_end: int,
    mu_override: float | None = None,
    sigma_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    s = pd.Series(x)
    if robust:
        med = s.rolling(window, min_periods=min_periods).median()
        mad = (s - med).abs().rolling(window, min_periods=min_periods).median()
        scale = (1.4826 * mad).clip(lower=floor)
        center = med.to_numpy()
        scale = scale.to_numpy()
    else:
        center = np.full(len(x), np.nan)
        scale = np.full(len(x), np.nan)
        if mu_override is not None and np.isfinite(mu_override):
            mu = float(mu_override)
        else:
            head = x[: max(min_periods, static_end)]
            mu = float(np.mean(head))
        sig = (
            float(sigma_override)
            if sigma_override is not None and np.isfinite(sigma_override)
            else max(float(np.std(x[: max(min_periods, static_end)])), floor)
        )
        center[:] = mu
        scale[:] = max(sig, floor)
    # back-fill the warm-up so the first samples already have a baseline
    center = pd.Series(center).bfill().ffill().to_numpy()
    scale = pd.Series(scale).bfill().ffill().to_numpy()
    return center, np.maximum(scale, floor)


def compute_components(df: pd.DataFrame, cfg: DetectorConfig) -> pd.DataFrame:
    """Return the normalised deviation components of one session."""
    dt = _dt(df)
    window = max(3, int(round(cfg.window_s / dt)))
    min_periods = max(2, int(round(cfg.min_periods_s / dt)))
    warm = max(2, int(round(cfg.warmup_s / dt)))
    persist_w = max(1, int(round(cfg.persistence_s / dt)))

    hr = df["hr"].to_numpy(float)
    hrv = df["hrv_rmssd"].to_numpy(float)
    gsr = (
        pd.Series(df["gsr"].to_numpy(float))
        .rolling(max(1, int(round(60.0 / dt))), min_periods=1)
        .median()
        .to_numpy()
    )

    med_hr, sd_hr = _rolling_baseline(
        hr, window, min_periods, cfg.robust, 1.5, warm, cfg.static_mu, cfg.static_sigma
    )
    med_hrv, sd_hrv = _rolling_baseline(hrv, window, min_periods, cfg.robust, 2.0, warm)
    med_gsr, sd_gsr = _rolling_baseline(gsr, window, min_periods, cfg.robust, 0.30, warm)

    cap = 4.0
    z_hr_raw = np.clip((hr - med_hr) / (sd_hr + EPS), -cap, cap)
    z_hrv_raw = np.clip((hrv - med_hrv) / (sd_hrv + EPS), -cap, cap)
    z_gsr_raw = np.clip((gsr - med_gsr) / (sd_gsr + EPS), -cap, cap)

    if cfg.signed:
        z_hr = np.maximum(0.0, z_hr_raw)
        z_hrv = np.maximum(0.0, -z_hrv_raw)   # HRV *drop* means load
        z_gsr = np.maximum(0.0, z_gsr_raw)
    else:
        z_hr = np.abs(z_hr_raw)
        z_hrv = np.abs(z_hrv_raw)
        z_gsr = np.abs(z_gsr_raw)

    z_persist = (
        pd.Series(z_hr).rolling(persist_w, min_periods=1).mean().to_numpy()
    )

    act = (
        pd.Series(df["activity"].to_numpy(float))
        .rolling(max(1, int(round(60.0 / dt))), min_periods=1)
        .mean()
        .to_numpy()
    )

    return pd.DataFrame(
        {
            "z_hr": z_hr,
            "z_hrv": z_hrv,
            "z_gsr": z_gsr,
            "z_persist": z_persist,
            "activity": act,
            "baseline_hr": med_hr,
            "baseline_sd_hr": sd_hr,
            "warmup_s": cfg.warmup_s,
        }
    )


def compute_scores(df: pd.DataFrame, cfg: DetectorConfig) -> np.ndarray:
    """Scalar CDS per sample (NaN-free, warm-up set to 0)."""
    comp = compute_components(df, cfg)
    if cfg.method == "static_hr":
        return df["hr"].to_numpy(float)
    if cfg.method == "timer":
        return np.zeros(len(df))

    w = cfg.weights
    z_hr = comp["z_hr"].to_numpy(float)
    if cfg.method == "uni_z":
        score = z_hr
    else:
        if cfg.multivariate:
            score = (
                w[0] * z_hr
                + w[1] * comp["z_hrv"].to_numpy(float)
                + w[2] * comp["z_gsr"].to_numpy(float)
            )
        else:
            score = z_hr
        if cfg.persistence:
            score = score + w[3] * comp["z_persist"].to_numpy(float)

    score = np.array(score, dtype=float, copy=True)
    warm = int(round(cfg.warmup_s / _dt(df)))
    score[:warm] = 0.0
    if cfg.motion_gate:
        act = comp["activity"].to_numpy(float)
        score = np.where(act > cfg.activity_max, 0.0, score)
    return score


def detect(df: pd.DataFrame, cfg: DetectorConfig) -> pd.DataFrame:
    """Run a detector over one session and return its trigger events."""
    t = df["t"].to_numpy(float)
    dt = _dt(df)
    warm = int(round(cfg.warmup_s / dt))
    score = compute_scores(df, cfg)
    comp = compute_components(df, cfg)

    triggers: list[dict] = []
    last = -1e18

    if cfg.method == "timer":
        k = warm
        while k < len(t):
            triggers.append(
                dict(
                    t=float(t[k]),
                    idx=int(k),
                    score=0.0,
                    reason="fixed_interval",
                    dominant="timer",
                )
            )
            k += max(1, int(round(cfg.timer_s / dt)))
        return pd.DataFrame(triggers)

    if cfg.method == "static_hr":
        for k in range(warm, len(t)):
            if score[k] >= cfg.static_hr and (t[k] - last) >= cfg.cooldown_s:
                triggers.append(
                    dict(t=float(t[k]), idx=int(k), score=float(score[k]), reason="hr_high", dominant="hr")
                )
                last = t[k]
        return pd.DataFrame(triggers)

    armed = True
    for k in range(warm, len(t)):
        s = float(score[k])
        if cfg.hysteresis and not armed:
            if s < cfg.tau_lo:
                armed = True
            else:
                continue
        if s >= cfg.tau and (t[k] - last) >= cfg.cooldown_s:
            row = comp.iloc[k]
            dom = max(
                ("hr", float(row["z_hr"])),
                ("hrv", float(row["z_hrv"])),
                ("gsr", float(row["z_gsr"])),
                key=lambda p: p[1],
            )[0]
            triggers.append(
                dict(
                    t=float(t[k]),
                    idx=int(k),
                    score=s,
                    reason=f"{dom}_deviation",
                    dominant=dom,
                    z_hr=float(row["z_hr"]),
                    z_hrv=float(row["z_hrv"]),
                    z_gsr=float(row["z_gsr"]),
                    z_persist=float(row["z_persist"]),
                )
            )
            last = float(t[k])
            armed = False

    return pd.DataFrame(triggers)


# ---------------------------------------------------------------------------
# Method presets (baselines + ablation ladder)
# ---------------------------------------------------------------------------
def method_presets() -> dict[str, DetectorConfig]:
    base = DetectorConfig()
    return {
        "B1_static_hr": DetectorConfig(
            method="static_hr", static_hr=100.0, cooldown_s=600.0
        ),
        "B2_timer": DetectorConfig(method="timer", timer_s=900.0),
        "A0_uni_static": DetectorConfig(
            method="uni_z",
            tau=2.0,
            signed=False,
            robust=False,
            multivariate=False,
            persistence=False,
            hysteresis=False,
            cooldown_s=600.0,
        ),
        "A1_uni_robust": DetectorConfig(
            method="uni_z",
            tau=2.0,
            signed=True,
            robust=True,
            multivariate=False,
            persistence=False,
            hysteresis=False,
            cooldown_s=600.0,
        ),
        "A2_multi": DetectorConfig(
            method="mc_cds", tau=1.8, multivariate=True, persistence=False, hysteresis=False
        ),
        "A3_multi_gate": DetectorConfig(
            method="mc_cds",
            tau=1.8,
            multivariate=True,
            persistence=False,
            motion_gate=True,
            activity_max=40.0,
            hysteresis=False,
        ),
        "A4_full": replace(
            base,
            tau=1.0,
            tau_lo=0.6,
            motion_gate=True,
            activity_max=40.0,
            persistence=True,
            hysteresis=True,
            cooldown_s=480.0,
        ),
    }


BEST_METHOD = "A4_full"
