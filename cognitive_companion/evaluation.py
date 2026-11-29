"""Experiment runner: detection metrics, ablations, threshold sweeps.

Design choices that matter for a fair comparison
-----------------------------------------------
* Session 0 of every user is the *calibration* split: the threshold of each
  adaptive method is selected there by maximising episode-level F1.  Sessions
  1..N-1 are held out and never used for tuning.
* Episode-level matching: a trigger counts as a true positive when it falls
  inside the vulnerability window [load start, fixation end].  A trigger that
  arrives during the 2-3 min load ramp is therefore an *early* detection, which
  is the behaviour we actually want.  Lead time is signed (positive = early).
* Triggers outside every window are false positives; the false-positive rate is
  normalised by non-episode hours, not by total time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .detectors import DetectorConfig, detect, method_presets
from .prompts import (
    STATES,
    TASKS,
    PromptResult,
    fixed_reminder_prompt,
    generic_inversion_prompt,
    summarize_prompts,
    template_prompt,
)
from .simulator import simulate_dataset


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_data(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = root or Path(__file__).resolve().parent.parent
    tel = root / "data" / "telemetry.csv"
    eps = root / "data" / "episodes.csv"
    if tel.exists() and eps.exists():
        return pd.read_csv(tel), pd.read_csv(eps)
    telemetry, episodes = simulate_dataset()
    return telemetry, episodes


def session_keys(telemetry: pd.DataFrame) -> list[tuple[int, int]]:
    return list(
        telemetry.groupby(["user_id", "session_id"]).size().index.tolist()
    )


def split_sessions(keys, calibration_sessions: tuple[int, ...] = (0,)):
    """Return (calibration keys, test keys); the last sessions are held out."""
    cal = [k for k in keys if k[1] in calibration_sessions]
    test = [k for k in keys if k[1] not in calibration_sessions]
    return cal, test


# ---------------------------------------------------------------------------
# per-session scoring
# ---------------------------------------------------------------------------
def score_session(
    df: pd.DataFrame, eps: pd.DataFrame, cfg: DetectorConfig
) -> dict:
    trg = detect(df, cfg)
    t = df["t"].to_numpy(float)
    total_s = float(t[-1] - t[0] + 5.0)

    windows = [
        (float(r.t_alert_start), float(r.t_end), float(r.t_onset), int(r.episode_id))
        for r in eps.itertuples()
    ]
    grace = 180.0  # an alert during the first 3 min of recovery is neither a hit nor a false alarm

    def inside(x: float):
        for a, b, _, eid in windows:
            if a <= x <= b:
                return eid
        return None

    def in_grace(x: float) -> bool:
        return any(b < x <= b + grace for a, b, _, _ in windows)

    tp = fp = 0
    ep_hits: dict[int, list[float]] = {w[3]: [] for w in windows}
    for row in trg.itertuples() if len(trg) else []:
        x = float(row.t)
        eid = inside(x)
        if eid is None:
            if not in_grace(x):
                fp += 1
        else:
            tp += 1
            ep_hits[eid].append(x)

    covered_s = 0.0
    for a, b, _, _ in windows:
        covered_s += max(0.0, b - a) + grace
    covered_s = min(covered_s, total_s)

    matched = {eid: h for eid, h in ep_hits.items() if h}
    leads = [
        next(w[2] for w in windows if w[3] == eid) - min(h)
        for eid, h in matched.items()
    ]

    return {
        "tp": tp,
        "fp": fp,
        "fn": len(windows) - len(matched),
        "n_episodes": len(windows),
        "n_triggers": len(trg),
        "n_matched_ep": len(matched),
        "leads": leads,
        "hours": total_s / 3600.0,
        "non_ep_hours": max(1e-6, (total_s - covered_s) / 3600.0),
        "matched_tp": tp,
    }


def _pool(rows: list[dict]) -> dict:
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    prec = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    n_ep = sum(r["n_episodes"] for r in rows)
    n_matched = sum(r["n_matched_ep"] for r in rows)
    rec = n_matched / n_ep if n_ep else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    leads = [x for r in rows for x in r["leads"]]
    hours = sum(r["hours"] for r in rows)
    non_ep_hours = sum(r["non_ep_hours"] for r in rows)
    n_trig = sum(r["n_triggers"] for r in rows)
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr_per_h": fp / non_ep_hours if non_ep_hours else 0.0,
        "lead_s": float(np.median(leads)) if leads else 0.0,
        "early_frac": float(np.mean([x > 0 for x in leads])) if leads else 0.0,
        "interventions_per_h": n_trig / hours if hours else 0.0,
        "redundancy": tp / n_matched if n_matched else 0.0,
        "n_episodes": n_ep,
        "tp": tp,
        "fp": fp,
    }


def bootstrap_ci(rows: list[dict], metric: str, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(rows)
    if n == 0:
        return (0.0, 0.0)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(_pool([rows[i] for i in idx])[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------
# method evaluation
# ---------------------------------------------------------------------------
def _run_config(
    telemetry: pd.DataFrame,
    episodes: pd.DataFrame,
    keys: list[tuple[int, int]],
    cfg,
) -> list[dict]:
    rows = []
    for uid, sid in keys:
        df = telemetry[(telemetry.user_id == uid) & (telemetry.session_id == sid)]
        eps = episodes[(episodes.user_id == uid) & (episodes.session_id == sid)]
        if df.empty or eps.empty:
            continue
        rows.append(score_session(df, eps, cfg))
    return rows


def calibrate(
    telemetry: pd.DataFrame,
    episodes: pd.DataFrame,
    cal_keys,
    cfg: DetectorConfig,
    grid: np.ndarray,
    max_fpr_per_h: float = 4.0,
) -> tuple[float, pd.DataFrame]:
    """Pick tau on the calibration split: max F1 under an alert budget.

    The budget (at most 4 false interventions per non-episode hour, i.e. one
    every 15 min -- the same cadence as the timer baseline) is the operating
    constraint a wearable can afford; among the thresholds that respect it we
    maximise episode-level F1.
    """
    trials = []
    for tau in grid:
        c = cfg.with_tau(float(tau))
        rows = _run_config(telemetry, episodes, cal_keys, c)
        m = _pool(rows)
        trials.append({"tau": float(tau), **{k: m[k] for k in ("precision", "recall", "f1", "fpr_per_h", "interventions_per_h")}})
    tab = pd.DataFrame(trials).sort_values("tau")
    feasible = tab[tab["fpr_per_h"] <= max_fpr_per_h]
    pool = feasible if not feasible.empty else tab
    best_f1 = float(pool["f1"].max())
    # parsimony rule: take the *largest* tau within 0.01 F1 of the optimum
    stable = pool[pool["f1"] >= best_f1 - 0.01]
    best = stable.sort_values("tau", ascending=False).iloc[0]
    return float(best["tau"]), tab


def evaluate_all(
    with_bootstrap: bool = True,
    telemetry: pd.DataFrame | None = None,
    episodes: pd.DataFrame | None = None,
) -> dict:
    if telemetry is None or episodes is None:
        telemetry, episodes = load_data()
    keys = session_keys(telemetry)
    cal_keys, test_keys = split_sessions(keys)

    presets = method_presets()
    results, rows_by_method, calibration_log = {}, {}, {}

    for name, cfg in presets.items():
        if name.startswith(("B1", "B2")):
            tuned = cfg
            tau = np.nan
        else:
            grid = np.arange(0.6, 4.81, 0.1)
            tau, tab = calibrate(telemetry, episodes, cal_keys, cfg, grid)
            tuned = cfg.with_tau(tau)
            calibration_log[name] = tab
        rows = _run_config(telemetry, episodes, test_keys, tuned)
        m = _pool(rows)
        if with_bootstrap:
            m["f1_ci"] = bootstrap_ci(rows, "f1")
            m["fpr_ci"] = bootstrap_ci(rows, "fpr_per_h")
        m["method"] = name
        m["tau"] = tau
        m["params"] = asdict(tuned)
        results[name] = m
        rows_by_method[name] = rows

    return {
        "metrics": results,
        "rows": rows_by_method,
        "calibration": calibration_log,
        "n_test_sessions": len(test_keys),
        "n_cal_sessions": len(cal_keys),
        "test_hours": sum(r["hours"] for r in rows_by_method["A4_full"]),
    }


def threshold_curve(
    telemetry: pd.DataFrame | None = None, episodes: pd.DataFrame | None = None
) -> pd.DataFrame:
    """F1 / FPR as a function of tau for the two z-score families."""
    if telemetry is None or episodes is None:
        telemetry, episodes = load_data()
    keys = session_keys(telemetry)
    cal_keys, test_keys = split_sessions(keys)
    presets = method_presets()
    out = []
    for name in ("A0_uni_static", "A1_uni_robust", "A4_full"):
        cfg = presets[name]
        for tau in np.arange(0.6, 3.41, 0.2):
            rows = _run_config(telemetry, episodes, test_keys, cfg.with_tau(float(tau)))
            m = _pool(rows)
            out.append(
                {
                    "method": name,
                    "tau": round(float(tau), 2),
                    "f1": m["f1"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "fpr_per_h": m["fpr_per_h"],
                    "interventions_per_h": m["interventions_per_h"],
                }
            )
    return pd.DataFrame(out)


def window_sweep(
    telemetry: pd.DataFrame | None = None, episodes: pd.DataFrame | None = None
) -> pd.DataFrame:
    """How the adaptive baseline window changes performance (A4, tuned tau)."""
    if telemetry is None or episodes is None:
        telemetry, episodes = load_data()
    keys = session_keys(telemetry)
    _, test_keys = split_sessions(keys)
    cfg = method_presets()["A4_full"].with_tau(1.0)
    out = []
    for w in (300, 600, 900, 1800, 2700, 3600):
        c = replace(cfg, window_s=float(w), min_periods_s=float(min(600, w)))
        rows = _run_config(telemetry, episodes, test_keys, c)
        m = _pool(rows)
        out.append(
            {
                "window_min": w / 60.0,
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
                "fpr_per_h": m["fpr_per_h"],
            }
        )
    return pd.DataFrame(out)


def metrics_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, m in results["metrics"].items():
        rows.append(
            {
                "Method": name,
                "tau": "-" if not np.isfinite(m["tau"]) else f"{m['tau']:.1f}",
                "Precision": round(m["precision"], 3),
                "Recall": round(m["recall"], 3),
                "F1": round(m["f1"], 3),
                "FPR/h": round(m["fpr_per_h"], 2),
                "Lead (s)": int(m["lead_s"]),
                "Early %": round(100 * m["early_frac"]),
                "Int/h": round(m["interventions_per_h"], 1),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# prompt evaluation
# ---------------------------------------------------------------------------
def evaluate_prompts(
    use_llm: bool = False,
    repeats: int = 5,
    settings=None,
    llm_repeats: int = 1,
    progress: bool = False,
) -> tuple[pd.DataFrame, dict[str, list[PromptResult]]]:
    """Compare the four prompt generators on the same rubric."""
    from .llm import generate_inversion

    banks: dict[str, list[PromptResult]] = {
        "G0_fixed": [],
        "G1_generic_inversion": [],
        "G2_template_routed": [],
    }
    if use_llm:
        from .llm import is_available

        ok, msg = is_available(settings)
        if ok:
            banks["G3_llm_routed"] = []
            print(f"[llm] {msg}", flush=True)
        else:
            use_llm = False
            print(f"[llm] unavailable -> skipping G3 ({msg})", flush=True)
            print("[llm] the rest of the prompt benchmark still runs", flush=True)

    for ti, task in enumerate(TASKS):
        for dom in STATES:
            for seed in range(repeats):
                banks["G0_fixed"].append(fixed_reminder_prompt(task, seed))
                banks["G1_generic_inversion"].append(generic_inversion_prompt(task, seed))
                banks["G2_template_routed"].append(template_prompt(task, dom, seed))
                if use_llm and seed < llm_repeats:
                    banks["G3_llm_routed"].append(
                        generate_inversion(task, dom, seed, use_llm=True, settings=settings)
                    )
        if use_llm and progress:
            print(f"[llm] task {ti + 1}/{len(TASKS)} done", flush=True)

    rows = []
    for name, results in banks.items():
        m = summarize_prompts(results)
        rows.append({"Generator": name, **m})
    return pd.DataFrame(rows), banks


def main(
    root: Path | None = None,
    with_llm: bool = False,
    skip_detection: bool = False,
    llm_repeats: int = 1,
) -> dict:
    root = root or Path(__file__).resolve().parent.parent
    (root / "results").mkdir(exist_ok=True)

    payload: dict = {}
    if not skip_detection:
        print("[1/3] detection: calibrating and scoring 7 methods...", flush=True)
        res = evaluate_all()
        tab = metrics_table(res)
        tab.to_csv(root / "results" / "detection_table.csv", index=False)

        print("[2/3] threshold sweep...", flush=True)
        curve = threshold_curve()
        curve.to_csv(root / "results" / "threshold_curve.csv", index=False)

        print("[3/3] window sweep...", flush=True)
        win = window_sweep()
        win.to_csv(root / "results" / "window_sweep.csv", index=False)

        abl = tab[tab["Method"].str.startswith("A")].copy()
        abl.to_csv(root / "results" / "ablation_table.csv", index=False)

        slim = {
            k: {
                kk: (list(vv) if isinstance(vv, tuple) else vv)
                for kk, vv in v.items()
                if kk != "params"
            }
            for k, v in res["metrics"].items()
        }
        payload = {
            "metrics": slim,
            "n_test_sessions": res["n_test_sessions"],
            "n_cal_sessions": res["n_cal_sessions"],
            "test_hours": res["test_hours"],
        }
    else:
        print("[skip] detection tables left untouched", flush=True)
        tab = None
        win = None

    print("[prompts] benchmarking generators (G0/G1/G2" + ("/G3" if with_llm else "") + ")...", flush=True)
    prompt_tab, banks = evaluate_prompts(
        use_llm=with_llm, llm_repeats=llm_repeats, progress=True
    )
    prompt_tab.to_csv(root / "results" / "prompt_table.csv", index=False)
    (root / "results" / "prompt_examples.json").write_text(
        json.dumps(
            {
                name: [
                    {
                        "text": r.text,
                        "operator": r.operator,
                        "dominant": r.dominant,
                        **{k: v for k, v in r.checks.items()},
                    }
                    for r in res[:6]
                ]
                for name, res in banks.items()
            },
            indent=2,
        )
    )

    if payload:
        (root / "results" / "detection_metrics.json").write_text(
            json.dumps(payload, indent=2)
        )
        print()
        print(tab.to_string(index=False))
    print()
    print(prompt_tab.to_string(index=False))
    if win is not None:
        print()
        print(win.to_string(index=False))
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Project Part II evaluation harness")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="also benchmark G3 with the local Ollama model (LLM_MODEL)",
    )
    parser.add_argument(
        "--skip-detection",
        action="store_true",
        help="skip the (slow) detection/threshold/window runs and only benchmark prompts",
    )
    parser.add_argument(
        "--llm-repeats",
        type=int,
        default=1,
        help="prompts per (task, signal) for G3; 1 gives 40 model calls",
    )
    args = parser.parse_args()
    main(with_llm=args.with_llm, skip_detection=args.skip_detection, llm_repeats=args.llm_repeats)
