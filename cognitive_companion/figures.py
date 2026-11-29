"""Publication figures for the Part-II write-up (PDF + PNG)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .detectors import detect, method_presets
from .evaluation import load_data

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "results" / "figs"

C_BLUE = "#2b6cb0"
C_ORANGE = "#dd6b20"
C_GREEN = "#2f855a"
C_RED = "#c53030"
C_PURPLE = "#6b46c1"
C_GRAY = "#4a5568"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


def _save(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=200)
    plt.close(fig)


def _pick_session(telemetry: pd.DataFrame, episodes: pd.DataFrame) -> tuple[int, int]:
    """A session with a duration in 40-60 min and >=2 episodes."""
    best = None
    for (uid, sid), df in telemetry.groupby(["user_id", "session_id"]):
        if sid == 0:
            continue
        mins = df["t"].max() / 60.0
        n_ep = len(episodes[(episodes.user_id == uid) & (episodes.session_id == sid)])
        if 40 <= mins <= 62 and n_ep >= 2:
            score = abs(mins - 50)
            if best is None or score < best[0]:
                best = (score, int(uid), int(sid))
    if best is None:
        return 0, 1
    return best[1], best[2]


def fig_timeline() -> None:
    telemetry, episodes = load_data()
    uid, sid = _pick_session(telemetry, episodes)
    df = telemetry[(telemetry.user_id == uid) & (telemetry.session_id == sid)].reset_index(drop=True)
    eps = episodes[(episodes.user_id == uid) & (episodes.session_id == sid)]
    cfg = method_presets()["A4_full"].with_tau(1.0)
    trg = detect(df, cfg)
    from .detectors import compute_components, compute_scores

    comp = compute_components(df, cfg)
    score = compute_scores(df, cfg)
    t = df["t"].to_numpy() / 60.0

    fig, axes = plt.subplots(
        3, 1, figsize=(6.4, 4.1), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.5, 0.8]}
    )
    ax = axes[0]
    for _, e in eps.iterrows():
        ax.axvspan(e.t_alert_start / 60, e.t_end / 60, color=C_ORANGE, alpha=0.13, lw=0)
    ax.plot(t, df["hr"], color=C_GRAY, lw=0.7, alpha=0.75, label="HR")
    ax.plot(t, comp["baseline_hr"], color="black", lw=1.0, ls="--", label="robust baseline")
    if len(trg):
        ax.scatter(
            trg["t"] / 60,
            df["hr"].to_numpy()[trg["idx"].to_numpy()],
            s=26,
            color=C_RED,
            zorder=5,
            label="intervention",
            edgecolor="white",
            linewidth=0.6,
        )
    ax.set_ylabel("HR (bpm)")
    ax.legend(loc="upper left", ncol=3, frameon=False)
    ax.set_title(f"User {uid}, session {sid}: telemetry, deviation score and interventions")

    ax = axes[1]
    for _, e in eps.iterrows():
        ax.axvspan(e.t_alert_start / 60, e.t_end / 60, color=C_ORANGE, alpha=0.13, lw=0)
    gated = df["activity"].to_numpy(float) > cfg.activity_max
    ax.fill_between(t, 0, 4.2, where=gated, color=C_GREEN, alpha=0.10, lw=0, label="gated (motion)")
    ax.plot(t, score, color=C_BLUE, lw=1.1, label="CDS $D(t)$")
    ax.axhline(1.0, color=C_RED, ls="--", lw=0.9, label=r"$\tau_{hi}$")
    ax.axhline(0.6, color=C_RED, ls=":", lw=0.8, label=r"$\tau_{lo}$")
    ax.set_ylabel("CDS")
    ax.set_ylim(0, 4.2)
    ax.legend(loc="upper left", ncol=4, frameon=False)

    ax = axes[2]
    ax.fill_between(t, 0, df["activity"], color=C_GREEN, alpha=0.35, lw=0)
    ax.axhline(40, color=C_GRAY, ls="--", lw=0.8)
    ax.set_ylabel("activity")
    ax.set_xlabel("time (minutes)")
    ax.set_ylim(0, 100)
    ax.text(0.995, 0.86, "motion gate", ha="right", va="top", color=C_GRAY, fontsize=6.5,
            transform=ax.transAxes)
    _save(fig, "fig_timeline")


def fig_detection() -> None:
    metrics = json.loads((ROOT / "results" / "detection_metrics.json").read_text())["metrics"]
    order = ["B1_static_hr", "B2_timer", "A0_uni_static", "A1_uni_robust", "A2_multi", "A3_multi_gate", "A4_full"]
    labels = ["Static HR", "Timer", "A0 uni-static", "A1 uni-robust", "A2 +fusion", "A3 +gate", "A4 full"]
    f1 = [metrics[m]["f1"] for m in order]
    lo = [metrics[m]["f1_ci"][0] for m in order]
    hi = [metrics[m]["f1_ci"][1] for m in order]
    fpr = [metrics[m]["fpr_per_h"] for m in order]
    colors = [C_GRAY, C_GRAY] + [C_BLUE, C_BLUE, C_PURPLE, C_GREEN, C_GREEN]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    x = np.arange(len(order))
    ax.bar(x, f1, color=colors, width=0.68, alpha=0.9)
    ax.errorbar(x, f1, yerr=[np.array(f1) - np.array(lo), np.array(hi) - np.array(f1)],
                fmt="none", ecolor="black", elinewidth=0.7, capsize=2)
    for xi, v, h in zip(x, f1, hi):
        ax.text(xi, h + 0.035, f"{v:.2f}", ha="center", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("episode-level F1")
    ax.set_title("(a) Detection quality (95% bootstrap CI)")

    ax = axes[1]
    ax.bar(x, fpr, color=colors, width=0.68, alpha=0.9)
    for xi, v in zip(x, fpr):
        ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("false alarms / h")
    ax.set_title("(b) Alert burden")
    fig.tight_layout()
    _save(fig, "fig_detection")


def fig_threshold() -> None:
    tab = pd.read_csv(ROOT / "results" / "threshold_curve.csv")
    names = {"A0_uni_static": ("A0 uni-static", C_ORANGE, "--"), "A1_uni_robust": ("A1 uni-robust", C_BLUE, "-."), "A4_full": ("A4 full", C_GREEN, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2))
    ax = axes[0]
    for m, (lab, col, ls) in names.items():
        d = tab[tab.method == m]
        ax.plot(d.tau, d.f1, color=col, ls=ls, lw=1.2, label=lab)
    ax.set_xlabel(r"threshold $\tau$")
    ax.set_ylabel("F1 (held-out)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    ax.set_title("(a) F1 vs. threshold")

    ax = axes[1]
    for m, (lab, col, ls) in names.items():
        d = tab[tab.method == m]
        ax.plot(d.tau, d.fpr_per_h, color=col, ls=ls, lw=1.2, label=lab)
    ax.set_xlabel(r"threshold $\tau$")
    ax.set_ylabel("false alarms / h")
    ax.set_title("(b) False alarms vs. threshold")
    fig.tight_layout()
    _save(fig, "fig_threshold")


def fig_prompts() -> None:
    tab = pd.read_csv(ROOT / "results" / "prompt_table.csv").set_index("Generator")
    order = ["G0_fixed", "G1_generic_inversion", "G2_template_routed"]
    rows = ["G0 fixed reminder", "G1 generic inversion", "G2 routed + grounded"]
    cols = [
        ("reversal_rate", "reversal\ncue"),
        ("concrete", "concrete\naction"),
        ("grounding_rate", "task\ngrounded"),
        ("question_rate", "ends with\na question"),
        ("platitude_rate", "no\nplatitude"),
        ("jaccard_distance", "diversity\n(1-Jacc)"),
    ]
    # 'concrete' is not aggregated in the CSV: recompute from the banks
    from .prompts import (
        STATES,
        TASKS,
        fixed_reminder_prompt,
        generic_inversion_prompt,
        template_prompt,
    )

    banks = {
        "G0_fixed": [fixed_reminder_prompt(t, s) for t in TASKS for d in STATES for s in range(5)],
        "G1_generic_inversion": [generic_inversion_prompt(t, s) for t in TASKS for d in STATES for s in range(5)],
        "G2_template_routed": [template_prompt(t, d, s) for t in TASKS for d in STATES for s in range(5)],
    }
    mat = np.zeros((len(order), len(cols)))
    for i, g in enumerate(order):
        rs = banks[g]
        for j, (key, _) in enumerate(cols):
            if key == "concrete":
                mat[i, j] = float(np.mean([r.checks["concrete"] for r in rs]))
            elif key == "platitude_rate":
                mat[i, j] = 1.0 - tab.loc[g, "platitude_rate"]
            else:
                mat[i, j] = tab.loc[g, key]

    fig, ax = plt.subplots(figsize=(4.5, 1.9))
    ax.imshow(mat, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[1] for c in cols], fontsize=6.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(rows)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                fontsize=6.5, color="white" if mat[i, j] > 0.55 else "black",
            )
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Prompt quality (200 prompts per generator)")
    fig.tight_layout()
    _save(fig, "fig_prompts")


def fig_window() -> None:
    tab = pd.read_csv(ROOT / "results" / "window_sweep.csv")
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    ax.plot(tab.window_min, tab.f1, marker="o", ms=3, color=C_BLUE, lw=1.2)
    ax.plot(tab.window_min, tab.precision, marker="s", ms=3, color=C_GREEN, lw=1.1)
    ax.set_xlabel("robust baseline window (minutes)")
    ax.set_ylabel("score")
    ax.set_ylim(0.4, 1.0)
    ax2 = ax.twinx()
    ax2.set_ylim(0.6, 3.2)
    ax2.plot(tab.window_min, tab.fpr_per_h, marker="^", ms=3, color=C_RED, lw=1.0, ls="--")
    ax2.set_ylabel("false alarms / h", color=C_RED)
    ax2.tick_params(axis="y", colors=C_RED)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_RED)
    ax.set_xlim(0, 82)
    ax.annotate("F1", (60, tab.f1.iloc[-1]), textcoords="offset points", xytext=(5, 4), color=C_BLUE, fontsize=6.5)
    ax.annotate("precision", (60, tab.precision.iloc[-1]), textcoords="offset points", xytext=(5, -8), color=C_GREEN, fontsize=6.5)
    ax2.annotate("false alarms/h", (60, tab.fpr_per_h.iloc[-1]), textcoords="offset points", xytext=(5, -2), color=C_RED, fontsize=6.5)
    ax.set_title("Window sensitivity (A4, $\\tau=1.0$)")
    fig.tight_layout()
    _save(fig, "fig_window")


def main() -> None:
    fig_timeline()
    fig_detection()
    fig_threshold()
    fig_prompts()
    fig_window()
    print(f"figures written to {FIGS}")


if __name__ == "__main__":
    main()
