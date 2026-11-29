"""Streamlit demo: Smartwatch-Integrated Cognitive Companion.

Run with:
    streamlit run cognitive_companion/app.py

Everything is local: the simulator, the detectors, and (optionally) an Ollama
model such as llama3.2.  With no LLM reachable the app falls back to the
deterministic, state-routed inversion templates.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from cognitive_companion.detectors import compute_components, compute_scores, detect, method_presets
from cognitive_companion.evaluation import (
    evaluate_all,
    evaluate_prompts,
    metrics_table,
    threshold_curve,
)
from cognitive_companion.llm import LLMSettings, generate_inversion, is_available
from cognitive_companion.prompts import OPERATORS, SIGNAL_TEXT, STATES
from cognitive_companion.simulator import SimConfig, dataset_summary, simulate_dataset

plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#111827",
        "savefig.facecolor": "#0f172a",
        "text.color": "#f8fafc",
        "axes.labelcolor": "#f8fafc",
        "xtick.color": "#e2e8f0",
        "ytick.color": "#e2e8f0",
        "axes.edgecolor": "#64748b",
        "legend.edgecolor": "#64748b",
    }
)

FIGS = ROOT / "results" / "figs"
RESULTS = ROOT / "results"

C_BLUE = "#60a5fa"
C_ORANGE = "#fbbf24"
C_GREEN = "#34d399"
C_RED = "#fb7185"
C_GRAY = "#e2e8f0"

st.set_page_config(
    page_title="Cognitive Companion · Reverse Thinking",
    page_icon="🧠",
    layout="wide",
)


# ---------------------------------------------------------------------------
# cached resources
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_dataset(seed: int, users: int, sessions: int):
    cfg = SimConfig(users=users, sessions_per_user=sessions, seed=seed)
    return simulate_dataset(cfg)


@st.cache_data(show_spinner=False, ttl=60)
def llm_status(model: str, base_url: str):
    return is_available(LLMSettings(model=model, base_url=base_url, timeout=3.0))


@st.cache_data(show_spinner=False)
def cached_evaluation(seed: int, users: int, sessions: int):
    tel, eps = cached_dataset(seed, users, sessions)
    res = evaluate_all(telemetry=tel, episodes=eps)
    tab = metrics_table(res)
    curve = threshold_curve(tel, eps)
    prompt_tab, _ = evaluate_prompts()
    return res, tab, curve, prompt_tab


# ---------------------------------------------------------------------------
# plotting helpers
# ---------------------------------------------------------------------------
def session_figure(df: pd.DataFrame, eps: pd.DataFrame, cfg, cursor_idx: int, trg=None):
    comp = compute_components(df, cfg)
    score = compute_scores(df, cfg)
    if trg is None:
        trg = detect(df, cfg)
    t = df["t"].to_numpy() / 60.0
    cut = t[cursor_idx]

    fig, axes = plt.subplots(
        3, 1, figsize=(11.5, 5.6), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.5, 0.9]},
    )
    fig.patch.set_facecolor("#0f172a")

    ax = axes[0]
    for _, e in eps.iterrows():
        ax.axvspan(e.t_alert_start / 60, e.t_end / 60, color=C_ORANGE, alpha=0.22, lw=0)
    ax.plot(t, df["hr"], color="#cbd5e0", lw=0.8)
    ax.plot(t[: cursor_idx + 1], df["hr"].to_numpy()[: cursor_idx + 1], color=C_GRAY, lw=1.0, label="HR")
    ax.plot(t, comp["baseline_hr"], color="#f8fafc", lw=1.0, ls="--", label="baseline")
    past = trg[trg["t"] <= df["t"].iloc[cursor_idx]] if len(trg) else trg
    if len(past):
        ax.scatter(
            past["t"] / 60,
            df["hr"].to_numpy()[past["idx"].to_numpy()],
            s=45, color=C_RED, zorder=5, edgecolor="white", linewidth=0.8, label="intervention",
        )
    ax.axvline(cut, color=C_BLUE, lw=1.2, alpha=0.8)
    ax.set_ylabel("HR (bpm)")
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8)
    ax.set_title("Simulated session — orange bands are labelled fixation episodes")

    ax = axes[1]
    for _, e in eps.iterrows():
        ax.axvspan(e.t_alert_start / 60, e.t_end / 60, color=C_ORANGE, alpha=0.22, lw=0)
    gated = df["activity"].to_numpy(float) > cfg.activity_max
    ax.fill_between(t, 0, 4.4, where=gated, color=C_GREEN, alpha=0.20, lw=0, label="motion-gated")
    ax.plot(t, score, color=C_BLUE, lw=1.1, label="CDS")
    ax.axhline(cfg.tau, color=C_RED, ls="--", lw=1.0, label="threshold")
    ax.axhline(cfg.tau_lo, color=C_RED, ls=":", lw=0.9, label="lower threshold")
    ax.axvline(cut, color=C_BLUE, lw=1.2, alpha=0.8)
    ax.set_ylabel("CDS")
    ax.set_ylim(0, 4.4)
    ax.legend(loc="upper left", ncol=4, frameon=False)

    ax = axes[2]
    ax.fill_between(t, 0, df["activity"], color=C_GREEN, alpha=0.35, lw=0)
    ax.axhline(cfg.activity_max, color=C_GRAY, ls="--", lw=0.8)
    ax.axvline(cut, color=C_BLUE, lw=1.2, alpha=0.8)
    ax.set_ylabel("activity")
    ax.set_xlabel("time (min)")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    return fig, trg


OP_LABEL = {
    "reverse_goal": "reverse the goal",
    "negate_assumption": "negate the assumption",
    "reverse_timeline": "reverse the timeline",
    "invert_constraint": "invert the constraint",
    "reverse_stakeholder": "reverse the stakeholder",
    "subtract": "subtract one element",
    "none": "—",
}
SRC_LABEL = {"llm": "llama3.2", "template": "template", "template_fallback": "template (offline)"}


def prompt_card(prompt, task: str, simple: bool = False):
    checks = prompt.checks
    if simple:
        badges = " · ".join(
            [
                ("✅" if checks["reversal"] else "❌") + " reversal",
                ("✅" if checks["concrete"] else "❌") + " action",
                ("✅" if checks["grounded"] else "❌") + " grounded",
                ("✅" if checks["question"] else "❌") + " question",
            ]
        )
        st.markdown(f"#### {prompt.text}")
        st.caption(
            f"Operator: **{OP_LABEL.get(prompt.operator, prompt.operator)}** · "
            f"generated by **{SRC_LABEL.get(prompt.source, prompt.source)}** · {prompt.latency_ms:.0f} ms"
        )
        st.caption(badges)
        return
    badges = " · ".join(
        [
            ("✅" if checks["reversal"] else "❌") + " reversal",
            ("✅" if checks["concrete"] else "❌") + " action",
            ("✅" if checks["grounded"] else "❌") + " grounded",
            ("✅" if checks["question"] else "❌") + " question",
        ]
    )
    st.markdown(f"#### {prompt.text}")
    st.caption(
        f"source: **{prompt.source}** · operator: **{OPERATORS.get(prompt.operator, {}).get('name', prompt.operator)}** "
        f"· signal: **{SIGNAL_TEXT.get(prompt.dominant, prompt.dominant)}** "
        f"· {prompt.latency_ms:.0f} ms"
    )
    st.caption(badges)


# ---------------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🧠 Cognitive Companion")
st.sidebar.caption("Project Part II · Creative Thinking for AI & IoT")

simple_mode = st.sidebar.toggle(
    "Simple demo mode",
    value=True,
    help="Hide tables and technical parameters; keep only what you present.",
)

if simple_mode:
    seed, n_users, n_sessions = 20261122, 10, 4
    method = "A4_full"
    cfg = method_presets()["A4_full"]
    tau = float(cfg.tau)
    cooldown = int(cfg.cooldown_s / 60)
    st.sidebar.caption("10 users · 4 sessions · A4, τ = 1.0")
else:
    with st.sidebar.expander("Dataset", expanded=False):
        seed = st.number_input("Simulation seed", value=20261122, step=1, format="%d")
        n_users = st.slider("Users", 4, 16, 10)
        n_sessions = st.slider("Sessions / user", 2, 6, 4)

tel, eps = cached_dataset(int(seed), int(n_users), int(n_sessions))
summary = dataset_summary(tel, eps)
if not simple_mode:
    st.sidebar.caption(
        f"{summary['samples']:,} samples · {summary['sessions']} sessions · "
        f"{summary['hours']} h · {summary['episodes']} labelled episodes"
    )

if not simple_mode:
    with st.sidebar.expander("Detector", expanded=True):
        method = st.selectbox(
            "Detector",
            list(method_presets()),
            index=list(method_presets()).index("A4_full"),
            format_func=lambda m: {
                "B1_static_hr": "B1 · static HR ≥ 100",
                "B2_timer": "B2 · fixed 15-min timer",
                "A0_uni_static": "A0 · Part-I |z| static",
                "A1_uni_robust": "A1 · signed z, robust",
                "A2_multi": "A2 · + HRV/GSR fusion",
                "A3_multi_gate": "A3 · + motion gate",
                "A4_full": "A4 · full (ours)",
            }[m],
        )
        base = method_presets()[method]
        tau = st.slider("Threshold τ", 0.4, 4.0, float(base.tau), 0.1)
        cooldown = st.slider("Cooldown (min)", 0, 20, int(base.cooldown_s / 60))
        cfg = replace(base, tau=tau, cooldown_s=cooldown * 60.0)

with st.sidebar.expander("Local LLM", expanded=True):
    default_model = os.environ.get("LLM_MODEL", "llama3.2")
    default_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    use_llm = st.toggle("Use local LLM", value=True)
    model = st.text_input("Model", value=default_model)
    base_url = st.text_input("Ollama URL", value=default_url)
    ok, msg = llm_status(model, base_url)
    if ok:
        st.success(f"connected · {model}")
    else:
        st.warning("offline → deterministic fallback")
        st.caption(msg)

task = st.sidebar.text_input(
    "Current task", value="the discussion section of my thesis"
)

users = sorted(tel["user_id"].unique())
default_user = int(users[0])
user = st.sidebar.selectbox("User", users, index=users.index(default_user))
sessions = sorted(tel[tel.user_id == user]["session_id"].unique())
session = st.sidebar.selectbox("Session", sessions, index=min(1, len(sessions) - 1))

df = tel[(tel.user_id == user) & (tel.session_id == session)].reset_index(drop=True)
ep = eps[(eps.user_id == user) & (eps.session_id == session)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# tabs
# ---------------------------------------------------------------------------
tab_live, tab_eval, tab_prompt, tab_about = st.tabs(
    ["Demo", "Results", "Prompt lab", "About"]
    if simple_mode
    else ["Live monitor", "Experiment", "Prompt lab", "About"]
)

# ------------------------------- live --------------------------------------
with tab_live:
    key = f"cursor_{user}_{session}_{int(seed)}_{method}_{tau}_{cooldown}"
    trg_all = detect(df, cfg)

    tmax = float(df["t"].max() / 60.0)
    first_hit = float(trg_all["t"].iloc[0] / 60.0) if len(trg_all) else tmax
    start_at = min(max(first_hit + 0.2, 1.0), tmax)

    controls = st.columns([2.4, 1, 1, 1])
    with controls[0]:
        cursor = st.slider(
            "Session time (min)",
            0.0,
            tmax,
            start_at,
            step=1.0,
            key=key,
        )
    idx = int(np.searchsorted(df["t"].to_numpy() / 60.0, cursor, side="right") - 1)
    idx = max(5, min(idx, len(df) - 1))

    with controls[1]:
        step = st.button("Advance +5 min", use_container_width=True)
    with controls[2]:
        autoplay = st.button("Auto-play", type="primary", use_container_width=True)
    with controls[3]:
        st.metric("Interventions", int((trg_all["t"] <= df["t"].iloc[idx]).sum()) if len(trg_all) else 0)

    chart_slot = st.empty()
    fig, trg = session_figure(df, ep, cfg, idx, trg_all)
    chart_slot.pyplot(fig, use_container_width=True)
    plt.close(fig)

    row = df.iloc[idx]
    comp_now = compute_components(df, cfg).iloc[idx]
    if simple_mode:
        c1, c2, c3 = st.columns(3)
        c1.metric("Heart rate", f"{row.hr:.0f} bpm")
        c2.metric("CDS score", f"{compute_scores(df, cfg)[idx]:.2f}", f"τ = {tau:.1f}")
        c3.metric("Interventions", int((trg_all["t"] <= row.t).sum()) if len(trg_all) else 0)
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Heart rate", f"{row.hr:.0f} bpm")
        c2.metric("HRV (RMSSD)", f"{row.hrv_rmssd:.0f} ms")
        c3.metric("EDA", f"{row.gsr:.1f} µS")
        c4.metric("Activity", f"{row.activity:.0f}")
        c5.metric("CDS", f"{compute_scores(df, cfg)[idx]:.2f}", f"τ = {tau:.1f}")

    state_color = {
        "flow": "#2f855a", "load": "#b7791f", "fixation": "#c53030",
        "recovery": "#2b6cb0", "calm": "#6b46c1", "active": "#718096",
    }
    if simple_mode:
        vi_state = {
            "flow": "working", "load": "rising load", "fixation": "fixated",
            "recovery": "recovering", "calm": "relaxed", "active": "walking",
        }
        st.markdown(
            f"<div style='padding:8px 14px;border-radius:6px;background:{state_color.get(row.state,'#888')}22;"
            f"border-left:5px solid {state_color.get(row.state,'#888')}'>"
            f"<b style='font-size:1.05rem'>State:</b> {vi_state.get(row.state, row.state)}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div style='padding:6px 12px;border-radius:6px;background:{state_color.get(row.state,'#888')}22;"
            f"border-left:4px solid {state_color.get(row.state,'#888')}'>"
            f"<b>Latent state:</b> {row.state} &nbsp;·&nbsp; "
            f"<b>z<sub>HR</sub></b> {comp_now.z_hr:.2f} &nbsp; "
            f"<b>z<sub>HRV</sub></b> {comp_now.z_hrv:.2f} &nbsp; "
            f"<b>z<sub>EDA</sub></b> {comp_now.z_gsr:.2f} &nbsp; "
            f"<b>persistence</b> {comp_now.z_persist:.2f}</div>",
            unsafe_allow_html=True,
        )

    fired = trg[trg["t"] <= row.t] if len(trg) else trg
    if len(fired):
        last = fired.iloc[-1]
        cache_key = f"prompt_{user}_{session}_{int(last.t)}_{tau}_{model}_{use_llm}"
        if cache_key not in st.session_state:
            with st.spinner("generating intervention…"):
                st.session_state[cache_key] = generate_inversion(
                    task, last.dominant, seed=int(last.t), use_llm=use_llm,
                    settings=LLMSettings(model=model, base_url=base_url),
                )
        prompt = st.session_state[cache_key]
        when = last.t / 60.0
        if simple_mode:
            st.markdown(f"**Intervention at {when:.1f} min**")
        else:
            st.markdown(
                f"**Latest intervention** · t = {when:.1f} min · dominant signal: `{last.dominant}` · D = {last.score:.2f}"
            )
        prompt_card(prompt, task, simple=simple_mode)
    else:
        st.info("No intervention yet — move the time cursor forward.")

    if autoplay:
        bar = st.progress(0.0)
        for k, end in enumerate(range(idx, len(df), 15)):
            fig, _ = session_figure(df, ep, cfg, end)
            chart_slot.pyplot(fig, use_container_width=True)
            plt.close(fig)
            bar.progress(min(1.0, (k + 1) / max(1, (len(df) - idx) // 15)))
            time.sleep(0.08)

    if simple_mode:
        with st.expander("Speaker notes (rehearse)"):
            st.markdown(
                "1. **What this is:** simulated data, one sample every 5 seconds; orange bands are real fixation episodes.\n"
                "2. **What the system does:** it intervenes when the deviation score crosses the threshold; "
                "walking segments (green) are skipped, so no false alarm.\n"
                "3. **Result:** a reverse-thinking question appears on the wrist, grounded in the current task."
            )
    with st.expander("Trigger log" if not simple_mode else "Technical log"):
        if len(trg):
            log = trg.copy()
            log["time_min"] = (log["t"] / 60.0).round(1)
            log["in_episode"] = log["t"].apply(
                lambda x: bool(((ep.t_alert_start <= x) & (x <= ep.t_end)).any()) if len(ep) else False
            )
            cols = [c for c in ["time_min", "score", "dominant", "reason", "in_episode"] if c in log]
            st.dataframe(log[cols].round(2), use_container_width=True, hide_index=True)
        else:
            st.write("No triggers for this configuration.")

    st.caption(
        f"Labelled episodes in this session: {len(ep)}. The shaded bands are ground truth "
        "from the simulator (load ramp + fixation)."
    )

# ------------------------------- eval --------------------------------------
with tab_eval:
    if simple_mode:
        st.subheader("Quick comparison (held-out)")
        tab_file = RESULTS / "detection_table.csv"
        if tab_file.exists():
            tbl = pd.read_csv(tab_file)
            pick = tbl[tbl["Method"].isin(["B1_static_hr", "B2_timer", "A4_full"])].copy()
            label = {"B1_static_hr": "HR ≥ 100", "B2_timer": "15-min timer", "A4_full": "A4 (ours)"}
            pick["Label"] = pick["Method"].map(label)
            table = pick.set_index("Label")[["F1", "FPR/h"]].rename(
                columns={"F1": "F1 score", "FPR/h": "False alarms / hour"}
            )
            st.table(table.round(3))
            st.caption("Higher F1 is better; fewer false alarms are better. A4 is the proposed method.")
        else:
            st.info("No results/detection_table.csv yet. Run `python -m cognitive_companion.evaluation` once.")
    else:
        st.subheader("Held-out comparison")
        st.write(
            "Session 0–1 per user are used to calibrate τ; sessions 2+ are held out. "
            "A trigger inside an episode window is a true positive; the first three minutes "
            "of recovery are a grace zone."
        )
        if st.button("Run experiment on this dataset", type="primary"):
            st.session_state["run_eval"] = True
        if st.session_state.get("run_eval"):
            with st.spinner("running 7 detectors over held-out sessions…"):
                res, tab, curve, prompt_tab = cached_evaluation(int(seed), int(n_users), int(n_sessions))
            st.dataframe(tab, use_container_width=True, hide_index=True)
            m = res["metrics"]["A4_full"]
            a, b, c, d = st.columns(4)
            a.metric("A4 F1", f"{m['f1']:.3f}", f"95% CI {m['f1_ci'][0]:.2f}–{m['f1_ci'][1]:.2f}")
            b.metric("Precision / recall", f"{m['precision']:.2f} / {m['recall']:.2f}")
            c.metric("False alarms", f"{m['fpr_per_h']:.2f} / h")
            d.metric("Interventions", f"{m['interventions_per_h']:.1f} / h")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Ablation ladder**")
                abl = tab[tab["Method"].str.startswith("A")]
                st.dataframe(abl[["Method", "tau", "Precision", "Recall", "F1", "FPR/h"]], hide_index=True, use_container_width=True)
            with col2:
                st.markdown("**Prompt generators**")
                st.dataframe(
                    prompt_tab[["Generator", "compliance_rate", "grounding_rate", "distinct_2", "platitude_rate"]],
                    hide_index=True, use_container_width=True,
                )

            fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
            ax[0].plot(curve[curve.method == "A0_uni_static"].tau, curve[curve.method == "A0_uni_static"].f1, "--", color=C_ORANGE, label="A0 uni-static")
            ax[0].plot(curve[curve.method == "A1_uni_robust"].tau, curve[curve.method == "A1_uni_robust"].f1, "-.", color=C_BLUE, label="A1 uni-robust")
            ax[0].plot(curve[curve.method == "A4_full"].tau, curve[curve.method == "A4_full"].f1, "-", color=C_GREEN, label="A4 full")
            ax[0].set_xlabel("τ"); ax[0].set_ylabel("F1 (held-out)"); ax[0].legend(frameon=False); ax[0].set_title("F1 vs threshold")
            ax[1].plot(curve[curve.method == "A0_uni_static"].tau, curve[curve.method == "A0_uni_static"].fpr_per_h, "--", color=C_ORANGE, label="A0")
            ax[1].plot(curve[curve.method == "A1_uni_robust"].tau, curve[curve.method == "A1_uni_robust"].fpr_per_h, "-.", color=C_BLUE, label="A1")
            ax[1].plot(curve[curve.method == "A4_full"].tau, curve[curve.method == "A4_full"].fpr_per_h, "-", color=C_GREEN, label="A4")
            ax[1].set_xlabel("τ"); ax[1].set_ylabel("false alarms / h"); ax[1].legend(frameon=False); ax[1].set_title("False alarms vs threshold")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("Press the button to run the comparison on the current simulation seed.")

        st.divider()
        st.markdown("**Local LLM benchmark (G3)** — 40 prompts with the model in the sidebar.")
        st.caption(
            "G2 (template) is 100% rubric-compliant but lexically narrow; llama3.2 is far more "
            "diverse but complies roughly half the time. Measure it here."
        )
        if st.button("Benchmark the local LLM", use_container_width=False):
            with st.spinner("generating 40 prompts…"):
                pt, _ = evaluate_prompts(use_llm=True, llm_repeats=1)
            st.session_state["llm_prompt_table"] = pt
        if "llm_prompt_table" in st.session_state:
            pt = st.session_state["llm_prompt_table"]
            if "G3_llm_routed" in set(pt["Generator"]):
                st.dataframe(pt, use_container_width=True, hide_index=True)
            else:
                st.warning(
                    "No local model reachable — start Ollama and pull the model named in the sidebar."
                )

# ------------------------------ prompt lab ----------------------------------
with tab_prompt:
    st.subheader("State-conditioned reverse-thinking prompt")
    left, right = st.columns([1, 1.2])
    with left:
        lab_task = st.text_input("Task context", value=task, key="lab_task")
        dom = st.selectbox(
            "Dominant physiological signal", STATES,
            format_func=lambda d: f"{d} — {SIGNAL_TEXT[d]}",
        )
        lab_seed = st.number_input("Seed", 0, 999, 7)
        go = st.button("Generate prompt", type="primary")
        st.caption("With the LLM offline this uses the routed template; the rubric is identical.")
    with right:
        if go:
            with st.spinner("thinking…"):
                pr = generate_inversion(
                    lab_task, dom, seed=int(lab_seed), use_llm=use_llm,
                    settings=LLMSettings(model=model, base_url=base_url),
                )
            prompt_card(pr, lab_task, simple=simple_mode)
            if not pr.checks["compliant"]:
                st.warning("This prompt fails at least one rubric check — see the badges above.")
        else:
            st.markdown("> Pick a signal type and press *Generate*.")
        st.divider()
        st.markdown("**Operator library**")
        st.dataframe(
            pd.DataFrame(
                [{"operator": k, "name": v["name"], "move": v["desc"]} for k, v in OPERATORS.items()]
            ),
            hide_index=True, use_container_width=True,
        )

# ------------------------------- about ---------------------------------------
with tab_about:
    st.subheader("What is running here")
    st.markdown(
        """
1. **Simulator** (`cognitive_companion/simulator.py`) — 5-second HR / HRV / EDA / activity
   streams with latent states *flow → load → fixation → recovery*, plus two deliberate
   confounds: relaxed dips (HR below baseline) and walking blocks (HR up, no mental block).
2. **Detector** (`detectors.py`) — a robust rolling median/MAD baseline, a signed
   multivariate Cognitive Deviation Score, a 3-minute persistence term, an activity gate,
   threshold hysteresis and a refractory cooldown.
3. **Prompt engine** (`prompts.py`, `llm.py`) — six inversion operators routed by the
   dominant physiological signal; generated by a local Ollama model (`LLM_MODEL`) or by the
   deterministic template when the model is offline.
4. **Evaluation** (`evaluation.py`) — episode-level precision / recall / F1, false alarms per
   hour, lead time, intervention burden, threshold and window sweeps.
        """
    )
    st.code(
        "streamlit run cognitive_companion/app.py\n"
        "python -m cognitive_companion.simulator\n"
        "python -m cognitive_companion.evaluation\n"
        "python -m cognitive_companion.figures",
        language="bash",
    )
    st.info(
        "All biometric data on this screen is synthetic and generated locally. "
        "No data leaves the machine; with the LLM enabled only the short text task "
        "description and the signal label are sent to the local model."
    )
