# Formulas and Modeling Assumptions

A single reference for every formula, constant, and modeling assumption behind the
Cognitive Companion pipeline. Each section maps to a source module:

| Section | Module |
|---|---|
| [1. Notation](#1-notation) | — |
| [2. Synthetic data generation](#2-synthetic-data-generation) | `cognitive_companion/simulator.py` |
| [3. Detector](#3-detector) | `cognitive_companion/detectors.py` |
| [4. Evaluation](#4-evaluation) | `cognitive_companion/evaluation.py` |
| [5. Prompt generation](#5-prompt-generation) | `cognitive_companion/prompts.py` |
| [6. Assumption register](#6-assumption-register) | — |

> **Scope reminder.** The default dataset is synthetic (simulator output with known
> ground-truth labels). This is a research prototype, not a medical device and not a
> validated measure of anyone's psychological state.

## 1. Notation

| Symbol | Meaning |
|---|---|
| $t$ | Sample time in seconds; samples are spaced $\Delta t = 5$ s |
| $x_t$ | Any physiological channel at time $t$: $\mathrm{HR}$ (bpm), $\mathrm{HRV}$ (RMSSD, ms), $\mathrm{GSR}$ ($\mu$S), $\mathrm{activity}$ (0–100) |
| $p \in [0, 1)$ | Progress inside the current latent-state block (linear from 0 to 1) |
| $g$ | User reactivity gain |
| $\mathrm{med}_t$, $s_t$ | Trailing robust baseline center and scale of a channel |
| $z_t$ | Robust, signed deviation score of a channel |
| $D_t$ | Cognitive Demand Score (CDS) — the detector's scalar evidence at time $t$ |
| $\tau$, $\tau_{lo}$ | Trigger (high) and release (low) thresholds |

## 2. Synthetic data generation

### 2.1 Global configuration

| Constant | Value |
|---|---|
| Users / sessions per user | $10 / 4$ (40 sessions) |
| Random seed | `20261122` (identical seed ⇒ identical dataset) |
| Sampling interval | $\Delta t = 5$ s |
| Episodes per session | 2–4 cycles |
| Fixation duration | 3–7 min |
| Motion-artifact probability | $P(\text{artifact}) = 0.004$ per sample |

### 2.2 User profiles

Each simulated user draws independent profile parameters:

$$
\mathrm{base}_{HR} \sim U(60, 80)\ \text{bpm},\quad
\mathrm{base}_{HRV} \sim U(32, 58)\ \text{ms},\quad
\mathrm{base}_{GSR} \sim U(3.5, 7.5)\ \mu S
$$

$$
g \sim U(0.85, 1.25),\quad
\mathrm{drift} \sim U(0.02, 0.10)\ \text{bpm/min},\quad
sd_{HR} \sim U(4.5, 7.5)
$$

**Assumption A1.** People differ in resting physiology, reactivity, and fatigue rate;
the detector must therefore personalize (rolling baselines) rather than use population
thresholds. Note: $sd_{HR}$ is generated but not used by the HR noise model — noise
amplitude is fixed, not per-user.

### 2.3 Session schedule (latent states)

Each session is a sequence of blocks drawn from six latent states:

$$
\text{flow} \rightarrow [\text{calm}]_{0.8} \rightarrow \big(\text{flow} \rightarrow [\text{active}]_{0.45} \rightarrow \text{load} \rightarrow \text{fixation} \rightarrow \text{recovery} \rightarrow [\text{calm}]_{0.35}\big)^{2..4} \rightarrow \text{flow}
$$

Durations (minutes): flow 5–9 (opening) / 3–6 / 2.5–5 (closing), calm 2.5–5 / 2–4,
active 3–5, load 2–3, fixation 3–7, recovery 1.5–3. The schedule is trimmed or padded
into a 40–65 minute envelope. Block durations are converted to sample counts by

$$
n = \Big\lfloor \tfrac{\mathrm{total\ minutes} \times 60}{\Delta t} \Big\rceil,
$$

allocated proportionally to block durations; within each block
$\mathrm{progress} = \mathrm{linspace}(0, 1)$.

### 2.4 Ground-truth episodes

An episode is recorded for every maximal `load → fixation` run:

$$
[t_{\text{alert\_start}},\ t_{\text{end}}] = [t_{\text{load start}},\ t_{\text{fixation end}}],
\qquad
\mathrm{duration}_s = t_{\text{end}} - t_{\text{onset}}
$$

where $t_{\text{onset}}$ is the fixation start. **Assumption A2.** The vulnerability
window starts at the load ramp, before fixation itself begins: an alert raised during
the ramp is an *early* detection, not a false alarm.

### 2.5 Heart rate

$$
\mathrm{HR}_t = \mathrm{base}_{HR} + \underbrace{\mathrm{drift}\cdot m_t}_{\text{fatigue drift}} + \underbrace{e_t}_{\text{state effect}} + \underbrace{ar_t}_{\text{AR(1)}} + \varepsilon_t,
\qquad \varepsilon_t \sim N(0, 1.6^2)
$$

$$
ar_t = 0.72\, ar_{t-1} + \eta_t, \qquad \eta_t \sim N(0, 1.9^2)
$$

State effect (bpm elevation, scaled by gain $g$):

| State | $e_t$ |
|---|---|
| `load` | $g \cdot 6.0 \cdot p$ |
| `fixation` | $g \cdot (11.5 + 3.5 p)$ |
| `recovery` | $g \cdot 15.0 \cdot (1 - p)$ |
| `calm` | $-(7.0 + 2.0 p)$ |
| `active` | $g \cdot 21.0 \cdot \big(1 - (2p - 1)^2\big)$ |

Motion artifacts: with probability 0.004 per sample,
$\mathrm{HR}_t \mathrel{+}= N(24, 8^2)$; then $\mathrm{HR}_t \leftarrow \mathrm{clip}(\mathrm{HR}_t, 45, 185)$.

**Assumptions A3–A4.** (A3) Fixation raises HR ≈ 11.5–15 bpm over baseline — the same
direction as walking (up to ≈ 21 bpm), which is the central confounder the detector must
gate away. (A4) Artifacts are i.i.d. sensor glitches, statistically independent of the
`active` state: they test robustness to spurious spikes, not to real behavior.

### 2.6 HRV (RMSSD)

State factor $f_t$:

| State | $f_t$ |
|---|---|
| `load` | $1 - 0.10 p$ |
| `fixation` | $0.72 - 0.10 p$ |
| `recovery` | $1 - 0.18 (1 - p)$ |
| `calm` | $1.35$ |
| `active` | $1 - 0.20 \big(1 - (2p - 1)^2\big)$ |

$$
r_t = \mathrm{clip}\big(\mathrm{HR}_t - \mathrm{base}_{HR} - \mathrm{drift}\cdot m_t,\ -20,\ 40\big)
$$

$$
\mathrm{HRV}_t = \mathrm{base}_{HRV} \cdot f_t \cdot \big(1 - 0.010 \max(0, r_t)\big) + \nu_t,
\qquad \nu_t \sim N\big(0,\ (0.06\, \mathrm{base}_{HRV})^2\big),
\quad \mathrm{clip}[8, 120]
$$

**Assumption A5.** HR and HRV are coupled: each positive bpm of HR elevation above
baseline removes a further 1% of HRV. Fixation suppresses HRV by ≈ 28–38% — the
*dominant* signature channel in practice.

### 2.7 Electrodermal activity (GSR/EDA)

Phasic bursts occur only inside `fixation`: each fixation sample starts a burst with
probability 0.025, amplitude $U(1.2, 3.4)\ \mu S$, exponential decay:

$$
\mathrm{burst}(k) = A \cdot e^{-k/3}, \qquad k = 0, \dots, \min(12, n - \mathrm{pos}) - 1
$$

$$
\mathrm{GSR}_t = \mathrm{base}_{GSR} + 0.16 \max(0, r_t) + 0.9\,\mathbb{1}[\text{active}] + \mathrm{phasic}_t + \omega_t,
\qquad \omega_t \sim N(0, 0.12^2),
\quad \mathrm{clip}[0.5, 40]
$$

**Assumption A6.** EDA responds to arousal with sparse, decaying bursts rather than a
sustained plateau — the detector treats GSR as a corroborating, lower-weight channel.

### 2.8 Activity

| State | Base level |
|---|---|
| `flow` | 25 |
| `load` | 23 |
| `fixation` | 7 |
| `recovery` | 16 |
| `calm` | 4 |
| `active` | 66 |

$$
\mathrm{activity}_t = \mathrm{clip}\big(\mathrm{base}_{\text{state}} + N(0, 4^2),\ 0,\ 100\big)
$$

**Assumption A7.** During fixation the user is physically still (activity ≈ 7) while
physiologically stressed — the discriminating pattern against `active` (moving,
physiologically stressed). Timestamps start at 2026-11-22 09:00 plus $U(0, 300)$ minutes.

## 3. Detector

### 3.1 Configuration (A4 "full" preset)

| Parameter | Value | Meaning |
|---|---|---|
| `window_s` | 900 s (15 min) | trailing baseline window |
| `min_periods_s` | 600 s | minimum data before the baseline is valid |
| `warmup_s` | 600 s (10 min) | no decisions before this |
| `persistence_s` | 180 s (3 min) | persistence smoothing window |
| `weights` | (0.50, 0.25, 0.15, 0.10) | HR / HRV / GSR / persistence |
| `activity_max` | 40 | motion-gate threshold on the 60-s activity mean |
| `tau` | 1.0 | trigger threshold |
| `tau_lo` | 0.6 | release threshold (hysteresis) |
| `cooldown_s` | 480 s (8 min) | minimum spacing between triggers |

### 3.2 Robust rolling baseline

For each channel, over a trailing 15-min window:

$$
\mathrm{med}_t = \mathrm{rolling\ median}(x)_{t-W..t},
\qquad
\mathrm{MAD}_t = \mathrm{rolling\ median}\big(|x - \mathrm{med}|\big)_{t-W..t}
$$

$$
s_t = \max\big(1.4826 \cdot \mathrm{MAD}_t,\ \mathrm{floor}\big)
$$

The constant $1.4826 = 1 / \Phi^{-1}(0.75)$ rescales the MAD of a Gaussian sample to the
standard-deviation scale; it is **not** a $t$-quantile. Floors prevent division blow-up
when the signal is flat: HR 1.5, HRV 2.0, GSR 0.30. GSR is pre-smoothed with a 60-s
rolling median; activity uses a 60-s rolling mean. Warm-up values are back-filled.

**Assumption A8.** "Normal" is a personal, slowly adapting trailing median; the median
lags real deviations instead of absorbing them, so a 15-min episode remains visible
against its own baseline.

### 3.3 Signed robust deviations

$$
z^{\text{raw}}_t = \mathrm{clip}\!\left(\frac{x_t - \mathrm{med}_t}{s_t + \epsilon},\ -4,\ 4\right)
$$

Directional mapping (stress signature is one-sided):

$$
z_{HR} = \max(0, z^{\text{raw}}_{HR}), \qquad
z_{HRV} = \max(0, -z^{\text{raw}}_{HRV}), \qquad
z_{GSR} = \max(0, z^{\text{raw}}_{GSR})
$$

**Assumption A9.** Only HR *above* baseline, HRV *below* baseline, and GSR *above*
baseline count as evidence. Deviations in the safe direction are zero, not negative.

### 3.4 Persistence

$$
z_{\text{persist},t} = \frac{1}{K}\sum_{k=0}^{K-1} z_{HR,\,t-k},
\qquad K = \Big\lfloor \tfrac{180\ \text{s}}{\Delta t} \Big\rfloor
$$

**Assumption A10.** Real cognitive load persists for minutes; sensor noise does not.
Persistence is specifically a 3-min smoothing of the *HR* channel (not of all channels,
and not a state probability).

### 3.5 Cognitive Demand Score (CDS)

$$
\boxed{\ D_t = 0.50\, z_{HR} + 0.25\, z_{HRV} + 0.15\, z_{GSR} + 0.10\, z_{\text{persist}}\ }
$$

Two overrides, in order:

$$
D_t := 0 \quad \text{for } t < \text{warm-up (600 s)}
$$

$$
D_t := 0 \quad \text{if } \overline{\mathrm{activity}}_{60\text{s}} > 40 \quad \text{(motion gate)}
$$

**Assumptions A11–A12.** (A11) Evidence combines additively with fixed weights; HR is
the primary channel and each component is capped at 4, so no single channel can dominate
by more than its weight × 4. (A12) The motion gate *abstains* ($D = 0$ = "unusable
sample"), it does not assert "the user is fine" — walking mimics the stress signature,
so those samples are excluded rather than interpreted.

### 3.6 Triggering (hysteresis + cooldown)

Starting armed, for each sample after warm-up:

$$
\text{trigger at } t \iff D_t \ge \tau \ \wedge\ t - t_{\text{last}} \ge 480\ \text{s}
$$

After a trigger the system disarms and re-arms only when $D_t < \tau_{lo} = 0.6$.

**Assumption A13.** Hysteresis plus cooldown prevents alarm chatter when $D$ oscillates
around a single threshold, and enforces the operating cadence a wearable can afford.

**Dominant signal** at trigger time:

$$
\text{dominant} = \operatorname*{arg\,max}_{c \in \{HR, HRV, GSR\}} z_c
$$

Note this is the largest *individual* z-score, not the largest weight × z contribution.

### 3.7 Baseline methods (for comparison)

| Method | Rule |
|---|---|
| `B1_static_hr` | trigger when raw $\mathrm{HR} \ge 100$ bpm, cooldown 600 s |
| `B2_timer` | trigger every 900 s regardless of physiology |
| `A0_uni_static` | $D = |z_{HR}|$ vs. a *static* mean/σ from the session head |
| `A1_uni_robust` | $D = \max(0, z_{HR})$ with the robust rolling baseline |
| `A2_multi` | A4 without persistence / gate / hysteresis |
| `A3_multi_gate` | A2 + motion gate |
| `A4_full` | everything above |

## 4. Evaluation

### 4.1 Split

$$
\text{calibration} = \{\, \text{session } 0 \text{ of every user} \,\}, \qquad
\text{test} = \{\, \text{sessions } 1..N{-}1 \,\}
$$

**Assumption A14.** The threshold is tuned once on session 0 (the "getting acquainted"
session) and frozen; all reported metrics come from sessions the tuning never saw.

### 4.2 Episode matching

With windows $[a_i, b_i]$ (load start → fixation end) and grace $= 180$ s after each
window:

$$
\text{trigger at } x =
\begin{cases}
TP & a_i \le x \le b_i \text{ for some } i \\
FP & x \text{ outside all windows and outside all grace zones} \\
\text{ignored} & b_i < x \le b_i + 180 \text{ s (physiology decays slowly)}
\end{cases}
$$

An episode with ≥ 1 trigger is *matched*; otherwise it is a false negative. Lead time is
signed:

$$
\mathrm{lead} = t_{\text{onset}} - \min(\text{trigger times in episode})
$$

positive = the alert preceded fixation onset (early detection during the load ramp).

### 4.3 Metrics

$$
\mathrm{precision} = \frac{TP}{TP + FP},
\qquad
\mathrm{recall} = \frac{\#\,\text{matched episodes}}{\#\,\text{episodes}},
\qquad
F1 = \frac{2\, \mathrm{precision} \cdot \mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}
$$

$$
\mathrm{FPR/h} = \frac{FP}{\text{non-episode hours}},
\qquad
\text{non-episode hours} = \frac{\mathrm{total}_s - \sum_i \big[(b_i - a_i) + 180\big]}{3600}
\ \ (\text{capped at total})
$$

$$
\mathrm{lead}_s = \mathrm{median}(\mathrm{leads}),
\qquad
\mathrm{early\%} = \tfrac{\#\{\mathrm{lead} > 0\}}{\#\,\text{matched episodes}},
\qquad
\mathrm{interventions/h} = \frac{\#\,\text{triggers}}{\text{total hours}},
\qquad
\mathrm{redundancy} = \frac{TP}{\#\,\text{matched episodes}}
$$

**Assumption A15.** FPR is normalized by *non-episode* hours — the time in which a
false alarm is actually possible — not by total time, so sessions with more episodes do
not artificially deflate the false-alarm rate. Uncertainty comes from a session-level
bootstrap (1000 resamples of per-session rows; 2.5/97.5 percentiles), treating sessions
as the exchangeable unit.

### 4.4 Threshold calibration

For each adaptive method, over a grid $\tau \in \{0.6, 0.7, \dots, 4.8\}$ on the
calibration split:

1. Keep candidates with $\mathrm{FPR/h} \le 4.0$ (the alert budget: at most one false
   intervention per 15 minutes of non-episode time; if none qualify, keep all).
2. Among them take the best episode-level $F1$.
3. Parsimony rule: among all $\tau$ within $0.01$ of the best $F1$, take the **largest**
   one (fewest alerts at equal quality).

**Assumption A16.** The budget mirrors the cadence of the fixed-timer baseline (one
intervention per 15 min): any adaptive method must beat the timer *at the same nuisance
level*, not simply by alarming more often.

## 5. Prompt generation

### 5.1 Signal → operator routing

| Dominant signal | Operator pool |
|---|---|
| `hr` | reverse_goal, negate_assumption, reverse_stakeholder |
| `hrv` | reverse_timeline, invert_constraint, subtract |
| `gsr` | reverse_stakeholder, negate_assumption, reverse_goal |
| `persist` | invert_constraint, subtract, reverse_timeline |
| `timer` | all six operators |

$$
\text{operator} = \mathrm{pool}\Big[\big\lfloor \mathrm{SHA256}(\text{dominant}|\text{task}|\text{seed})_{[0:4]} \big\rfloor \bmod |\mathrm{pool}|\Big]
$$

$$
\text{template} = \mathrm{templates}\Big[\big\lfloor \mathrm{SHA256}(\text{op}|\text{task}|\text{seed})_{[4:8]} \big\rfloor \bmod |\mathrm{templates}|\Big]
$$

**Assumptions A17–A18.** (A17) The signal → operator mapping is a fixed design choice
(human-authored routing), not learned from data. (A18) Selection is a deterministic hash
of (signal, task, seed): identical inputs reproduce identical prompts. The optional
local LLM only rewrites the wording; offline, the routed template is used with the same
rubric. LLM output uses temperature 0.8 and is therefore *not* byte-reproducible.

### 5.2 Prompt quality checks

A generated prompt is scored on binary checks (all must pass for `compliant`):

| Check | Definition |
|---|---|
| `reversal` | matches the reversal-move regex |
| `concrete` (action) | matches the action-verb regex |
| `grounded` | contains at least one word from the sanitized task |
| `question` | ends with `?` |
| `platitude` | contains a banned generic-phrase string (counted as a defect) |

### 5.3 Diversity metrics

Pairwise lexical distance over a bank of $n$ prompts:

$$
J(a, b) = \frac{|W_a \cap W_b|}{|W_a \cup W_b|},
\qquad
\overline{J}_{\text{dist}} = 1 - \frac{2}{n(n-1)} \sum_{i < j} J(t_i, t_j)
$$

where $W$ is the set of lowercase word tokens (`[a-z']+`). Type diversity:

$$
\mathrm{distinct}_2 = \frac{\#\{\text{unique word bigrams}\}}{\#\{\text{word bigrams}\}}
$$

**Assumption A19.** Lexical overlap is an acceptable proxy for prompt redundancy; higher
mean Jaccard distance and higher distinct-2 indicate a more diverse prompt bank.

## 6. Assumption register

| # | Assumption | Where it matters | If violated |
|---|---|---|---|
| A1 | Users differ in baseline, reactivity, fatigue | Profiling (§2.2) | Population thresholds misfire for atypical users |
| A2 | Vulnerability spans load start → fixation end | Matching (§4.2) | Alerts during ramps would be counted as false alarms |
| A3 | Fixation raises HR ≈ 11.5–15 bpm × gain | HR model (§2.5) | Detector sensitivity to the target state changes |
| A4 | Artifacts are i.i.d., independent of behavior | Artifacts (§2.5) | Robust baselines and gating conclusions shift |
| A5 | HRV drops 28–38% in fixation; HR↔HRV coupled | HRV model (§2.6) | The dominant-signal ranking changes |
| A6 | EDA responds in sparse decaying bursts | GSR model (§2.7) | GSR weight (0.15) would need re-tuning |
| A7 | Fixation = still body + stressed physiology | Activity model (§2.8) | Motion gate could not separate walking from fixation |
| A8 | Normal = personal trailing median (15 min) | Baselines (§3.2) | Slow drift and spikes contaminate the reference |
| A9 | Stress signature is one-sided (HR↑, HRV↓, GSR↑) | Signed z (§3.3) | Opposite deviations would add noise evidence |
| A10 | Real load persists minutes; noise does not | Persistence (§3.4) | Transient spikes would trigger alerts |
| A11 | Additive evidence, fixed weights, cap 4 | CDS (§3.5) | Single-channel dominance; weights would need learning |
| A12 | Motion ⇒ sample unusable (abstain, D = 0) | Motion gate (§3.5) | Walking would be misread as fixation |
| A13 | Hysteresis + 8-min cooldown = wearable cadence | Triggering (§3.6) | Alarm chatter around τ |
| A14 | Session 0 is representative for tuning | Split (§4.1) | Test metrics would be optimistic (leakage) |
| A15 | FPR belongs to non-episode hours only | Metrics (§4.3) | FPR would be understated in episode-rich sessions |
| A16 | ≤ 4 false alerts / non-episode hour is acceptable | Calibration (§4.4) | The timer baseline comparison would be unfair |
| A17 | Signal→operator routing is hand-designed | Routing (§5.1) | Routing quality is a design choice, not a measured one |
| A18 | Hash-based selection is deterministic | Selection (§5.1) | Ablations of prompt diversity would not be reproducible |
| A19 | Lexical distance ≈ prompt redundancy | Diversity (§5.3) | Semantically different but lexically similar prompts would be under-counted |
