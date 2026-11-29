"""Reverse-Thinking prompt engine.

The creativity idea of Part I -- *transformational* creativity through
lateral inversion (De Bono) -- is operationalised here as a small library of
six inversion operators.  Which operator is used is conditioned on *which
physiological channel* drove the deviation, so the intervention is not a
generic "take a break" but a targeted perturbation of the user's current
concept space.

Two generation paths share the same interface:

  template  deterministic, offline, always available (used when no local LLM)
  llm       a locally hosted instruction model (Ollama, default llama3.2)

Both are scored by the same automatic rubric so they can be compared.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

OPERATORS: dict[str, dict] = {
    "negate_assumption": {
        "name": "Negate the assumption",
        "desc": "find an unexamined assumption and argue its opposite",
        "templates": [
            "Name the assumption hidden inside {task} that you never tested, then argue the exact opposite. What would have to be true?",
            "Assume the opposite of what {task} takes for granted. Which new option appears?",
        ],
    },
    "reverse_goal": {
        "name": "Reverse the goal",
        "desc": "design the failure, then invert it",
        "templates": [
            "Describe how you would make {task} fail as fast as possible. Which single cause would you remove first?",
            "If the goal of {task} were the exact opposite, what would your first move be?",
        ],
    },
    "invert_constraint": {
        "name": "Invert the constraint",
        "desc": "make the constraint mandatory instead of annoying",
        "templates": [
            "Treat the main constraint in {task} as mandatory, not annoying. What does it make obvious that you were avoiding?",
            "What if the limitation in {task} were the whole point? Which solution only works because of it?",
        ],
    },
    "reverse_timeline": {
        "name": "Reverse the timeline",
        "desc": "start from the finished state and walk backwards",
        "templates": [
            "Start at the finished version of {task} and walk backwards to its last line. Which step made it inevitable?",
            "Imagine {task} is already done. What was the one step you cannot skip?",
        ],
    },
    "reverse_stakeholder": {
        "name": "Reverse the stakeholder",
        "desc": "solve it for someone who rejects it",
        "templates": [
            "Redo {task} for someone who dislikes it. What is the smallest change that wins them over?",
            "Describe {task} to a person who thinks the idea is pointless. Which sentence changes their mind?",
        ],
    },
    "subtract": {
        "name": "Subtract instead of add",
        "desc": "remove one element and see what becomes possible",
        "templates": [
            "Remove one element from {task} instead of adding anything. Which removal makes the rest work better?",
            "Delete the least important part of {task}. What does the remaining problem look like?",
        ],
    },
}

ROUTING: dict[str, tuple[str, ...]] = {
    "hr": ("reverse_goal", "negate_assumption", "reverse_stakeholder"),
    "hrv": ("reverse_timeline", "invert_constraint", "subtract"),
    "gsr": ("reverse_stakeholder", "negate_assumption", "reverse_goal"),
    "persist": ("invert_constraint", "subtract", "reverse_timeline"),
    "timer": tuple(OPERATORS),
}

SIGNAL_TEXT = {
    "hr": "sustained cardiovascular arousal",
    "hrv": "parasympathetic withdrawal (HRV below your baseline)",
    "gsr": "electrodermal tension bursts",
    "persist": "a plateau of sustained cognitive load",
    "timer": "a scheduled reflection point",
}

STOP = {
    "the", "a", "an", "of", "for", "in", "on", "to", "and", "or", "my",
    "your", "this", "that", "with", "about", "into", "from", "is", "are",
}

PLATITUDES = (
    "take a break", "relax", "stay positive", "you got this", "breathe",
    "calm down", "just focus", "believe in yourself",
)

REVERSAL_RE = re.compile(
    r"(opposite|reverse|invert|\bfail\w*|backwards?|instead|remove|negate|"
    r"dislike\w*|\bassum\w*|constraint|subtract|delete|pointless|reject\w*|"
    r"\bimagine\b|already done|least important|only works because|wins? them over)",
    re.I,
)
ACTION_RE = re.compile(
    r"\b(write|list|name|say|describe|sketch|circle|argue|remove|answer|redo|"
    r"treat|start|pick|design|delete|imagine|what)\b",
    re.I,
)


@dataclass
class PromptResult:
    text: str
    source: str          # "llm" | "template" | "fixed" | "generic"
    operator: str
    dominant: str
    latency_ms: float
    checks: dict

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "operator": self.operator,
            "dominant": self.dominant,
            "latency_ms": round(self.latency_ms, 1),
            **self.checks,
        }


def sanitize_task(task: str | None) -> str:
    if not task:
        return "the task in front of you"
    t = re.sub(r"\s+", " ", str(task)).strip().strip(" .\"'")
    t = t[:90]
    return t or "the task in front of you"


def _task_words(task: str) -> set[str]:
    return {
        w.lower()
        for w in re.findall(r"[A-Za-z][A-Za-z\-]+", task)
        if len(w) > 3 and w.lower() not in STOP
    }


def choose_operator(dominant: str, task: str, seed: int = 0) -> str:
    pool = ROUTING.get(dominant, tuple(OPERATORS))
    h = hashlib.sha256(f"{dominant}|{task}|{seed}".encode()).digest()
    return pool[int.from_bytes(h[:4], "big") % len(pool)]


def build_llm_instruction(task: str, dominant: str, operator: str) -> str:
    op = OPERATORS[operator]
    return (
        "You are a wrist-worn cognitive coach. The user is stuck.\n"
        f"Detected physiological pattern: {SIGNAL_TEXT.get(dominant, 'cognitive deviation')}.\n"
        f"Current task: \"{task}\".\n"
        f"Write ONE reverse-thinking prompt of at most 35 words using the "
        f"operator \"{op['name']}\" ({op['desc']}).\n"
        "Rules: no advice, no encouragement, no mention of breaks or breathing; "
        "refer to the task concretely; end with a question; output only the prompt."
    )


def template_prompt(task: str, dominant: str, seed: int = 0) -> PromptResult:
    task = sanitize_task(task)
    op = choose_operator(dominant, task, seed)
    templates = OPERATORS[op]["templates"]
    h = hashlib.sha256(f"{op}|{task}|{seed}".encode()).digest()
    text = templates[int.from_bytes(h[4:8], "big") % len(templates)].format(task=task)
    return PromptResult(
        text=text,
        source="template",
        operator=op,
        dominant=dominant,
        latency_ms=0.0,
        checks=check_prompt(text, task),
    )


def generic_inversion_prompt(task: str, seed: int = 0) -> PromptResult:
    """Naive reverse-thinking baseline: inverted, but not grounded or routed."""
    text = "Try looking at it from the exact opposite angle. What if the opposite were true?"
    return PromptResult(
        text=text,
        source="generic",
        operator="generic",
        dominant="none",
        latency_ms=0.0,
        checks=check_prompt(text, sanitize_task(task)),
    )


def fixed_reminder_prompt(task: str = "", seed: int = 0) -> PromptResult:
    """The passive-tracker baseline: a generic break reminder."""
    text = "Time for a short break. Stretch, breathe, and come back to it."
    return PromptResult(
        text=text,
        source="fixed",
        operator="none",
        dominant="none",
        latency_ms=0.0,
        checks=check_prompt(text, sanitize_task(task)),
    )


def check_prompt(text: str, task: str) -> dict:
    words = text.split()
    tset = _task_words(task)
    low = text.lower()
    grounded = any(w in low for w in tset) if tset else False
    checks = {
        "reversal": bool(REVERSAL_RE.search(text)),
        "concrete": bool(ACTION_RE.search(text)),
        "question": text.strip().endswith("?"),
        "grounded": grounded,
    }
    compliant = all(checks.values())
    return {
        **checks,
        "compliant": compliant,
        "words": len(words),
        "platitude": any(p in low for p in PLATITUDES),
    }


def _distinct_n(texts: list[str], n: int = 2) -> float:
    grams = []
    for t in texts:
        w = re.findall(r"[a-z']+", t.lower())
        grams.extend(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return len(set(grams)) / len(grams) if grams else 0.0


def _jaccard(a: str, b: str) -> float:
    A = set(re.findall(r"[a-z']+", a.lower()))
    B = set(re.findall(r"[a-z']+", b.lower()))
    return len(A & B) / len(A | B) if (A | B) else 0.0


def summarize_prompts(results: list[PromptResult]) -> dict:
    texts = [r.text for r in results]
    n = len(texts)
    if n == 0:
        return {}
    pairs = [
        _jaccard(texts[i], texts[j])
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return {
        "n": n,
        "compliance_rate": round(sum(r.checks["compliant"] for r in results) / n, 3),
        "reversal_rate": round(sum(r.checks["reversal"] for r in results) / n, 3),
        "grounding_rate": round(sum(r.checks["grounded"] for r in results) / n, 3),
        "question_rate": round(sum(r.checks["question"] for r in results) / n, 3),
        "platitude_rate": round(sum(r.checks["platitude"] for r in results) / n, 3),
        "mean_words": round(sum(r.checks["words"] for r in results) / n, 1),
        "distinct_2": round(_distinct_n(texts, 2), 3),
        "jaccard_distance": round(1.0 - sum(pairs) / len(pairs), 3) if pairs else 0.0,
        "latency_ms": round(sum(r.latency_ms for r in results) / n, 1),
        "fallback_share": round(
            sum(r.source == "template_fallback" for r in results) / n, 3
        ),
    }


TASKS = [
    "the discussion section of my thesis",
    "a failing parser unit test",
    "the database schema for a booking app",
    "slides for the midterm demo",
    "a 600-line Streamlit app that needs refactoring",
    "an email declining a meeting",
    "a dynamic programming problem I cannot solve",
    "a two-week sprint plan for three people",
    "a literature review on wearable sensing",
    "the hyperparameters of my random-forest baseline",
]

STATES = ("hr", "hrv", "gsr", "persist")
