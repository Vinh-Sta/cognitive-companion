"""Local LLM access through an Ollama-compatible HTTP endpoint.

Configuration (environment variables, read at call time so the Streamlit
sidebar / shell can change them without a reinstall):

    LLM_MODEL       default "llama3.2"
    OLLAMA_BASE_URL default "http://localhost:11434"
    LLM_TIMEOUT     default 20 (seconds)

Nothing leaves the machine: the model is local, the prompt is local, and the
biometric features that condition the prompt never include raw sensor traces.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .prompts import (
    PromptResult,
    build_llm_instruction,
    check_prompt,
    choose_operator,
    sanitize_task,
    template_prompt,
)

_CACHE: dict[str, tuple[float, object]] = {}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMSettings:
    model: str = "llama3.2"
    base_url: str = "http://localhost:11434"
    timeout: float = 20.0

    @classmethod
    def from_env(cls) -> "LLMSettings":
        return cls(
            model=os.environ.get("LLM_MODEL", "llama3.2"),
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            timeout=float(os.environ.get("LLM_TIMEOUT", "20")),
        )


def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_models(settings: LLMSettings | None = None) -> list[str]:
    settings = settings or LLMSettings.from_env()
    key = f"tags:{settings.base_url}"
    now = time.time()
    if key in _CACHE and now - _CACHE[key][0] < 30:
        return _CACHE[key][1]  # type: ignore[return-value]
    try:
        data = _get(f"{settings.base_url}/api/tags", timeout=min(2.0, settings.timeout))
        models = [m.get("name", "") for m in data.get("models", [])]
        _CACHE[key] = (now, models)
        return models
    except Exception as exc:  # noqa: BLE001 - offline is a normal state
        _CACHE[key] = (now, [])
        raise LLMError(f"cannot reach {settings.base_url}: {exc}") from exc


def is_available(settings: LLMSettings | None = None) -> tuple[bool, str]:
    settings = settings or LLMSettings.from_env()
    try:
        models = list_models(settings)
    except LLMError as exc:
        return False, str(exc)
    if not models:
        return False, "model server reachable but no model installed"
    base = settings.model.split(":")[0]
    names = [m.split(":")[0] for m in models]
    if base not in names:
        return False, (
            f"model '{settings.model}' not found; set LLM_MODEL to one of: "
            + ", ".join(models[:8])
        )
    return True, f"{settings.model} (of {len(models)} installed)"


def _clean(text: str) -> str:
    t = text.strip().strip("\"'`").strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def generate_raw(instruction: str, settings: LLMSettings | None = None) -> tuple[str, float]:
    settings = settings or LLMSettings.from_env()
    payload = {
        "model": settings.model,
        "prompt": instruction,
        "stream": False,
        "options": {"temperature": 0.8, "top_p": 0.9, "num_predict": 90},
    }
    t0 = time.perf_counter()
    try:
        data = _post(f"{settings.base_url}/api/generate", payload, settings.timeout)
    except urllib.error.URLError as exc:
        raise LLMError(f"generate failed: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"generate failed: {exc}") from exc
    latency = (time.perf_counter() - t0) * 1000.0
    text = _clean(str(data.get("response", "")))
    if not text:
        raise LLMError("empty response")
    return text, latency


def generate_inversion(
    task: str,
    dominant: str,
    seed: int = 0,
    use_llm: bool = True,
    settings: LLMSettings | None = None,
) -> PromptResult:
    """Generate one inversion prompt, falling back to the template offline."""
    settings = settings or LLMSettings.from_env()
    task = sanitize_task(task)
    operator = choose_operator(dominant, task, seed)

    if use_llm:
        instruction = build_llm_instruction(task, dominant, operator)
        try:
            text, latency = generate_raw(instruction, settings)
            if len(text.split()) < 4:
                raise LLMError("response too short")
            return PromptResult(
                text=text,
                source="llm",
                operator=operator,
                dominant=dominant,
                latency_ms=latency,
                checks=check_prompt(text, task),
            )
        except LLMError:
            fallback = template_prompt(task, dominant, seed)
            fallback.source = "template_fallback"
            return fallback

    return template_prompt(task, dominant, seed)
