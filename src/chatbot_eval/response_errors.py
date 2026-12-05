"""Shared helpers for answer errors: placeholder answers, bounded retry delays and the retry loop."""
from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

T = TypeVar("T")


def placeholder_error(answer: str, placeholder_answers: tuple[str, ...]) -> str:
    """Return a categorized error when ``answer`` is one of the chatbot's known non-answer placeholders (`wording.placeholder_answers`)."""
    normalized = " ".join(answer.split())
    if any(normalized == " ".join(placeholder.split()) for placeholder in placeholder_answers):
        return "answer_generation_failed: RAG retrieval succeeded but answer generation returned a placeholder"
    return ""


def bounded_retry_delay(retry_after, attempt: int, base_seconds: float, cap: float) -> float:
    """Bound server-directed and exponential retry waits; invalid hints use fallback."""
    import math
    import random
    from datetime import datetime, timezone
    from email.utils import parsedate_to_datetime

    if retry_after is not None:
        try:
            seconds = float(retry_after)
        except (TypeError, ValueError):
            try:
                date = parsedate_to_datetime(retry_after)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                seconds = (date - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                seconds = float("nan")
        if math.isfinite(seconds) and seconds >= 0:
            return min(cap, seconds)
    base = min(cap, base_seconds * (2 ** min(attempt, 100)))
    return min(cap, base + random.uniform(0, base * 0.25))


def call_with_retries(
    call: Callable[[], T], *, model: str, max_retries: int, is_retryable: Callable[[Exception], bool],
    delay_for: Callable[[Exception, int], float], deadline_seconds: float, log: logging.Logger, event: str,
) -> T:
    """Run ``call`` at most ``max_retries + 1`` times, sleeping ``delay_for(error, attempt)`` between attempts.

    Only retryable errors are retried, and not past ``deadline_seconds`` (0 = no deadline). Logs
    ``<event>_call_retry`` per retry and ``<event>_call_failed`` once, then raises the last error; the model
    layers share this loop and differ only in ``event`` (``gemini``, ``llm``) and their error rules.
    """
    started = time.perf_counter()
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return call()
        except Exception as exc:
            last_error = exc
            retryable = is_retryable(exc)
            delay = delay_for(exc, attempt)
            within_deadline = not deadline_seconds or time.perf_counter() - started + delay <= deadline_seconds
            if attempt < max_retries and retryable and within_deadline:
                log.warning(
                    "%s_call_retry model=%s attempt=%d max_attempts=%d error_type=%s",
                    event, model, attempt + 1, max_retries + 1, type(exc).__name__,
                )
                time.sleep(delay)
            else:
                log.error(
                    "%s_call_failed model=%s attempts=%d retryable=%s deadline_reached=%s "
                    "elapsed_seconds=%.3f error_type=%s",
                    event, model, attempt + 1, retryable, not within_deadline, time.perf_counter() - started,
                    type(exc).__name__,
                )
                break
    assert last_error is not None
    raise last_error
