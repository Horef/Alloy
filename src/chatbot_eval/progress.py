"""Progress events (`ProgressEvent`) and the consumers of them: the terminal bar (`TqdmProgress`) is one, a website's callback another.

A stage run (`stages/`) installs a callback with `reporting(stage, callback)`; `track(iterable, ...)`, which the
library calls wherever it loops over work, then emits a `ProgressEvent` (stage, step, done, total, message) per item
to it. `track` outside a stage run (a test, a script) renders a bar for itself when `enabled`, as before. The
CLI passes a `TqdmProgress` (or nothing, with `--no-progress`), so the bars it shows are produced from the same
events a service consumer gets. `enabled=False` suppresses the events of that loop for every consumer. `note(step, message)` reports a coarse step that has
no loop to count.
"""
from __future__ import annotations

import contextvars
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from pydantic import BaseModel
from tqdm.auto import tqdm

T = TypeVar("T")

# Always surface elapsed time so long-running evaluations report progress even
# when the remaining-time estimate is unavailable (e.g. concurrent iterators).
_BAR_FORMAT = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [elapsed {elapsed}, eta {remaining}, {rate_fmt}]"
_BAR_FORMAT_NOTOTAL = "{desc}: {n_fmt} [elapsed {elapsed}, {rate_fmt}]"

STAGE_STEP = "stage"  # the step of the events that open and close a whole stage run


class ProgressEvent(BaseModel):
    """One step of a run: `done` of `total` items of `step` are finished (`total` is None when unknown)."""

    stage: str
    step: str
    done: int
    total: int | None = None
    message: str = ""


ProgressCallback = Callable[[ProgressEvent], None]


class TqdmProgress:
    """Draws one terminal bar per step from progress events, in the format the CLI has always used."""

    def __init__(self) -> None:
        self._bars: dict[tuple[str, str], tqdm] = {}

    def __call__(self, event: ProgressEvent) -> None:
        if event.message not in ("", "started", "finished"):
            return  # a note: coarse progress with no loop behind it, not a bar
        if event.step == STAGE_STEP:
            if event.message != "started":
                self.close()
            return
        key = (event.stage, event.step)
        bar = self._bars.get(key)
        if bar is None:
            bar = self._bars[key] = tqdm(
                total=event.total, desc=event.step, unit="item",
                bar_format=_BAR_FORMAT if event.total is not None else _BAR_FORMAT_NOTOTAL,
            )
        if event.done > bar.n:
            bar.update(event.done - bar.n)
        if event.message == "finished":
            bar.close()
            del self._bars[key]

    def close(self) -> None:
        for bar in self._bars.values():
            bar.close()
        self._bars.clear()


_current: contextvars.ContextVar[tuple[str, ProgressCallback | None] | None] = contextvars.ContextVar(
    "alloy_progress", default=None,
)


@contextmanager
def reporting(stage: str, callback: ProgressCallback | None):
    """Run a stage with ``callback`` (or none) receiving the events of every `track` loop inside it.

    Emits a `stage` event on entry (`started`) and exit (`finished`, or `failed` when the stage raised). The callback
    is installed even when it is None, so a stage run with no consumer draws nothing.
    """
    token = _current.set((stage, callback))
    emit = callback or (lambda event: None)
    emit(ProgressEvent(stage=stage, step=STAGE_STEP, done=0, total=1, message="started"))
    try:
        yield
    except BaseException:
        emit(ProgressEvent(stage=stage, step=STAGE_STEP, done=0, total=1, message="failed"))
        raise
    else:
        emit(ProgressEvent(stage=stage, step=STAGE_STEP, done=1, total=1, message="finished"))
    finally:
        _current.reset(token)


def note(step: str, message: str) -> None:
    """Report a coarse step that has no loop to count (`step` begins, `message` says what it works on), to the stage's callback."""
    context = _current.get()
    if context is not None and context[1] is not None:
        context[1](ProgressEvent(stage=context[0], step=step, done=0, total=None, message=message))


def track(iterable: Iterable[T], *, enabled: bool, description: str, total: int | None = None) -> Iterator[T]:
    """Yield the items of ``iterable`` and report progress as events (see the module docstring)."""
    if not enabled:
        yield from iterable
        return
    context = _current.get()
    if context is None:
        stage, consumer = "", TqdmProgress()
    else:
        stage, consumer = context[0], context[1]
    emit = consumer or (lambda event: None)
    done = 0
    emit(ProgressEvent(stage=stage, step=description, done=0, total=total, message="started"))
    try:
        for item in iterable:
            yield item
            done += 1
            emit(ProgressEvent(stage=stage, step=description, done=done, total=total))
    finally:
        emit(ProgressEvent(stage=stage, step=description, done=done, total=total, message="finished"))
