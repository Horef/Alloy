"""A small job runner for a web backend: run any registered stage in the background and look at it later (D98).

A website cannot hold a request open for a generation that takes hours. `JobRunner.submit(stage, request)` validates
the request against the stage's request model, stores it as a *job* (a folder of two files under the runner's
directory) and returns the job id at once; a pool of worker threads, at most `settings.jobs_max_concurrent` at a time,
runs the stage with a progress callback that appends every `ProgressEvent` to the job's `events.jsonl`. `status(job_id)`
returns the state (`queued`, `running`, `done` or `failed`), the events so far (from `events_since` on, so a page can
poll cheaply), and the result or the error. `list_jobs()` lists them newest first.

Jobs are plain files, so a restart can list every earlier job, and a job that was queued or running when the process
stopped is marked `failed` ("interrupted") by the next runner on that directory: the work died with the process, and
saying so beats showing it as running forever. One runner per directory (the recovery assumes it owns the folder).
No web framework, no network: it is the library a web layer calls. A run is a thread, not a subprocess: stages
already hold no global state beyond the per-thread progress context (D93); a deployment that needs isolation or
cancellation can run `chatbot-eval` per job instead and keep this file layout.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..artifacts import atomic_write_text
from ..config import Settings
from ..progress import ProgressEvent
from .base import Stage, StageRequest

logger = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
FINISHED_STATES = (DONE, FAILED)
_JOB_ID = re.compile(r"^[0-9a-f]{12}$")


class UnknownJob(KeyError):
    """No job with this id in the runner's directory."""


class JobRecord(BaseModel):
    """What `list_jobs` returns and `job.json` holds: everything about a job except its events."""

    id: str
    stage: str
    state: str  # queued, running, done or failed
    request: dict[str, Any]  # the validated request as JSON
    submitted_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None  # the stage's result as JSON, when done
    error: str | None = None  # when failed: the message
    error_type: str | None = None  # when failed: the exception class (`ValueError` is a bad request), or `Interrupted`
    event_count: int = 0


class JobStatus(JobRecord):
    """A job with its progress events (from `events_since` on); `event_count` is the total so far."""

    events: list[ProgressEvent] = []


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobRunner:
    """Runs registered stages in a thread pool and keeps every job as files in ``directory``.

    ``settings`` are what the stages run with (None when only stages that need none are submitted); ``max_concurrent``
    defaults to ``settings.jobs_max_concurrent``; ``stages`` is the registry to submit from (default `stages.STAGES`),
    which is how a test passes fake stages.
    """

    def __init__(
        self, directory: Path, settings: Settings | None, *, max_concurrent: int | None = None,
        stages: Mapping[str, Stage] | None = None,
    ) -> None:
        if stages is None:
            from . import STAGES as registry  # imported here: the registry's package imports no job runner, but a test passes its own

            stages = registry
        limit = max_concurrent if max_concurrent is not None else (settings.jobs_max_concurrent if settings else None)
        if limit is None or limit < 1:
            raise ValueError("max_concurrent must be a positive number (or come from settings.jobs_max_concurrent)")
        self.directory, self.settings, self.stages, self.max_concurrent = Path(directory), settings, stages, limit
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._futures: dict[str, Future] = {}
        self._pool = ThreadPoolExecutor(max_workers=limit, thread_name_prefix="alloy-job")
        self._recover()

    # --- the public calls ----------------------------------------------------------------------------

    def submit(self, stage: str, request: StageRequest | Mapping[str, Any]) -> str:
        """Validate ``request`` (a request model or a dict of its fields), store a queued job and return its id.

        An unknown stage or an invalid request raises here (`ValueError`, pydantic's `ValidationError` is one) and
        creates no job: a bad form is the caller's to fix, not a failed run.
        """
        if stage not in self.stages:
            raise ValueError(f"Unknown stage {stage!r}; the stages are {', '.join(sorted(self.stages))}")
        definition = self.stages[stage]
        model = request if isinstance(request, definition.request) else definition.request.model_validate(dict(request))
        job_id = uuid.uuid4().hex[:12]
        record = JobRecord(id=job_id, stage=stage, request=model.model_dump(mode="json"), state=QUEUED, submitted_at=_now())
        self._write(record)
        (self._folder(job_id) / "events.jsonl").touch()
        with self._lock:
            self._futures[job_id] = self._pool.submit(self._run, job_id, definition, model)
        return job_id

    def status(self, job_id: str, *, events_since: int = 0) -> JobStatus:
        """The job's record and its events from the ``events_since``-th on (0: all)."""
        record = self._read(job_id)
        events = self._events(job_id)
        return JobStatus(**{**record.model_dump(), "event_count": len(events), "events": events[max(0, events_since):]})

    def list_jobs(self, *, state: str | None = None) -> list[JobRecord]:
        """Every job in the directory, newest first, without events; ``state`` keeps one state."""
        records = []
        for folder in self.directory.iterdir():
            if folder.is_dir() and _JOB_ID.match(folder.name) and (folder / "job.json").is_file():
                records.append(self._read(folder.name))
        records = [r for r in records if state is None or r.state == state]
        return sorted(records, key=lambda r: (r.submitted_at, r.id), reverse=True)

    def wait(self, job_id: str, timeout: float | None = None) -> JobStatus:
        """Block until a job of this runner has finished (done or failed), then return its status. For tests and scripts."""
        with self._lock:
            future = self._futures.get(job_id)
        if future is not None:
            future.result(timeout)
        return self.status(job_id)

    def shutdown(self, wait: bool = True) -> None:
        """Stop taking jobs; with ``wait`` let the running and queued ones finish."""
        self._pool.shutdown(wait=wait, cancel_futures=not wait)

    # --- running --------------------------------------------------------------------------------------

    def _run(self, job_id: str, definition: Stage, request: StageRequest) -> None:
        record = self._read(job_id).model_copy(update={"state": RUNNING, "started_at": _now()})
        self._write(record)
        events_path = self._folder(job_id) / "events.jsonl"

        def on_event(event: ProgressEvent) -> None:
            with self._lock, events_path.open("a", encoding="utf-8") as handle:
                handle.write(event.model_dump_json() + "\n")

        try:
            result = definition.run(request, self.settings, on_event)
            final = record.model_copy(update={"state": DONE, "result": result.model_dump(mode="json")})
        except Exception as exc:  # a failed run is the job's outcome, never the pool's problem
            logger.warning("job_failed job=%s stage=%s error_type=%s", job_id, record.stage, type(exc).__name__)
            final = record.model_copy(update={"state": FAILED, "error": str(exc), "error_type": type(exc).__name__})
        self._write(final.model_copy(update={"finished_at": _now()}))

    def _recover(self) -> None:
        """Jobs left queued or running by a process that stopped are failed: nothing is running them now."""
        for record in self.list_jobs():
            if record.state in (QUEUED, RUNNING):
                self._write(record.model_copy(update={
                    "state": FAILED, "finished_at": _now(), "error_type": "Interrupted",
                    "error": "The service stopped before the job finished; submit it again.",
                }))

    # --- files ------------------------------------------------------------------------------------------

    def _folder(self, job_id: str) -> Path:
        if not _JOB_ID.match(job_id):
            raise UnknownJob(job_id)
        return self.directory / job_id

    def _write(self, record: JobRecord) -> None:
        atomic_write_text(self._folder(record.id) / "job.json", record.model_dump_json(indent=2) + "\n")

    def _read(self, job_id: str) -> JobRecord:
        path = self._folder(job_id) / "job.json"
        if not path.is_file():
            raise UnknownJob(job_id)
        return JobRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def _events(self, job_id: str) -> list[ProgressEvent]:
        path = self._folder(job_id) / "events.jsonl"
        if not path.is_file():
            return []
        events = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(ProgressEvent.model_validate(json.loads(line)))
            except ValueError:  # a line being written as we read
                break
        return events
