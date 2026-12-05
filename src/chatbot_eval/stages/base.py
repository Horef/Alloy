"""What every stage is made of: a typed request, a JSON-serialisable result, and the `Stage` record the registry lists.

A stage is a function `run(request, settings, progress=None) -> result`. The request and the result are pydantic
models with plain fields (paths, numbers, texts, lists), so a caller that is not the CLI (a web service, a script)
can build one from a form, validate it, run it and store or display the result with `model_dump(mode="json")`. Neither
knows argparse. `Stage` describes one of them to a frontend: its name (the CLI command), what it does, the two JSON
schemas, and whether it can call a model.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ..config import Settings
from ..progress import ProgressCallback


class StageRequest(BaseModel):
    """The inputs of one stage run. Unknown fields are an error, so a misspelt option is never ignored."""

    model_config = ConfigDict(extra="forbid")

    # Where a relative `cache.directory` of the settings is resolved: the config file's folder (the CLI passes it).
    config_dir: Path | None = None


class CachedRequest(StageRequest):
    """A request of a stage that reads or writes the workflow cache (the four cache options of the CLI)."""

    cache_dir: Path | None = None
    refresh_cache: bool = False
    no_cache: bool = False
    keep_stale_cache: bool = False


class StageResult(BaseModel):
    """What a stage run produced; every field is JSON-serialisable."""


StageRun = Callable[[StageRequest, Settings | None, ProgressCallback | None], StageResult]


@dataclass(frozen=True)
class Stage:
    """One entry of the registry (`stages.STAGES`): enough for a frontend to render a form and show the outcome."""

    name: str  # the CLI command's name
    summary: str
    request: type[StageRequest]
    result: type[StageResult]
    run: StageRun
    calls_model: bool  # whether a run can make model calls (and so needs an API key)
    calls_model_when: str = ""  # when only some runs do, which ones (for example "backend = gemini")
    needs_settings: bool = True  # False for the offline schema stages: `settings` may be None

    def describe(self) -> dict:
        """The stage as JSON: name, summary, model-call flag and the request and result JSON schemas."""
        return {
            "name": self.name, "summary": self.summary, "calls_model": self.calls_model,
            "calls_model_when": self.calls_model_when, "needs_settings": self.needs_settings,
            "request_schema": self.request.model_json_schema(), "result_schema": self.result.model_json_schema(),
        }
