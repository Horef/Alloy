"""Setup shared by the command modules: the command record and the progress consumer.

`Command` is the dispatch-table entry `cli.main` looks up by subcommand name. The model stack, caches and graph
bundle the commands share live in `stages.common` and are re-exported here for the commands that still read
parsed arguments directly.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

from ..config import Settings
from ..progress import ProgressCallback, TqdmProgress
from ..stages.common import (  # noqa: F401  (re-exported for the command modules)
    build_graph_bundle, make_analysis_cache, make_call_cache, make_embedder, make_workflow_cache, open_llm,
)


def never(args: argparse.Namespace) -> bool:
    return False


def always(args: argparse.Namespace) -> bool:
    return True


@dataclass(frozen=True)
class Command:
    """One subcommand: `run(args, settings)` returns the exit code.

    `needs_settings` is False for commands that run before any config is read (`profile-check`,
    `personas`; `run` then gets `settings=None`). `requires_api_key(args)` is False for commands that
    never call a model, so a missing key does not stop them.
    """

    run: Callable[[argparse.Namespace, Settings | None], int]
    needs_settings: bool = True
    requires_api_key: Callable[[argparse.Namespace], bool] = always


def progress_on(args: argparse.Namespace, settings: Settings) -> bool:
    return settings.progress_enabled and not args.no_progress


def cli_progress(args: argparse.Namespace, settings: Settings | None) -> ProgressCallback | None:
    """The terminal bars (`TqdmProgress`) unless progress is off in the config or by `--no-progress`."""
    enabled = (settings is None or settings.progress_enabled) and not args.no_progress
    return TqdmProgress() if enabled else None


def request_from_args(request_class, args: argparse.Namespace, **fields):
    """A stage request from parsed arguments: each request field takes the argument of the same name, ``fields`` win.

    `config_dir` (where a relative cache directory is resolved) is the folder of the config file.
    """
    values = {name: getattr(args, name) for name in request_class.model_fields if hasattr(args, name)}
    if "config_dir" in request_class.model_fields and getattr(args, "config", None) is not None:
        values["config_dir"] = args.config.resolve().parent
    return request_class(**{**values, **fields})
