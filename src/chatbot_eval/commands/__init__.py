"""Command modules of the `chatbot-eval` CLI, one per command group, and the dispatch table.

`COMMANDS` maps every subcommand name `cli.build_parser` defines to its `common.Command`; `cli.main`
parses, loads settings and calls `COMMANDS[args.command].run(args, settings)`. Modules: `generate`
(generate, plan, generate-prompt, revary, reground, add-broad), `evaluate` (evaluate, evaluate-file,
report), `review` (review-export, review-merge), `calibration` (calibration-export, calibration-merge),
`personal` (profile-check, personas,
generate-personal) and `convert` (convert-pdf, add-documents); `common` holds the setup they share. Only `cli.py`
imports this package.
"""
from __future__ import annotations

from . import calibration, convert, evaluate, generate, personal, review
from .common import Command

COMMANDS: dict[str, Command] = {}
for _module in (generate, evaluate, review, calibration, personal, convert):
    for _name, _command in _module.COMMANDS.items():
        assert _name not in COMMANDS, f"command {_name} is defined twice"
        COMMANDS[_name] = _command
