"""Run artifacts: atomic writes, resumable JSONL journals, and run manifests.

- `atomic_write_text` writes a same-directory temporary file, fsyncs it and renames it into place.
- `EvaluationCheckpoint` journals judged records with a per-question input fingerprint and a run
  signature; loading refuses entries from other inputs or another evaluation contract. A premade
  row's fingerprint ignores its position in the file (`source_row`), and a checkpoint written with
  row-position ids (`ROW00042`, before D33) is matched to the current rows by question text.
- `StructuredCallCheckpoint` journals structured model calls and replays them in order, so
  `generate --resume` continues where an interrupted run stopped.
- `RunManifest` (a context manager) writes `run_manifest.json` (`report_manifest.json` for
  `report`): settings without API keys, parameters, input hashes, git commit and dirty flag,
  versions, timing and status.

A torn final journal line is repaired; any other invalid line is an error.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from importlib.metadata import version, PackageNotFoundError
import os
import platform
import subprocess
import tempfile
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .config import Settings
from .models import ChatbotResult, EvaluationRecord, SilverQuestion
from .question_ids import is_legacy_row_id, normalize_question_text


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_hash(value: Any) -> str:
    """SHA-256 of the canonical JSON of ``value`` (sorted keys, no spaces, UTF-8): the one key hash of the package."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_inventory(paths: list[Path]) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for supplied in paths:
        resolved = supplied.resolve()
        files = [resolved] if resolved.is_file() else sorted(path for path in resolved.rglob("*") if path.is_file())
        for path in files:
            inventory.append({
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            })
    return inventory


# Metadata of a premade row that does not make it another row: where in which file it was read from.
IGNORED_ROW_METADATA = frozenset({"source_row", "source_file", "source_sheet"})
LEGACY_IGNORED_ROW_METADATA = frozenset({"source_row"})


def evaluation_fingerprint(
    question: SilverQuestion,
    result: ChatbotResult | None = None,
    *,
    contract: dict[str, Any] | None = None,
    ignored_metadata: frozenset[str] = IGNORED_ROW_METADATA,
) -> str:
    """The input identity of one evaluated row; ``ignored_metadata=LEGACY_IGNORED_ROW_METADATA`` gives the form that
    checkpoints written before D122 stored (with the file name), which `EvaluationCheckpoint` still accepts."""
    value: dict[str, Any] = {"question": question.model_dump(mode="json")}
    if result is not None:
        premade = result.model_dump(mode="json")
        # The row's position moves when rows are added above it, and a re-exported file gets another name or sheet;
        # neither is part of the row's identity (D33, D122).
        premade["metadata"] = {key: item for key, item in premade["metadata"].items() if key not in ignored_metadata}
        value["premade_result"] = premade
    if contract is not None:
        value["evaluation_contract"] = contract
    return json_hash(value)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name and Path(temporary_name).exists():
            Path(temporary_name).unlink()


def _journal_items(path: Path):
    """Repair only an undecodable final unterminated JSON line."""
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines(keepends=True)
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == len(lines) and not line.endswith("\n"):
                atomic_write_text(path, "".join(lines[:index - 1]))
                logging.getLogger(__name__).warning("Repaired torn checkpoint tail: %s", path)
                return
            raise ValueError(f"Invalid checkpoint JSON at line {index}: {exc}") from exc
        yield index, item


def _append_journal(path: Path, item: dict[str, Any]) -> None:
    # A valid final JSON object need not have had a newline before this append.
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell():
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.write(b"\n")
        handle.write((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def _row_identity(question: SilverQuestion, result: ChatbotResult | None) -> str:
    """What makes a premade row the same row under another id: everything about the question except its
    id, parent link and topic, and the chatbot's answer and context."""
    value: dict[str, Any] = {"question": {
        key: item for key, item in question.model_dump(mode="json").items()
        if key not in {"id", "parent_question_id", "topic"}
    }}
    if result is not None:
        value["answer"], value["retrieved_context"] = result.answer, result.retrieved_context
    return json_hash(value)


class EvaluationCheckpoint:
    def __init__(
        self, path: Path, fingerprints: dict[str, str], *, resume: bool, run_signature: str = "",
        rows: dict[str, tuple[SilverQuestion, ChatbotResult | None]] | None = None, rejudge_changed: bool = False,
        legacy_fingerprints: dict[str, str] | None = None,
    ):
        """``rows`` (current id -> question and premade answer) lets `load` recognise records saved with
        row-position ids (``ROW00042``): they are re-attached to the current row with the same
        question text, answer and fields, and to no other. With ``rejudge_changed`` a record whose row changed
        (a reviewed question, a relabelled abstention) is left out of `load` and listed in ``changed`` so it is
        judged again, instead of failing the whole resume (D122); a changed evaluation contract still fails."""
        self.path = path
        self.fingerprints = fingerprints
        self.run_signature = run_signature
        self._rows = rows or {}
        self.rejudge_changed = rejudge_changed
        self.legacy_fingerprints = legacy_fingerprints or {}
        self.changed: list[str] = []
        self._write_lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not resume:
            atomic_write_text(self.path, "")

    def load(self) -> dict[str, EvaluationRecord]:
        if not self.path.exists():
            return {}
        completed: dict[str, EvaluationRecord] = {}
        for line_number, item in _journal_items(self.path):
            try:
                record = EvaluationRecord.model_validate(item["record"])
                fingerprint = item["input_fingerprint"]
                saved_signature = item.get("run_signature", "")
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"Invalid checkpoint entry at line {line_number}: {exc}") from exc
            identifier = record.question.id
            legacy = None if identifier in self.fingerprints else self._legacy_row(record)
            if identifier not in self.fingerprints and legacy is None:
                raise ValueError(f"Checkpoint contains question {identifier!r}, which is not in the current input")
            if saved_signature != self.run_signature:
                raise ValueError(
                    "Checkpoint evaluation contract mismatch; the model, prompt, endpoint, or relevant settings changed"
                )
            if legacy is None and fingerprint not in {self.fingerprints[identifier], self.legacy_fingerprints.get(identifier)}:
                if self.rejudge_changed:
                    self.changed.append(identifier)
                    completed.pop(identifier, None)
                    continue
                raise ValueError(
                    f"Checkpoint input mismatch for question {identifier!r}; start a new run, or pass --rejudge-changed "
                    "to judge the changed rows again"
                )
            if legacy is not None:
                identifier = self._rebind(record, legacy)
            completed[identifier] = record
        return completed

    def _legacy_row(self, record: EvaluationRecord) -> str | None:
        """The current id of the row a ``ROWnnnnn`` record was judged for, or None."""
        if not is_legacy_row_id(record.question.id):
            return None
        text = normalize_question_text(record.question.question)
        candidates = [
            identifier for identifier, (question, _) in self._rows.items() if normalize_question_text(question.question) == text
        ]
        if len(candidates) != 1:
            return None
        question, result = self._rows[candidates[0]]
        return candidates[0] if _row_identity(question, result) == _row_identity(record.question, record.result) else None

    def _rebind(self, record: EvaluationRecord, identifier: str) -> str:
        question, result = self._rows[identifier]
        record.question.id = record.result.question_id = identifier
        record.question.parent_question_id = question.parent_question_id
        if result is not None:
            record.result.metadata.update(result.metadata)
        return identifier

    def append(self, record: EvaluationRecord) -> None:
        item = {
            "input_fingerprint": self.fingerprints[record.question.id],
            "run_signature": self.run_signature,
            "record": record.model_dump(mode="json"),
            "saved_at": _now(),
        }
        with self._write_lock:
            _append_journal(self.path, item)


class StructuredCallCheckpoint:
    """Replay successful structured LLM calls to resume deterministic multi-stage workflows."""

    def __init__(self, path: Path, llm, *, signature: str, resume: bool):
        self.path, self.llm, self.signature = path, llm, signature
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._responses: dict[str, list[dict[str, Any]]] = {}
        self._occurrences: dict[str, int] = {}
        self._lock = threading.Lock()
        if resume:
            self._load()
        else:
            atomic_write_text(path, "")

    def _load(self) -> None:
        if not self.path.exists():
            return
        for index, item in _journal_items(self.path):
            try:
                if item["signature"] != self.signature:
                    raise ValueError("generation checkpoint contract mismatch")
                if not isinstance(item["call_key"], str) or not isinstance(item["response"], dict):
                    raise ValueError("call_key must be a string and response must be an object")
                self._responses.setdefault(item["call_key"], []).append(item["response"])
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid generation checkpoint entry at line {index}: {exc}") from exc

    def generate(self, prompt: str, schema, model: str):
        call_key = json_hash({
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "schema": schema.model_json_schema(),
            "model": model,
        })
        with self._lock:
            occurrence = self._occurrences.get(call_key, 0)
            self._occurrences[call_key] = occurrence + 1
            cached = self._responses.get(call_key, [])
            if occurrence < len(cached):
                return schema.model_validate(cached[occurrence])
        response = self.llm.generate(prompt, schema, model)
        item = {
            "signature": self.signature,
            "call_key": call_key,
            "response": response.model_dump(mode="json"),
            "saved_at": _now(),
        }
        with self._lock:
            _append_journal(self.path, item)
            self._responses.setdefault(call_key, []).append(item["response"])
        return response


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> bool | None:
    try:
        return bool(subprocess.run(
            ["git", "status", "--porcelain"], check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _implementation_hash() -> str:
    package_root = Path(__file__).resolve().parent
    values = [
        {"file": path.name, "sha256": file_sha256(path)}
        for path in sorted(package_root.glob("*.py"))
    ]
    return json_hash(values)


def _dependency_versions() -> dict[str, str]:
    installed = {}
    for package in ("google-genai", "boto3", "httpx", "requests", "pydantic"):
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            pass
    return installed


class RunManifest:
    def __init__(
        self,
        output_dir: Path,
        *,
        command: str,
        settings: Settings,
        inputs: list[Path],
        parameters: dict[str, Any],
    ):
        safe_settings = asdict(settings)
        safe_settings.pop("api_key", None)
        safe_settings.pop("apigee_api_key", None)
        safe_settings.pop("openai_api_key", None)
        self.path = output_dir / ("report_manifest.json" if command == "report" else "run_manifest.json")
        self.data: dict[str, Any] = {
            "schema_version": 1,
            "run_id": str(uuid.uuid4()),
            "dependency_versions": _dependency_versions(),
            "module_version": __version__,
            "command": command,
            "status": "running",
            "started_at": _now(),
            "finished_at": None,
            "git_commit": _git_commit(),
            "git_worktree_dirty": _git_dirty(),
            "implementation_sha256": _implementation_hash(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "settings": safe_settings,
            "parameters": parameters,
            "inputs": input_inventory(inputs),
            "results": {},
        }

    def __enter__(self) -> "RunManifest":
        atomic_write_text(self.path, json.dumps(self.data, ensure_ascii=False, indent=2))
        return self

    def complete(self, **results: Any) -> None:
        self.data["status"] = "completed"
        self.data["results"] = results

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.data["finished_at"] = _now()
        if exc is not None:
            self.data["status"] = "failed"
            self.data["error"] = {"type": type(exc).__name__, "message": "Run failed; inspect local logs for diagnostic context"}
        atomic_write_text(self.path, json.dumps(self.data, ensure_ascii=False, indent=2))
        return False
