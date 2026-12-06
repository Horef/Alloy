"""Incremental regeneration: which questions a document change made stale, and which chunks are new.

After documents change, a full regeneration discards reviewed work. Instead, `generate --merge-into
SET --incremental` compares the corpus with the previous run:

- a question is *stale* when a source file it cites has gone, or a supporting quote no longer occurs
  in that file's current chunks; stale questions are marked ``needs_reground`` for the `reground`
  command and are otherwise kept verbatim;
- a chunk is *new* when its normalized text hash is not in the previous run's
  ``chunk_fingerprints.json``; the generator is then focused on windows made of the new chunks.

Detection is by content, not chunk id, because ids are positions and shift when a file is edited. A
shifted but unchanged chunk keeps its hash, so it is not new; an edited chunk is both new and (if it
carried a quote) a source of stale questions.

The rebuilt graph names its topics afresh, so the new questions of a theme the set already has can carry another
name than the old ones; `inherit_topic_labels` gives such a new topic the name the earlier questions use for the
files it shares with them, and reports the topics that are truly new.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .artifacts import atomic_write_text
from .documents import Chunk
from .hebrew_text import quote_normalized
from .models import ExpectedBehavior, QuestionForm, SilverQuestion

CHUNK_FINGERPRINTS_FILE = "chunk_fingerprints.json"
FINGERPRINTS_VERSION = 1
# Reviewer decisions that incremental regeneration must not overwrite.
_KEEP_STATUSES = {"rejected", "needs_reground"}


def chunk_fingerprint(chunk: Chunk) -> str:
    return hashlib.sha256(quote_normalized(chunk.text).encode("utf-8")).hexdigest()


def write_chunk_fingerprints(chunks: Iterable[Chunk], output_dir: Path) -> Path:
    """Record each chunk's text hash so a later `--incremental` run can tell which chunks are new."""
    path = output_dir / CHUNK_FINGERPRINTS_FILE
    payload = {"version": FINGERPRINTS_VERSION, "chunks": {chunk.id: chunk_fingerprint(chunk) for chunk in chunks}}
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return path


def read_chunk_fingerprints(path: Path) -> set[str]:
    """The text hashes of the previous run's chunks; fails loudly when the file is missing or unreadable."""
    if not path.is_file():
        raise ValueError(
            f"--incremental needs {path}: the {CHUNK_FINGERPRINTS_FILE} written beside the --merge-into set "
            "by the run that produced it. Regenerate once without --incremental to create it."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != FINGERPRINTS_VERSION:
        raise ValueError(f"{path} has version {payload.get('version')!r}; expected {FINGERPRINTS_VERSION}")
    return set(payload["chunks"].values())


def new_chunk_ids(chunks: Iterable[Chunk], previous: set[str]) -> list[str]:
    """Ids of the chunks whose text hash the previous run did not have, in corpus order."""
    return [chunk.id for chunk in chunks if chunk_fingerprint(chunk) not in previous]


def stale_questions(questions: Iterable[SilverQuestion], chunks: Iterable[Chunk]) -> dict[str, str]:
    """Question id to the reason its grounding no longer holds against ``chunks``.

    Only grounded questions can go stale: a question with supporting quotes is stale when a quote
    is absent from every current chunk of its source file; a question with sources but no quotes
    is stale when a cited file is gone. Boundary (abstain) questions have no claims to check and
    are never reported; see limitations.
    """
    texts: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        texts[chunk.file].append(quote_normalized(chunk.text))
    stale: dict[str, str] = {}
    for question in questions:
        file_of = {source.source_id: source.file for source in question.sources}
        reason = ""
        for quote in question.supporting_quotes:
            file = file_of.get(quote.source_id)
            if file is None:
                continue
            if file not in texts:
                reason = f"source file {file} is gone"
            elif not any(quote_normalized(quote.quote) in text for text in texts[file]):
                reason = f"a supporting quote no longer occurs in {file}"
            if reason:
                break
        if not reason and question.expected_behavior == ExpectedBehavior.ANSWER and not question.supporting_quotes:
            missing = sorted({source.file for source in question.sources if source.file not in texts})
            if missing:
                reason = f"source file {missing[0]} is gone"
        if reason:
            stale[question.id] = reason
    return stale


def mark_stale(questions: Iterable[SilverQuestion], stale: dict[str, str]) -> list[str]:
    """Set ``needs_reground`` on stale questions, noting why; returns the ids changed.

    A question a reviewer rejected, or that already needs reground, is left as it is.
    """
    changed = []
    for question in questions:
        reason = stale.get(question.id)
        if reason is None or question.review_status.lower() in _KEEP_STATUSES:
            continue
        note = f"incremental: {reason}"
        question.review_status = "needs_reground"
        question.reviewer_notes = f"{question.reviewer_notes}\n{note}".strip()
        changed.append(question.id)
    return changed


def inherit_topic_labels(existing: Iterable[SilverQuestion], new: Iterable[SilverQuestion]) -> dict:
    """Give each new topic name that no earlier question uses the name earlier questions use for its files.

    The graph of an incremental run is rebuilt, so its topic names can differ from the ones the kept questions
    carry (one theme under two names). A new topic name takes the earlier topic name that is most common among
    the earlier questions citing a file one of its questions cites; a tie, or no earlier question on those files
    (the topic is about new documents), keeps the graph's name. Broad questions of the corpus and population level
    carry a fixed general topic and take no part. Earlier broad questions do not vote. The ``new`` questions are
    changed in place; returns ``{"relabelled": {new name: earlier name}, "relabelled_questions": count,
    "new_topics": [names that stay], "ambiguous": [names with a tie]}``.
    """
    existing, new = list(existing), list(new)
    known = {question.topic for question in existing}
    files_of: dict[str, set[str]] = defaultdict(set)  # new topic name -> files its questions cite
    for question in new:
        if question.topic in known or (question.question_form == QuestionForm.BROAD and question.broad_level != "topic"):
            continue
        files_of[question.topic].update(source.file for source in question.sources)
    mapping: dict[str, str] = {}
    ambiguous: list[str] = []
    for name, files in files_of.items():
        votes = Counter(
            question.topic for question in existing
            if question.question_form != QuestionForm.BROAD and files.intersection(source.file for source in question.sources)
        )
        ranked = votes.most_common(2)
        if not ranked:
            continue
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            ambiguous.append(name)
            continue
        mapping[name] = ranked[0][0]
    relabelled = 0
    for question in new:
        if question.topic in mapping:
            question.topic = mapping[question.topic]
            relabelled += 1
    return {
        "relabelled": mapping, "relabelled_questions": relabelled,
        "new_topics": sorted(set(files_of) - set(mapping) - set(ambiguous)), "ambiguous": sorted(ambiguous),
    }
