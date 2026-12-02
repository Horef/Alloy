"""Stable question identity for saved-answer imports and for matching runs across id schemes.

Premade question ids no longer depend on the row position (D33): `question_hash_id` derives one from
the normalized question text. `normalize_question_text` is that normalization (case, niqqud,
punctuation and spacing ignored). Runs made before D33 used `ROW<position>` ids (`is_legacy_row_id`);
`match_by_question` pairs such ids with the new ones by question text so `--resume` and
`--compare-with` keep working on old checkpoints and outputs.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping

_NIQQUD = re.compile("[\u0591-\u05C7]")
_WORD = re.compile(r"\w+")
_LEGACY_ROW_ID = re.compile(r"ROW\d{5,}")
HASH_ID_PREFIX = "Q-"
_HASH_LENGTH = 12


def normalize_question_text(text: str) -> str:
    """The question's words, lower-cased, without niqqud, punctuation or spacing differences."""
    folded = _NIQQUD.sub("", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(_WORD.findall(folded))


def question_hash_id(text: str) -> str:
    """A stable id from the normalized question text (the same text always gives the same id)."""
    digest = hashlib.sha256(normalize_question_text(text).encode("utf-8")).hexdigest()
    return HASH_ID_PREFIX + digest[:_HASH_LENGTH]


def is_legacy_row_id(identifier: str) -> bool:
    """Whether an id is a pre-D33 row-position id such as ``ROW00042``."""
    return bool(_LEGACY_ROW_ID.fullmatch(identifier))


def match_by_question(old: Mapping[str, str], new: Mapping[str, str]) -> dict[str, str]:
    """Pair ids of two runs by question text: ``{old id: new id}`` for every old id whose normalized
    question occurs exactly once among the old ids and exactly once among the new ids. ``old`` and ``new``
    map id -> question text; pass only the ids that have no partner by id."""
    old_keys = {identifier: normalize_question_text(text) for identifier, text in old.items()}
    new_keys = {identifier: normalize_question_text(text) for identifier, text in new.items()}
    old_counts, new_counts = Counter(old_keys.values()), Counter(new_keys.values())
    by_key = {key: identifier for identifier, key in new_keys.items() if new_counts[key] == 1}
    return {
        identifier: by_key[key] for identifier, key in old_keys.items()
        if key and old_counts[key] == 1 and key in by_key
    }
