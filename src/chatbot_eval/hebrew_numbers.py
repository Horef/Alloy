"""Hebrew number words: find the numbers a text states, as digits or as words, with their token positions.

`find_numbers(text)` returns one `NumberMention(value, start, end)` per number in token order, for
digits (`21`, `3.5`) and for number words: units in both genders (אחד/אחת, שלושה/שלוש), the two forms
of two (שניים/שתיים, the construct שני/שתי), the dual time words (שנתיים, חודשיים, שבועיים, יומיים,
שעתיים), עשר, tens, אפס, מאה, מאתיים, and compounds (אחד עשר, עשרים ושלוש, מאה ועשרים, שלוש מאות).
A leading prefix letter (ו ה ב כ ל מ ש, up to two) is ignored. `parse_number_word(word)` reads a single
word; `tokenize(text)` is the tokenization the positions refer to.

Contracts: no I/O and no model. "שנים" alone is "years", not two, so it counts only before עשר/עשרה
(שנים עשר, twelve). Ambiguous words that are also ordinary Hebrew (אחד "one of", שני "second") are
returned as numbers; callers decide how much nearby evidence they need. This file is small and
self-contained on purpose: it is meant to move into a shared Hebrew text module.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_NIQQUD = re.compile("[\u0591-\u05c7]")
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")
_PREFIX_LETTERS = "והבכלמש"

_UNITS = {
    "אחד": 1, "אחת": 1,
    "שניים": 2, "שתיים": 2, "שתים": 2, "שני": 2, "שתי": 2,
    "שלוש": 3, "שלושה": 3, "שלש": 3, "שלשה": 3,
    "ארבע": 4, "ארבעה": 4, "חמש": 5, "חמישה": 5, "שש": 6, "שישה": 6,
    "שבע": 7, "שבעה": 7, "שמונה": 8, "תשע": 9, "תשעה": 9,
}
_DUAL_TIME = {"שנתיים": 2, "חודשיים": 2, "שבועיים": 2, "יומיים": 2, "שעתיים": 2}
_TENS = {
    "עשרים": 20, "שלושים": 30, "ארבעים": 40, "חמישים": 50, "שישים": 60, "שבעים": 70, "שמונים": 80, "תשעים": 90,
}
_SINGLE = {**_UNITS, **_DUAL_TIME, **_TENS, "עשר": 10, "עשרה": 10, "אפס": 0, "מאה": 100, "מאתיים": 200}
_TEEN_ONLY = {"שנים": 2}  # a number only in "שנים עשר"
_TEN_WORDS = {"עשר", "עשרה"}
_HUNDREDS_WORD = "מאות"


@dataclass(frozen=True)
class NumberMention:
    value: int | float
    start: int  # index of the first token
    end: int  # index after the last token


def tokenize(text: str) -> list[str]:
    """Digit groups and letter runs of `text`, niqqud removed; the indices `NumberMention` refers to."""
    return _TOKEN.findall(_NIQQUD.sub("", unicodedata.normalize("NFKC", text)))


def _variants(token: str) -> list[str]:
    """The token, then the token without one and two leading prefix letters."""
    out = [token]
    for cut in (1, 2):
        if len(token) > cut + 1 and all(letter in _PREFIX_LETTERS for letter in token[:cut]):
            out.append(token[cut:])
    return out


def _lookup(token: str, table: dict[str, int]) -> int | None:
    return next((table[variant] for variant in _variants(token) if variant in table), None)


def _is_word(token: str) -> bool:
    return not token[0].isdigit()


def parse_number_word(word: str) -> int | None:
    """The value of a single Hebrew number word (prefix letters ignored), or None."""
    tokens = tokenize(word)
    return _lookup(tokens[0], _SINGLE) if len(tokens) == 1 and _is_word(tokens[0]) else None


def _prefixed_addend(tokens: list[str], index: int) -> tuple[int, int] | None:
    """A ו-prefixed unit or ten that follows a ten or a hundred ("ועשרים", "ושלוש"): (value, next index)."""
    if index < len(tokens) and _is_word(tokens[index]) and tokens[index][0] == "ו":
        value = _lookup(tokens[index], {**_UNITS, **_TENS})
        if value is not None:
            return value, index + 1
    return None


def _number_at(tokens: list[str], index: int) -> tuple[int | float, int] | None:
    token = tokens[index]
    if not _is_word(token):
        number = float(token)
        return (int(number) if number == int(number) and "." not in token else number), index + 1
    following = tokens[index + 1] if index + 1 < len(tokens) else ""
    unit = _lookup(token, {**_UNITS, **_TEEN_ONLY})
    if unit is not None and _lookup(following, {word: 10 for word in _TEN_WORDS}):
        return 10 + unit, index + 2
    if unit is not None and following == _HUNDREDS_WORD and token in _UNITS:
        value, nxt = unit * 100, index + 2
    elif (single := _lookup(token, _SINGLE)) is not None:
        value, nxt = single, index + 1
    else:
        return None
    if value >= 20:  # ten or hundred: a following ו-prefixed unit or ten completes it
        extra = _prefixed_addend(tokens, nxt)
        if extra is not None and (value % 100 == 0 or value % 10 == 0 and extra[0] < 10) and extra[0] < 100:
            value, nxt = value + extra[0], extra[1]
    return value, nxt


def find_numbers(text: str) -> list[NumberMention]:
    """The numbers stated in `text`, digits and number words, as non-overlapping mentions in order."""
    tokens = tokenize(text)
    found: list[NumberMention] = []
    index = 0
    while index < len(tokens):
        parsed = _number_at(tokens, index)
        if parsed is None:
            index += 1
            continue
        value, nxt = parsed
        found.append(NumberMention(value, index, nxt))
        index = nxt
    return found
