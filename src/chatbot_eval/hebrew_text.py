"""Hebrew text handling in one place: normalization, tokens, prefix stems, number words and quote checks.

Every other module takes its text rules from here, so two parts of Alloy never disagree about what
"the same word" means. The groups, each with one job:

- Canonical forms. `normalize_entity` (NFKC, niqqud and gershayim removed, case-folded, punctuation
  to spaces) is the token form used for matching and retrieval; `quote_normalized` also drops
  Markdown, bidi marks and typographic quote variants, and is the form quote provenance is checked
  in; `normalize_text` only folds case and whitespace.
- Prefix tolerance. `prefix_stems` lists the stems of a token with attached one-letter prefixes
  (ו ה ב ל כ מ ש) removed; a stem is trusted only when the other side contains it as a word of its
  own. `dedup_tokens` and `token_similarity` are the near-duplicate measure built on it.
- Word stems. `prefix_forms`, `same_stem` and `rough_stem` compare words that differ by prefixes and
  endings (נשוי ~ נשואים), for the profile-rule checks; `long_words`, `quote_words`, `digit_groups`,
  `word_set` and `tokenize` are the tokenizers.
- Number words. `find_numbers(text)` returns one `NumberMention(value, start, end)` per number in
  token order, for digits (`21`, `3.5`) and for number words: units in both genders (אחד/אחת,
  שלושה/שלוש), the two forms of two (שניים/שתיים, the construct שני/שתי), the dual time words (שנתיים,
  חודשיים, שבועיים, יומיים, שעתיים), עשר, tens, אפס, מאה, מאתיים, and compounds (אחד עשר, עשרים ושלוש,
  מאה ועשרים, שלוש מאות). A leading prefix letter (up to two) is ignored. `parse_number_word(word)`
  reads a single word; `tokenize(text)` is the tokenization the positions refer to.

Contracts: no I/O, no model, no other `chatbot_eval` import. "שנים" alone is "years", not two, so it
counts only before עשר/עשרה (שנים עשר, twelve). Ambiguous words that are also ordinary Hebrew (אחד
"one of", שני "second") are returned as numbers; callers decide how much nearby evidence they need.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass

# Hebrew attached prefixes that are frequently glued to a following word.
HEBREW_PREFIXES = ("ו", "ה", "ב", "ל", "כ", "מ", "ש")
NIQQUD = re.compile(r"[\u0591-\u05c7]")
GERSHAYIM = re.compile(r"[\"'\u05F3\u05F4\u2018\u2019\u201C\u201D`]")
_NON_WORD = re.compile(r"[^\w\u0590-\u05FF]+", re.UNICODE)
_HEBREW_START = re.compile(r"[\u05d0-\u05ea]")
_HEBREW_WORD = re.compile(r"[א-ת]+")
_WORD = re.compile(r"[^\W\d_]{3,}")
_DIGIT_GROUP = re.compile(r"\d+(?:\.\d+)?")
_PREFIX_PAIRS = ("וה", "שה", "וב", "ול", "ומ", "וכ", "כש", "מה")
_SUFFIXES = ("ים", "ות", "ית", "ה", "ת", "י", "ו")

# Formatting the model routinely drops or rewrites when it copies a quote: Markdown emphasis and
# heading markers, invisible bidi/zero-width marks, and Hebrew/typographic quote variants.
_QUOTE_FORMATTING = re.compile(r"\*\*|__|~~|`|(?:(?<=\s)|^)#{1,6}(?=\s)|[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_QUOTE_CHARACTERS = str.maketrans({
    "\u05f4": '"', "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u05f3": "'", "\u2018": "'", "\u2019": "'", "\u05be": "-",
})


def normalize_entity(surface: str) -> str:
    """Canonicalize an entity/keyphrase surface form losslessly for tolerant matching.

    The canonical form is unicode-normalized (NFKC), niqqud- and gershayim-stripped, lower-cased,
    and whitespace-collapsed. It deliberately does NOT strip Hebrew prefixes, because many base
    words legitimately begin with a prefix letter (e.g. שכר, מעטפת) and blind stripping corrupts
    them or causes false merges. Prefix tolerance is handled separately (`prefix_stems`, and
    `graph.entity_match_keys`), which only remove an attached prefix where it is safe. Returns an
    empty string when nothing meaningful remains (callers must skip empties).
    """
    text = unicodedata.normalize("NFKC", surface)
    text = NIQQUD.sub("", text)
    text = GERSHAYIM.sub("", text)
    text = text.casefold().strip()
    text = _NON_WORD.sub(" ", text).strip()
    return text


def normalize_text(text: str) -> str:
    """Case-folded text with every run of whitespace collapsed to one space."""
    return " ".join(text.split()).casefold()


def quote_normalized(text: str) -> str:
    """Normalize text for quote provenance checks without accepting reworded content."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_CHARACTERS)
    text = NIQQUD.sub("", _QUOTE_FORMATTING.sub("", text))
    return normalize_text(text)


def word_set(text: str) -> set[str]:
    """The case-folded `\\w+` runs of `text`."""
    return set(re.findall(r"\w+", text.casefold()))


def long_words(text: str) -> list[str]:
    """The words of three letters or more in `text` (as given: normalize it first when needed)."""
    return _WORD.findall(text)


def quote_words(text: str) -> list[str]:
    """The words of three letters or more in `text`, after `quote_normalized`."""
    return _WORD.findall(quote_normalized(text))


def digit_groups(text: str) -> list[str]:
    """The digit runs (`21`, `3.5`) in `text`."""
    return _DIGIT_GROUP.findall(text)


def prefix_stems(token: str) -> list[str]:
    """``token`` with one, then two, attached Hebrew prefixes removed (longest first); may be empty.

    These are only candidates: a stem is trusted when the other side of a comparison contains it as
    a word of its own, never because two different words happen to share a remainder.
    """
    if not _HEBREW_START.match(token) or len(token) < 4 or token[0] not in HEBREW_PREFIXES:
        return []
    stems = [token[1:]]
    if len(token) >= 5 and token[1] in HEBREW_PREFIXES:
        stems.append(token[2:])
    return stems


def dedup_tokens(text: str) -> set[str]:
    """Canonical tokens of ``text`` for near-duplicate comparison with :func:`token_similarity`."""
    return set(normalize_entity(text).split())


def token_similarity(first: set[str], second: set[str]) -> float:
    """Jaccard similarity of two token sets, equating a prefixed word with a bare word present in
    either set (``השכר`` equals ``שכר``) without merging words that only share a stem."""
    vocabulary = first | second

    def canonical(token: str) -> str:
        return next((stem for stem in prefix_stems(token) if stem in vocabulary), token)

    a, b = {canonical(token) for token in first}, {canonical(token) for token in second}
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def prefix_forms(word: str) -> set[str]:
    """The word and the word without one or two leading Hebrew prefix letters."""
    forms = {word}
    if len(word) >= 4 and word[0] in HEBREW_PREFIXES:
        forms.add(word[1:])
    if len(word) >= 5 and word[:2] in _PREFIX_PAIRS:
        forms.add(word[2:])
    return forms


def same_stem(first: str, second: str) -> bool:
    """Two words that agree except for prefixes and endings (נשוי ~ נשואים, ילד ~ לילדים)."""
    for a in prefix_forms(first):
        for b in prefix_forms(second):
            shared = len(os.path.commonprefix([a, b]))
            if shared >= max(3, min(len(a), len(b)) - 1):
                return True
    return False


def rough_stem(token: str) -> str:
    """A rough Hebrew stem for comparing two phrasings: prefix letters and up to two endings dropped (זכאים ~ זכאות)."""
    if not _HEBREW_WORD.fullmatch(token):
        return token
    stem = min(prefix_forms(token), key=len)
    for _ in range(2):
        for suffix in _SUFFIXES:
            if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
                stem = stem[: -len(suffix)]
                break
    return stem


# --- number words ---------------------------------------------------------------------------------

_TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")
_PREFIX_LETTERS = "".join(HEBREW_PREFIXES)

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
    return _TOKEN.findall(NIQQUD.sub("", unicodedata.normalize("NFKC", text)))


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
