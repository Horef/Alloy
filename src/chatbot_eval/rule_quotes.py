"""Whether a rule's quote states its conditions: predicate validity (`predicate_errors`) and `predicate_stated`, the check that the quote itself names each field, value, number or date the predicate uses (D56, D60, D71); `document_context` and `section_headings` give the file name and the quote's section headings, which may name a population instead (D108, D117).
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import PurePath


from .hebrew_text import (
    NEGATIONS,
    NumberMention,
    digit_groups,
    find_durations,
    find_numbers,
    long_words,
    plural_forms,
    prefix_forms,
    quote_normalized,
    quote_words,
    same_stem,
    tokenize,
)
from .profiles import DerivedField, ProfileField, ProfileSchema

from .rules import ALLOWED_OPERATORS, AS_OF, FALSE_VALUE, ORDERED_OPERATORS, RulePredicate, TRUE_VALUE, derived_field, field_kind, is_at_least_one, parse_iso, parse_number

logger = logging.getLogger(__name__)


def predicate_errors(schema: ProfileSchema, predicate: RulePredicate) -> tuple[str | None, bool]:
    """(rejection reason or None, unlisted): `unlisted` is true when an open enum value is not in the schema's list."""
    key = predicate.key.strip()
    if derived_field(schema, key) is None:
        item = schema.field(key)
        if item is None:
            return "unknown_key", False
        if item.use == "identifier_only" or item.sensitivity == "identifier":
            return "identifier_field", False
        if item.use != "condition" or item.type in {"text", "id"}:
            return "field_not_condition", False
    kind, item = field_kind(schema, key)
    if kind is None:
        return "field_not_condition", False
    if predicate.op not in ALLOWED_OPERATORS[kind]:
        return "invalid_operator", False
    values = [value.strip() for value in predicate.values]
    if not values or any(not value for value in values):
        return "invalid_value", False
    if predicate.op not in {"in", "not_in"} and len(values) != 1:
        return "invalid_value", False
    unlisted = False
    for value in values:
        if kind == "enum":
            if value not in item.values:
                if not item.open_values:
                    return "value_outside_domain", False
                unlisted = True
        elif kind == "bool":
            if value not in {TRUE_VALUE, FALSE_VALUE}:
                return "invalid_value", False
        elif kind == "number":
            if parse_number(value) is None:
                return "invalid_value", False
        elif value != AS_OF and parse_iso(value) is None:
            return "invalid_value", False
    return None, unlisted


def _words_in(term: str, words: set[str], *, every: bool = True) -> bool:
    """Whether the words of `term` (three letters or more) match words of the text by stem."""
    mine = quote_words(term)
    hits = [any(same_stem(word, other) for other in words) for word in mine]
    return bool(hits) and (all(hits) if every else any(hits))


def _distinctive_label_words(schema: ProfileSchema, item: ProfileField | DerivedField) -> str:
    """The label's words that no unrelated field's label uses ("תאריך", "ימים" are shared; "בודד" is not).

    The fields computed from one source (a date and the days left until it) describe one concept and
    share their words; they do not count against each other (D70). The relation is the derived field's
    `source`, never a name.
    """
    source = item.source if isinstance(item, DerivedField) else item.key
    related = {source, *(other.key for other in schema.derived if other.source == source)}
    labels = [other.label for other in [*schema.fields, *schema.derived] if other.key == item.key or other.key not in related]
    counts = Counter(word for other in labels for word in set(quote_words(other)))
    own = quote_words(item.label)
    return " ".join(word for word in own if counts[word] <= 1) or item.label


_NEAR_TOKENS = 3  # a 0 or 1 threshold must be this close to a word of the field


def _exact_form(token: str, word: str) -> bool:
    """Whether the token is the word or its regular plural, apart from prefix letters (חיילים is חייל's, not חיילת's)."""
    return bool(prefix_forms(token) & {form for plural in plural_forms(word) for form in prefix_forms(plural)})


def _value_words(item: ProfileField, values: list[str]) -> dict[str, list[str]]:
    """Every value the field can take, with the words that name it: the value and its aliases."""
    names = dict.fromkeys([*item.values, *values])
    return {name: [name, *item.aliases.get(name, [])] for name in names}


def _value_named(value: str, named: dict[str, list[str]], words: set[str]) -> bool:
    """Whether the text names `value` by one of its words, ignoring words that two values share a stem on.

    A word whose stem fits the words of several values (חייל/חיילת, one for each gender) names a value
    only when it is exactly one of that value's words or that word's regular plural of its own gender
    (חיילים for חייל, חיילות for חיילת, D71); any other form names none of them.
    """
    def token_names(token: str, word: str, owner: str) -> bool:
        if not same_stem(word, token):
            return False
        sharing = {
            other for other, other_words in named.items()
            if any(same_stem(candidate, token) for form in other_words for candidate in quote_words(form))
        }
        return len(sharing - {owner}) == 0 or _exact_form(token, word)

    def form_named(form: str) -> bool:
        parts = quote_words(form)
        return bool(parts) and all(any(token_names(token, part, value) for token in words) for part in parts)

    return any(form_named(form) for form in named.get(value, [value]))


def _number_is_stated(
    candidate: float, mentions: list[NumberMention], tokens: list[str], label_positions: list[int],
) -> bool:
    """A number the text gives: a threshold of 2 or more anywhere, 0 or 1 only beside a word of the field."""
    hits = [mention for mention in mentions if mention.value == candidate]
    if abs(candidate) >= 2:
        return bool(hits)
    if any(
        mention.start - position <= _NEAR_TOKENS and position - (mention.end - 1) <= _NEAR_TOKENS
        for mention in hits for position in label_positions
    ):
        return True
    return candidate == 0 and any(
        prefix_forms(token) & NEGATIONS and any(abs(index - position) <= _NEAR_TOKENS for position in label_positions)
        for index, token in enumerate(tokens)
    )


_UNIT_OF = {"years_since": "year", "months_since": "month", "days_since": "day", "days_until": "day"}
_EXACT_RATIO = {("year", "month"): 12, ("week", "day"): 7}
_DAYS_LOW = {"day": 1, "week": 7, "month": 28, "year": 365}
_DAYS_HIGH = {"day": 1, "week": 7, "month": 31, "year": 366}


def _converted(value: float, source: str, target: str) -> tuple[float, float]:
    """The range `value` of one unit of time covers in another: 3 years is 36 months, 2 months 56 to 62 days."""
    if source == target:
        return value, value
    if (ratio := _EXACT_RATIO.get((source, target))) is not None:
        return value * ratio, value * ratio
    if (ratio := _EXACT_RATIO.get((target, source))) is not None:
        return value / ratio, value / ratio
    return value * _DAYS_LOW[source] / _DAYS_HIGH[target], value * _DAYS_HIGH[source] / _DAYS_LOW[target]


def _in_field_unit(
    derived: DerivedField | None, text: str, label_positions: list[int], wanted: set[float],
) -> list[NumberMention]:
    """The durations of `text` that need converting, as mentions of the derived field's own unit (D71).

    "3 שנים" states 36 for a field of months, and so do "שנה" (beside a word of the field: "ותק של שנה") and
    the sum "שנה וארבעה חודשים" states 16. The unit of the field is its derivation (`months_since`); a plain number field
    has none, so nothing is converted. Only values in `wanted` (the thresholds the predicate could be worded with)
    are produced; a number already in the field's unit is found by the ordinary check.
    """
    target = _UNIT_OF.get(derived.derivation) if derived is not None else None
    out = []
    for duration in find_durations(text) if target else []:
        if duration.kind == "plain" and duration.unit == target:
            continue
        if duration.kind == "bare" and not any(
            abs(duration.start - position) <= _NEAR_TOKENS for position in label_positions
        ):
            continue  # a bare "שנה" counts as one year only beside a word of the field
        low, high = _converted(duration.value, duration.unit, target)
        out.extend(NumberMention(value, duration.start, duration.end) for value in wanted if low <= value <= high)
    return out


_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")


def section_headings(text: str, quote: str) -> list[str]:
    """The markdown headings of the section a quote sits in: the nearest heading above it and the ones that enclose it (D117).

    `text` is the chunk, `quote` a verbatim part of it. A heading that is part of the quote counts too. Without a
    quote that can be located, every heading of the chunk.
    """
    start = quote_normalized(text).find(quote_normalized(quote)) if quote.strip() else -1
    stack: list[tuple[int, str]] = []
    seen: list[str] = []
    for line in text.splitlines():
        if start >= 0 and len(quote_normalized(" ".join(seen))) > start:
            break
        if heading := _HEADING.match(line):
            level = len(heading.group(1))
            stack = [(other, words) for other, words in stack if other < level] + [(level, heading.group(2))]
        seen.append(line)
    return [words for _, words in stack]


def document_context(file: str, text: str = "", quote: str = "") -> str:
    """The words a document names its population in besides the quote: its file name ("a-b_c.md" is "a b c", D108) and the headings of the quote's section (D117)."""
    name = re.sub(r"[-_\s]+", " ", PurePath(file).stem).strip()
    return " ".join([name, *section_headings(text, quote)]).strip()


def predicate_stated(
    schema: ProfileSchema, predicate: RulePredicate, quote: str, *, alternative: bool = False, context: str = "",
) -> bool:
    """Whether the (already valid) predicate's condition is named in `quote`, or in `context` for a population (D108).

    `context` is the text a document names its population in besides the quote (`document_context`: the file name,
    which no quote can contain). It counts only for a predicate that can name a population: an enum value, a
    yes/no flag, or a date compared with `as_of` (a certificate still valid); never for a number or a calendar
    date, which the quote itself must give.
    """
    if _stated(schema, predicate, quote, alternative):
        return True
    kind, _ = field_kind(schema, predicate.key.strip())
    population = kind in {"enum", "bool"} or (kind == "date" and AS_OF in [v.strip() for v in predicate.values])
    return bool(context) and population and _stated(schema, predicate, f"{quote} {context}", alternative)


def _stated(schema: ProfileSchema, predicate: RulePredicate, quote: str, alternative: bool) -> bool:
    """Whether the (already valid) predicate's condition is named in `quote`, by cheap textual signs.

    Words are compared by stem, so Hebrew prefixes and plural endings do not matter. Enum
    predicates need a listed value, one of its schema `aliases` or the label's distinctive words; a
    word that two values share a stem on (חייל/חיילת) names a value only as its exact word.
    Booleans need the label's distinctive words or a `label_aliases` word. Number and derived
    predicates need the number, as digits or as a Hebrew number word (שנתיים, שש, עשרים ושלוש; an
    ordered operator also accepts its neighbour: "מעל 24" may be `gte 25`). A 0 or 1 ("is a parent",
    "certificate still valid") also needs it within a few words of a word of the field, and 0 may
    be a negation there ("אין לו ילדים"); a field word alone states no number. Date predicates
    need the year, or, when compared with `as_of` ("a certificate still valid"), a word of the field
    like an enum's. A derived field of months, years or days also takes a time given in another unit
    ("3 שנים" for 36 months; D71). A count field whose schema lists `positive_aliases` ("הורה" for a
    number of children) takes any of them for "at least 1". The check is a floor, not a proof: it catches a quote that never mentions the
    condition, and wrongly rejects a condition the quote words with a synonym the schema does not
    list (add it to `aliases`). An `alternative` (a predicate of an `any_of` group, D73) is one claim of its
    own, so an enum alternative needs the field's label words or EVERY listed value named in the quote: one
    named value of an `in` list does not state the others (a partner's relation as a proxy for a disability).
    """
    text = quote_normalized(quote)
    words = set(long_words(text))
    key = predicate.key.strip()
    derived = derived_field(schema, key)
    item = schema.field(key)
    kind, _ = field_kind(schema, key)
    values = [value.strip() for value in predicate.values]
    named = item or derived
    label = _distinctive_label_words(schema, named)
    label_forms = [label, *named.label_aliases]
    if kind == "number":
        tokens = tokenize(text)
        mentions = find_numbers(text)
        label_words = [word for form in label_forms for word in quote_words(form)]
        label_positions = [
            index for index, token in enumerate(tokens)
            if len(token) >= 3 and any(same_stem(token, word) for word in label_words)
        ]
        for value in values:
            number = parse_number(value)
            near = (number - 1, number, number + 1) if predicate.op in ORDERED_OPERATORS else (number,)
            reachable = [*mentions, *_in_field_unit(derived, text, label_positions, set(near))]
            if any(_number_is_stated(candidate, reachable, tokens, label_positions) for candidate in near):
                return True
            if item is not None and is_at_least_one(predicate.op, number) and any(
                _words_in(form, words) for form in item.positive_aliases
            ):
                return True
        return False
    if kind == "date" and AS_OF not in values:
        return any(value[:4] in set(digit_groups(text)) for value in values)
    if any(_words_in(form, words) for form in label_forms):
        return True
    if kind != "enum":
        return False
    words_by_value = _value_words(item, values)
    named = [_value_named(value, words_by_value, words) for value in values]
    return all(named) if alternative else any(named)
