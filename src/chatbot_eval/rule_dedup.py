"""The same rule found in several chunks or files: similarity of consequences, the merge rules and `consolidate_duplicates` (D52, D56, D62, D77, D84).

The tuned similarity bars are constants here today; D90 moves them to config.
"""
from __future__ import annotations

import logging
import re


from .hebrew_text import (
    dedup_tokens,
    quote_normalized,
    rough_stem,
    token_similarity,
)
from .profiles import ProfileSchema

from .rules import AnyOf, ORDERED_OPERATORS, ProfileRule, RulePredicate, RuleQuote, derived_field, field_kind, parse_number

logger = logging.getLogger(__name__)


SAME_CONSEQUENCE = 0.6
SAME_QUOTE_CONSEQUENCE = 0.3  # a lower bar when two chunks quote the same sentence
SAME_OUTCOME = 0.35  # consequence plus the closing band's `otherwise`, when both copies state one
SAME_OUTCOME_FLOOR = 0.25  # the consequences alone must still share this much, so a shared closing band never merges two rights
SAME_BAND_OUTCOME = 0.2  # a numeric band's consequence plus `otherwise`, when one copy only omits the other's details
SAME_BAND_FLOOR = 0.12  # the consequences alone must still share this much
SAME_BAND_TABLE = 0.15  # the same bar when the two files already share a merged band of this table (D77)
SAME_FILE_QUOTE_SIMILARITY = 0.3  # numeric band restated in another chunk of one file under a shared quote (D77)
SAME_FILE_SIMILARITY = 0.4  # the same, with no shared quote: it then also needs SAME_FILE_NUMBERS shared numbers
SAME_FILE_NUMBERS = 2
def consequence_similarity(first: str, second: str, *, nested_numbers: bool = False) -> float:
    """Jaccard similarity of the stemmed tokens of two consequences; 0 when they state different numbers.

    With `nested_numbers`, one text may state numbers the other leaves out (the same table row written
    in less detail), but numbers both state must still be the same set's subset.
    """
    a, b = dedup_tokens(first), dedup_tokens(second)
    digits_a, digits_b = ({t for t in tokens if any(c.isdigit() for c in t)} for tokens in (a, b))
    if digits_a != digits_b and not (nested_numbers and (digits_a <= digits_b or digits_b <= digits_a)):
        return 0.0
    return max(token_similarity(a, b), token_similarity({rough_stem(t) for t in a}, {rough_stem(t) for t in b}))


def _canonical_number(value: str) -> str:
    number = parse_number(value)
    if number is None:
        return value
    return str(int(number)) if number == int(number) else str(number)


def normalized_conditions(
    schema: ProfileSchema, when: list[RulePredicate], any_of: list[AnyOf] = (),
) -> frozenset[tuple[str, str, tuple[str, ...]]]:
    """The conditions as a set of (field, operator, values), so equal conditions written differently compare equal.

    One alternative of `in`/`not_in` is `eq`/`ne`, values are sorted and numbers written one way, and
    an integer bound on a derived field (always whole: completed years, months, days) has one form:
    `lt 31` is `lte 30`, `gt 24` is `gte 25`. Repeated predicates count once. Each `any_of` group is one
    entry `("any_of", "", <its normalized predicates, sorted>)`, so the order of alternatives does not matter.
    """
    out = set()
    for group in any_of:
        members = sorted(
            f"{key}|{op}|{','.join(values)}"
            for key, op, values in normalized_conditions(schema, group.predicates)
        )
        out.add(("any_of", "", tuple(members)))
    for predicate in when:
        key, op = predicate.key.strip(), predicate.op
        values = sorted({value.strip() for value in predicate.values})
        kind, _ = field_kind(schema, key)
        if kind == "number":
            values = sorted({_canonical_number(value) for value in values})
        if op in {"in", "not_in"} and len(values) == 1:
            op = "eq" if op == "in" else "ne"
        if derived_field(schema, key) is not None and op in {"lt", "gt"} and len(values) == 1:
            number = parse_number(values[0])
            if number is not None and number == int(number):
                op, values = ("lte", [str(int(number) - 1)]) if op == "lt" else ("gte", [str(int(number) + 1)])
        out.add((key, op, tuple(values)))
    return frozenset(out)


def _quotes_overlap(first: str, second: str) -> bool:
    a, b = quote_normalized(first), quote_normalized(second)
    return bool(a and b) and (a in b or b in a)


def _is_band(schema: ProfileSchema, rule: ProfileRule) -> bool:
    """Whether the rule's conditions include an ordered bound on a number or date: a band of a table."""
    return any(
        predicate.op in ORDERED_OPERATORS and field_kind(schema, predicate.key.strip())[0] in {"number", "date"}
        for predicate in rule.when
    ) and not rule.any_of


def _contained(part: str, whole: str) -> float:
    """The share of the stemmed tokens of `part` that `whole` also has."""
    mine = {rough_stem(token) for token in dedup_tokens(part)}
    return len(mine & {rough_stem(token) for token in dedup_tokens(whole)}) / len(mine) if mine else 0.0


SAME_SPLIT = 0.8  # each consequence is at least this contained in the other's `otherwise`


def _two_sides_of_one_split(rule: ProfileRule, other: ProfileRule) -> bool:
    """Whether the two are the two sides of one rule, not two copies of it (D77).

    "Under 40: the new model; otherwise the current rules" and "40 or more: the current rules; otherwise the
    new model" have the same `when` once the age is unexpressed, and their consequences are alike, but each one's
    consequence is the other's `otherwise`. The check wants both consequences to sit inside the other copy's
    `otherwise` (at least `SAME_SPLIT`) and closer to it than to the other copy's consequence, so a short
    consequence that merely repeats its own `otherwise` ("entitled" / "not entitled") is not mistaken for it.
    """
    if not (rule.otherwise.strip() and other.otherwise.strip()):
        return False
    pairs = ((rule.consequence, other.otherwise, other.consequence), (other.consequence, rule.otherwise, rule.consequence))
    return all(
        _contained(consequence, closing) >= SAME_SPLIT and _contained(consequence, closing) > _contained(consequence, same)
        for consequence, closing, same in pairs
    )


def _numbers(text: str) -> set[str]:
    """The numbers written in digits ("1,000" is 1000, "1.75" one number), for counting what two texts state alike."""
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)))


def _band_keys(schema: ProfileSchema, rule: ProfileRule) -> set[str]:
    """The ordered keys (number, derived, date) of the rule's band bounds."""
    return {
        predicate.key.strip() for predicate in rule.when
        if predicate.op in ORDERED_OPERATORS and field_kind(schema, predicate.key.strip())[0] in {"number", "date"}
    }


def _band_tables(schema: ProfileSchema, rules: list[ProfileRule]) -> set[tuple[frozenset[str], str]]:
    """(the two files, an ordered key) for every numeric band already merged across files: one table seen in both."""
    tables = set()
    for rule in rules:
        if not _is_band(schema, rule):
            continue
        for source in rule.other_sources:
            other_file = source.split("#", 1)[0]
            if other_file != rule.file:
                tables |= {(frozenset({rule.file, other_file}), key) for key in _band_keys(schema, rule)}
    return tables


CONDITION_STATED = 0.25  # a condition counts as stated by a passage when this share of its stemmed tokens occur in it (D84)


def _passage(rule: ProfileRule) -> str:
    """Everything a rule says about its right: consequence, `otherwise` and every quote it was found in."""
    return " ".join([rule.consequence, rule.otherwise, rule.quote, *(item.quote for item in rule.other_quotes)])


def _other_population(rule: ProfileRule, other: ProfileRule) -> bool:
    """Whether two copies from different files are written for different populations (D84).

    An unexpressed condition is one the profile cannot decide: the right holds only for people it names. When
    one copy has such a condition and the other copy has none, and the other copy's passage does not state the
    condition either (fewer than `CONDITION_STATED` of its tokens occur in it), the first is written for a
    narrower population: a file for commanders and a file for every serviceman give "the same" refund in the
    same words. Folding them gives one rule with the narrower condition and the other copy's questions vanish.
    A condition the other passage does state in its own words (a detail of the right itself, such as the kind
    of training) is the same population described at another length, so the copies still merge. Two copies that
    both have unexpressed conditions are not compared: the merged rule is skipped either way. Inside one file
    the passage is addressed to one audience, so a chunk that lacks a condition another chunk lists most likely
    did not see it: those copies merge too, and the union is kept.
    """
    if other.file == rule.file or bool(rule.unexpressed_conditions) == bool(other.unexpressed_conditions):
        return False
    narrow, wide = (rule, other) if rule.unexpressed_conditions else (other, rule)
    passage = _passage(wide)
    return any(_contained(condition, passage) < CONDITION_STATED for condition in narrow.unexpressed_conditions)


def same_rule(
    schema: ProfileSchema, rules: list[ProfileRule], rule: ProfileRule,
    tables: set[tuple[frozenset[str], str]] = frozenset(),
) -> ProfileRule | None:
    """The accepted rule `rule` repeats: equal normalized conditions and the same outcome, from any chunk.

    The outcome is the same when the consequences are equal or similar (`SAME_CONSEQUENCE`), or, for
    a copy from another chunk quoting the same sentence (overlapping chunks), when they are at least
    `SAME_QUOTE_CONSEQUENCE` similar: one sentence can state several rights, so a shared quote alone
    never merges. Two copies that both state what holds outside the band (`otherwise`) also merge when
    their consequences plus those texts are `SAME_OUTCOME` similar, if the consequences alone are at
    least `SAME_OUTCOME_FLOOR`: two documents that give the same table row in other words describe the
    band above it in matching words too (D56). For a numeric band (an ordered bound in `when`) the same
    table row quoted from another file (two rights in one file under one band stay apart) may state details the first copy leaves out (times, amounts), so
    numbers need only nest, and consequence plus `otherwise` need only be `SAME_BAND_OUTCOME` similar,
    with the consequences alone at least `SAME_BAND_FLOOR` (D62). When the two files already share a merged
    band on the same key (`tables`, D77) the table is one and the bar is `SAME_BAND_TABLE`. A numeric band
    restated in another chunk of the SAME file (a chunk lists each right once, so a second copy under the same
    conditions is a restatement or another right) merges only when the numbers nest and the facts agree: the
    quotes overlap and the consequences are `SAME_FILE_QUOTE_SIMILARITY` similar with a shared number, or
    they share `SAME_FILE_NUMBERS` numbers and are `SAME_FILE_SIMILARITY` similar (D77). The most similar
    candidate wins; a tie goes to the first. Two copies that are the two sides of one split, each one's consequence
    being the other's `otherwise`, are never merged (`_two_sides_of_one_split`, D77), nor are two copies from
    different files of which only one has unexpressed conditions (`_other_population`, D84).
    """
    when = normalized_conditions(schema, rule.when, rule.any_of)
    best, best_score = None, 0.0
    for other in rules:
        if normalized_conditions(schema, other.when, other.any_of) != when or _other_population(rule, other):
            continue
        if quote_normalized(other.consequence) == quote_normalized(rule.consequence):
            return other
        if _two_sides_of_one_split(rule, other):
            continue
        score = consequence_similarity(rule.consequence, other.consequence)
        enough = score >= SAME_CONSEQUENCE or (
            score >= SAME_QUOTE_CONSEQUENCE and other.source_id != rule.source_id
            and _quotes_overlap(rule.quote, other.quote)
        )
        if not enough and score >= SAME_OUTCOME_FLOOR and rule.otherwise.strip() and other.otherwise.strip():
            joint = consequence_similarity(f"{rule.consequence} {rule.otherwise}", f"{other.consequence} {other.otherwise}")
            enough, score = joint >= SAME_OUTCOME, max(score, joint)
        if not enough and other.file != rule.file and _is_band(schema, rule) and rule.otherwise.strip() and other.otherwise.strip():
            plain = consequence_similarity(rule.consequence, other.consequence, nested_numbers=True)
            joint = consequence_similarity(
                f"{rule.consequence} {rule.otherwise}", f"{other.consequence} {other.otherwise}", nested_numbers=True)
            corroborated = any((frozenset({rule.file, other.file}), key) in tables for key in _band_keys(schema, rule))
            enough = plain >= SAME_BAND_FLOOR and joint >= (SAME_BAND_TABLE if corroborated else SAME_BAND_OUTCOME)
            score = max(score, joint)
        if not enough and other.file == rule.file and other.source_id != rule.source_id and _is_band(schema, rule):
            plain = consequence_similarity(rule.consequence, other.consequence, nested_numbers=True)
            shared = len(_numbers(rule.consequence) & _numbers(other.consequence))
            enough = (
                plain >= SAME_FILE_QUOTE_SIMILARITY and shared >= 1 and _quotes_overlap(rule.quote, other.quote)
            ) or (plain >= SAME_FILE_SIMILARITY and shared >= SAME_FILE_NUMBERS)
            score = max(score, plain)
        if enough and score > best_score:
            best, best_score = other, score
    return best


def _decided(rule: ProfileRule) -> bool:
    """Whether the rule's evidence settled what holds outside its conditions (`exclusive` or an `otherwise` text)."""
    return rule.exclusive or bool(rule.otherwise.strip())


def merge_duplicate(first: ProfileRule, rule: ProfileRule) -> None:
    """Fold `rule`, a repeat of `first`, into it: the other passage and quote are kept and the copy that decided
    exclusivity supplies `exclusive`, `otherwise` and `otherwise_reason` (one copy often sees only the band
    it is about, the other the sentence that closes the list)."""
    if rule.source_id != first.source_id and rule.source_id not in first.other_sources:
        first.other_sources.append(rule.source_id)
    known = {quote_normalized(first.quote), *(quote_normalized(item.quote) for item in first.other_quotes)}
    if quote_normalized(rule.quote) not in known:
        first.other_quotes.append(RuleQuote(source_id=rule.source_id, quote=rule.quote))
    first.unexpressed_conditions += [
        text for text in rule.unexpressed_conditions if text not in first.unexpressed_conditions
    ]
    if _decided(rule) and not _decided(first):
        first.exclusive, first.otherwise, first.otherwise_reason = rule.exclusive, rule.otherwise, rule.otherwise_reason
    elif _decided(rule) and not first.otherwise.strip():
        first.otherwise = rule.otherwise
    elif not _decided(first) and not first.otherwise_reason.strip():
        first.otherwise_reason = rule.otherwise_reason


def consolidate_duplicates(schema: ProfileSchema, rules: list[ProfileRule]) -> int:
    """Merge duplicates that only became recognisable after later merges; returns how many were folded in (D77).

    `same_rule` judges a rule once, when it arrives. A copy that arrived without an `otherwise`, and gained one
    when a later passage of its own file was folded into it (D52), was never compared with the band it repeats in
    another file. This pass repeats the comparison over the finished list, in list order, until nothing merges,
    and gives it the tables the first pass found (`_band_tables`). The earlier rule always survives, so the
    result depends on the order of the list only, as the first pass does.
    """
    folded = 0
    changed = True
    while changed:
        changed = False
        tables = _band_tables(schema, rules)
        for index in range(1, len(rules)):
            first = same_rule(schema, rules[:index], rules[index], tables)
            if first is not None:
                merge_duplicate(first, rules.pop(index))
                folded += 1
                changed = True
                break
    return folded
