"""Deciding a rule against a profile (`evaluate_rule`, `evaluate_predicate`, `evaluate_any_of`) and the edges, gaps and near values between rules that personas must avoid (D63, D70-D75).
"""
from __future__ import annotations

import datetime as dt
import logging
from typing import Any


from .profiles import ProfileSchema, derive, no_record, profile_value

from .rules import AS_OF, AnyOf, ORDERED_OPERATORS, ProfileRule, RulePredicate, TRUE_VALUE, derived_field, field_kind, parse_iso, parse_number

logger = logging.getLogger(__name__)


def _compare(op: str, actual: Any, expected: Any) -> bool:
    return {
        "eq": actual == expected, "ne": actual != expected,
        "lt": actual < expected, "lte": actual <= expected,
        "gt": actual > expected, "gte": actual >= expected,
    }[op]


def evaluate_predicate(
    schema: ProfileSchema, predicate: RulePredicate, profile: dict, derived: dict[str, int | None],
    as_of: dt.date | None = None,
) -> bool | None:
    """Whether `profile` satisfies one predicate; None when the field is absent or unreadable.

    A date compared with `as_of` needs the pinned date; without it the predicate is undecided.
    A field whose absence means "no such record" (`absent_means = "none"`, D66) is decided: every
    predicate on it fails except `ne` and `not_in`, which hold."""
    key = predicate.key.strip()
    if no_record(schema, key, profile):
        return predicate.op in {"ne", "not_in"}
    kind, item = field_kind(schema, key)
    values = [value.strip() for value in predicate.values]
    if kind == "number":
        actual = derived.get(key) if derived_field(schema, key) is not None else profile_value(profile, key)
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return None
        return _compare(predicate.op, actual, parse_number(values[0]))
    actual = profile_value(profile, key)
    if actual is None:
        return None
    if kind == "enum":
        text = str(actual).strip()
        if predicate.op in {"in", "not_in"}:
            return (text in values) == (predicate.op == "in")
        return _compare(predicate.op, text, values[0])
    if kind == "bool":
        if not isinstance(actual, bool):
            return None
        return _compare(predicate.op, actual, values[0] == TRUE_VALUE)
    if kind == "date":
        try:
            day = dt.datetime.strptime(str(actual).strip(), item.date_format).date()
        except ValueError:
            return None
        threshold = as_of if values[0] == AS_OF else parse_iso(values[0])
        return None if threshold is None else _compare(predicate.op, day, threshold)
    return None


def evaluate_predicates(
    schema: ProfileSchema, predicates: list[RulePredicate], profile: dict, as_of: dt.date,
) -> bool | None:
    """True when every predicate holds, False when any fails, None when none fails but a field is missing."""
    derived = derive(schema, profile, as_of)
    results = [evaluate_predicate(schema, predicate, profile, derived, as_of) for predicate in predicates]
    if any(result is False for result in results):
        return False
    return None if any(result is None for result in results) else True


def all_predicates(rule: ProfileRule) -> list[RulePredicate]:
    """Every predicate the rule reads: those of `when` and of each `any_of` group."""
    return [*rule.when, *(predicate for group in rule.any_of for predicate in group.predicates)]


def evaluate_any_of(schema: ProfileSchema, groups: list[AnyOf], profile: dict, as_of: dt.date) -> bool | None:
    """True when each group has a predicate that holds, False when some group has none that can hold, else None
    (no group fails outright, but one is undecided because a field it reads is missing)."""
    derived = derive(schema, profile, as_of)
    verdicts = []
    for group in groups:
        results = [evaluate_predicate(schema, predicate, profile, derived, as_of) for predicate in group.predicates]
        verdicts.append(True if any(r is True for r in results) else None if any(r is None for r in results) else False)
    if any(v is False for v in verdicts):
        return False
    return None if any(v is None for v in verdicts) else True


def _both(first: bool | None, second: bool | None) -> bool | None:
    """Three-valued AND: False beats None beats True."""
    if first is False or second is False:
        return False
    return None if first is None or second is None else True


def evaluate_rule(schema: ProfileSchema, rule: ProfileRule, profile: dict, as_of: dt.date) -> bool | None:
    """Whether `profile` satisfies the rule at `as_of`: True, False, or None when a decisive field is missing."""
    return _both(
        evaluate_predicates(schema, rule.when, profile, as_of) if rule.when else True,
        evaluate_any_of(schema, rule.any_of, profile, as_of),
    )


def _ordered_value(schema: ProfileSchema, key: str, profile: dict, derived: dict[str, int | None]):
    """The profile's value for an ordered key (number, derived or date field) as a number or date, else None."""
    kind, item = field_kind(schema, key)
    if kind == "number":
        actual = derived.get(key) if derived_field(schema, key) is not None else profile_value(profile, key)
        return None if isinstance(actual, bool) or not isinstance(actual, (int, float)) else actual
    if kind == "date":
        actual = profile_value(profile, key)
        try:
            return None if actual is None else dt.datetime.strptime(str(actual).strip(), item.date_format).date()
        except ValueError:
            return None
    return None


def _edges(schema: ProfileSchema, rule: ProfileRule) -> dict[str, dict[Any, set[str]]]:
    """Per key, the thresholds of the rule's ordered predicates (lt, lte, gt, gte) as numbers or dates, each
    with the side the rule bounds from there: "upper" for lt and lte, "lower" for gt and gte."""
    out: dict[str, dict[Any, set[str]]] = {}
    for predicate in rule.when:
        key = predicate.key.strip()
        kind, _ = field_kind(schema, key)
        if predicate.op not in ORDERED_OPERATORS or kind not in {"number", "date"} or len(predicate.values) != 1:
            continue
        value = parse_number(predicate.values[0]) if kind == "number" else parse_iso(predicate.values[0])
        if value is not None:
            out.setdefault(key, {}).setdefault(value, set()).add("upper" if predicate.op in {"lt", "lte"} else "lower")
    return out


def _source_key(schema: ProfileSchema, key: str) -> str:
    derived = derived_field(schema, key)
    return derived.source if derived else key


def _rest_holds(
    schema: ProfileSchema, other: ProfileRule, key: str, profile: dict, as_of: dt.date, own: set[str] | None,
) -> bool:
    """Whether the profile meets the rest of `other`'s conditions (all but those on `key`).

    `own` is None for a finished profile: the rest must hold. For a profile still being built it holds the
    fields the rule under test reads: the finished persona will take those from the rule, so they count as
    met, and only the conditions on other fields are read from the profile.
    """
    rest = [p for p in other.when if p.key.strip() != key]
    groups = list(other.any_of)
    if own is not None:
        rest = [p for p in rest if _source_key(schema, p.key.strip()) not in own]
        groups = [g for g in groups if not any(_source_key(schema, p.key.strip()) in own for p in g.predicates)]
    return _both(
        evaluate_predicates(schema, rest, profile, as_of) if rest else True,
        evaluate_any_of(schema, groups, profile, as_of),
    ) is True


def band_edge_conflicts(
    schema: ProfileSchema, rule: ProfileRule, profile: dict, as_of: dt.date, others: list[ProfileRule], *,
    decided: bool = True,
) -> list[ProfileRule]:
    """Other rules whose band meets the rule's exactly on the profile's own value (D57, D72).

    The source says "up to 35" in one place and "35 to 45" in another and the extractor encodes both edges
    inclusive, so a profile at 35 meets both bands and the two consequences contradict. A rule conflicts
    when, on some ordered key, the profile's value is a threshold of both rules, one bounds from above and
    the other from below there (two bands that both start at 35 do not split anything), both predicates on that key hold, and the
    profile also meets the rest of the other rule's conditions: it then belongs to both. The rests need not be
    equal (D72): the rule with a parent's child count and the rule with only the child's age are one table
    for a parent whose child sits on the edge. `decided` asks the profile to meet this rule's rest too;
    otherwise that rest only must not fail (a profile that is still being built), and the other rule's rest is
    read only on the fields this rule does not read.
    """
    derived = derive(schema, profile, as_of)
    mine = _edges(schema, rule)
    own = None if decided else {_source_key(schema, p.key.strip()) for p in all_predicates(rule)}
    found = []
    for other in others:
        if other.id == rule.id or other.unexpressed_conditions:
            continue
        theirs = _edges(schema, other)
        for key in mine.keys() & theirs.keys():
            value = _ordered_value(schema, key, profile, derived)
            if value is None or value not in mine[key] or value not in theirs[key]:
                continue
            if not ("upper" in mine[key][value] and "lower" in theirs[key][value]
                    or "lower" in mine[key][value] and "upper" in theirs[key][value]):
                continue
            here = [p for p in rule.when if p.key.strip() == key]
            there = [p for p in other.when if p.key.strip() == key]
            if not (evaluate_predicates(schema, here, profile, as_of) and evaluate_predicates(schema, there, profile, as_of)):
                continue
            rest = [p for p in rule.when if p.key.strip() != key]
            verdict = _both(
                evaluate_predicates(schema, rest, profile, as_of) if rest else True,
                evaluate_any_of(schema, rule.any_of, profile, as_of),
            )
            if (verdict if decided else verdict is not False) and _rest_holds(schema, other, key, profile, as_of, own):
                found.append(other)
                break
    return found


def _bounds(schema: ProfileSchema, rule: ProfileRule, as_of: dt.date) -> dict[str, list[tuple[str, Any]]]:
    """Per key, the rule's ordered predicates as (operator, threshold) with numbers or dates; `as_of` resolved."""
    out: dict[str, list[tuple[str, Any]]] = {}
    for predicate in rule.when:
        key = predicate.key.strip()
        kind, _ = field_kind(schema, key)
        if predicate.op not in ORDERED_OPERATORS or kind not in {"number", "date"} or len(predicate.values) != 1:
            continue
        text = predicate.values[0].strip()
        value = as_of if kind == "date" and text == AS_OF else parse_number(text) if kind == "number" else parse_iso(text)
        if value is not None:
            out.setdefault(key, []).append((predicate.op, value))
    return out


def _gap_point(upper: tuple[str, Any], lower: tuple[str, Any]) -> Any:
    """The one value that neither of two bands covers when they touch, or None.

    `upper` is a band bounded from above (lt, lte), `lower` one bounded from below (gt, gte). Counting in
    whole steps (days; numbers whose two thresholds are whole) the first value above the upper band and the
    last value below the lower band are the same value: "lt 36" with "gt 36" leave 36, so do "lte 35" and
    "gte 37". Other numbers touch only when both thresholds are equal and both bounds exclusive. Bands that
    leave several values, or none, have no gap point: a wider hole may hold a band the extractor missed.
    """
    (upper_op, upper_t), (lower_op, lower_t) = upper, lower
    if isinstance(upper_t, dt.date) or (float(upper_t).is_integer() and float(lower_t).is_integer()):
        step = (lambda value: value.toordinal()) if isinstance(upper_t, dt.date) else int
        first, last = step(upper_t) + (upper_op == "lte"), step(lower_t) - (lower_op == "gte")
        if first != last:
            return None
        return dt.date.fromordinal(first) if isinstance(upper_t, dt.date) else first
    return upper_t if upper_op == "lt" and lower_op == "gt" and upper_t == lower_t else None


def band_gap_conflicts(
    schema: ProfileSchema, rule: ProfileRule, profile: dict, as_of: dt.date, others: list[ProfileRule], *,
    decided: bool = True,
) -> list[ProfileRule]:
    """Other rules whose band touches the rule's with a gap on the profile's own value, which no band covers (D74).

    "Over 3 years" and "under 3 years" leave exactly 3 years: each says what holds for everyone else, and the
    two answers for a user with 36 months contradict, while the source says nothing there. Generalising D57
    from edges that two bands share to values that no band holds: a rule conflicts when, on some ordered key,
    the profile fails the rule's conditions on that key and the other rule's, a bound of one from above and a
    bound of the other from below leave the profile's value as the only one between them (`_gap_point`), the
    profile meets the rest of the other rule's conditions (as in `band_edge_conflicts`, `decided` and D72), and
    no third rule from the same file as either holds the value (another document's table may use the same
    number for something else). Such a profile is neither an "applies" nor a counterexample persona
    of either band: the evidence does not say which side of the rule it is on. A band with a missing
    neighbour (the lowest or highest of a table) has no gap point, and a rule with unexpressed conditions
    counts as a neighbour, since it shows that the source has a band there.
    """
    derived = derive(schema, profile, as_of)
    mine = _bounds(schema, rule, as_of)
    own = None if decided else {_source_key(schema, p.key.strip()) for p in all_predicates(rule)}
    found = []
    for other in others:
        if other.id == rule.id:
            continue
        theirs = _bounds(schema, other, as_of)
        for key in mine.keys() & theirs.keys():
            value = _ordered_value(schema, key, profile, derived)
            if value is None:
                continue
            here = [p for p in rule.when if p.key.strip() == key]
            there = [p for p in other.when if p.key.strip() == key]
            if evaluate_predicates(schema, here, profile, as_of) is not False or evaluate_predicates(schema, there, profile, as_of) is not False:
                continue
            points = {
                _gap_point(upper, lower)
                for ours in mine[key] for theirs_bound in theirs[key]
                for upper, lower in ((ours, theirs_bound), (theirs_bound, ours))
                if upper[0] in {"lt", "lte"} and lower[0] in {"gt", "gte"}
            }
            if value not in points or not _rest_holds(schema, other, key, profile, as_of, own):
                continue
            covered = any(
                third.id not in {rule.id, other.id} and third.file in {rule.file, other.file} and (reads := [p for p in third.when if p.key.strip() == key])
                and evaluate_predicates(schema, reads, profile, as_of) is True
                and _rest_holds(schema, third, key, profile, as_of, own)
                for third in others
            )
            if not covered:
                found.append(other)
                break
    return found


def near_value_conflicts(schema: ProfileSchema, rule: ProfileRule, profile: dict) -> list[tuple[str, str, str]]:
    """(key, the profile's value, the rule's value) where the profile holds a value the schema says the rule's value covers (D61).

    A rule written for service type "קבע" usually also reaches "מילואים בת קבע" (`covered_by` of the field),
    but the passage does not say so. A profile with such a value neither meets nor violates the rule with
    certainty, so it is neither an "applies" nor a counterexample persona for it. A rule that names the
    profile's own value is not ambiguous on that key.
    """
    found = []
    for predicate in all_predicates(rule):
        key = predicate.key.strip()
        item = schema.field(key)
        if item is None or item.type != "enum" or not item.covered_by:
            continue
        actual = profile_value(profile, key)
        named = {value.strip() for value in predicate.values}
        if actual is None or str(actual).strip() in named:
            continue
        for covering in item.covered_by.get(str(actual).strip(), []):
            if covering in named:
                found.append((key, str(actual).strip(), covering))
    return found


def decisive_fields(schema: ProfileSchema, rule: ProfileRule) -> list[str]:
    """Profile fields a rule reads, in order of first use; a derived key stands for its source field."""
    out: list[str] = []
    for predicate in all_predicates(rule):
        derived = derived_field(schema, predicate.key.strip())
        key = derived.source if derived else predicate.key.strip()
        if key not in out:
            out.append(key)
    return out
