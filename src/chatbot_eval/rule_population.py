"""The population a chatbot serves, as the rule checks and personas use it: `schema.population` lists conditions every user already meets (D116).

A bot written for career soldiers has users whose service type is one of three values, whatever a document says. Rule
extraction shows the conditions to the model (`rules.population_block`: "do not add these as conditions"); `restates_population`
decides whether a predicate says nothing the population does not already say, so `conditions.validate_candidate` can drop it
instead of rejecting the rule; personas meet it (`population_met`) and never lack its fields (`population_fields`).

Pure functions over the schema and a profile: no model call, no I/O.
"""
from __future__ import annotations

import datetime as dt

from .profiles import ProfileSchema, derive
from .rule_conflicts import evaluate_predicate
from .rules import RulePredicate, TRUE_VALUE, derived_field, field_kind, parse_number


def population_predicates(schema: ProfileSchema) -> list[RulePredicate]:
    """The population conditions as rule predicates (the evaluator's own type)."""
    return [RulePredicate(key=item.key.strip(), op=item.op, values=[value.strip() for value in item.values]) for item in schema.population]


def population_fields(schema: ProfileSchema) -> set[str]:
    """The profile fields the population reads (a derived key stands for its source date): never absent in a persona."""
    fields = set()
    for predicate in population_predicates(schema):
        derived = derived_field(schema, predicate.key)
        fields.add(derived.source if derived else predicate.key)
    return fields


def population_met(schema: ProfileSchema, profile: dict, as_of: dt.date) -> bool:
    """Whether the profile meets every population condition; a missing or unreadable field does not (a user always has them)."""
    conditions = population_predicates(schema)
    if not conditions:
        return True
    derived = derive(schema, profile, as_of)
    return all(evaluate_predicate(schema, condition, profile, derived, as_of) is True for condition in conditions)


def holds_value(kind: str, op: str, values: list[str], value: str) -> bool:
    """One predicate on one candidate value (text for an enum or flag, a number for a number)."""
    if kind == "number":
        number, target = float(value), parse_number(values[0])
        return {"eq": number == target, "ne": number != target, "lt": number < target, "lte": number <= target,
                "gt": number > target, "gte": number >= target}[op]
    if op in {"in", "not_in"}:
        return (value in values) == (op == "in")
    return (value == values[0]) == (op == "eq")


def _candidates(schema: ProfileSchema, key: str, kind: str, predicates: list[RulePredicate]) -> list[str]:
    """Values that tell every combination of these predicates apart: the field's values, or each number with a point either side."""
    values = [value for predicate in predicates for value in predicate.values]
    if kind == "enum":
        return list(dict.fromkeys([*schema.field(key).values, *values]))
    if kind == "bool":
        return [TRUE_VALUE, "false"]
    numbers = [number for value in values if (number := parse_number(value)) is not None]
    points = [number + step for number in numbers for step in (-0.5, 0, 0.5)]
    return [str(point) for point in dict.fromkeys([min(numbers, default=0) - 1e9, *points, max(numbers, default=0) + 1e9])]


def restates_population(schema: ProfileSchema, predicate: RulePredicate) -> bool:
    """Whether every user of the population meets `predicate` (it adds no condition): the population's own words on the same field.

    A predicate on a field the population does not constrain, or one that some user of the population does not meet
    ("career" among three service types), is a real condition and returns False.
    """
    key = predicate.key.strip()
    kind, _ = field_kind(schema, key)
    same = [condition for condition in population_predicates(schema) if condition.key == key]
    if kind is None or kind == "date" or not same:
        return False
    users = [
        value for value in _candidates(schema, key, kind, [predicate, *same])
        if all(holds_value(kind, condition.op, condition.values, value) for condition in same)
    ]
    values = [value.strip() for value in predicate.values]
    return bool(users) and all(holds_value(kind, predicate.op, values, value) for value in users)
