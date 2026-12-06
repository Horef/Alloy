"""Synthetic personas: deterministic, obviously fake profiles covering the schema's condition values.

`synthesize_personas(schema, as_of, seed=..., strength=2)` returns `Persona` records whose condition
fields form a covering array: with strength 2 every pair of values of two condition dimensions
appears in at least one persona (strength 1: every value at least once). Dimensions are enum and
bool fields (their whole domain), date and number fields with `sample_values`, and derived fields
with `sample_values`, for which the source date is set so the derived value is exactly that.
`write_personas` / `read_personas` store them as JSONL; `pair_coverage` measures a persona list.
`rule_personas(schema, rule, as_of, base_personas, seed=, limit=)` builds the few personas that
exercise one `rules.ProfileRule`: one that satisfies it, one that violates it, one missing the
decisive field, and the exact date or number boundary on each side, with every date boundary found
by scanning the derivation itself rather than assuming calendar arithmetic.

Contracts: no LLM, no randomness beyond `random.Random(seed)`, so the same schema, date and seed give
the same personas (D16). Identifier fields get values that cannot be mistaken for real ones
("בדיקה-<id>", "SYNTH-<id>"); excluded fields are left out. Every persona passes
`profiles.profile_errors` and the schema's `constraints` (`profiles.apply_constraints`: a count of
children matches the child fields, a child is born years after its parent, a married or parent persona is
old enough, a conscript's end of service is still ahead); a combination the
constraints forbid is not generated, so pair coverage over such pairs stays below 100%.
"""
from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import json
import random
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel, Field

from .rules import AS_OF, ProfileRule, RulePredicate, field_kind
from .rule_population import holds_value, population_fields, population_met, population_predicates
from .rule_conflicts import band_edge_conflicts, band_gap_conflicts, decisive_fields, evaluate_any_of, evaluate_predicates, evaluate_rule, near_value_conflicts
from .profiles import (
    ProfileField, ProfileSchema, SameAsConstraint, apply_constraints, derive, profile_errors, render_user_info,
    same_as_choices, schema_fingerprint,
)

PERSONA_VERSION = 4  # 4: constraints repeat until stable and date_state / date_order exist (D76)


class Persona(BaseModel):
    id: str
    as_of: str
    profile: dict[str, Any]
    derived: dict[str, int | None] = Field(default_factory=dict)
    user_info: str = Field(default="", description="The profile line as the chatbot platform renders it")
    schema_fingerprint: str = ""


def dimensions(schema: ProfileSchema) -> list[tuple[str, list[Any]]]:
    """(key, values) per condition dimension, in schema order; a derived key stands for its source date."""
    by_source = {}
    for item in schema.derived:
        if item.sample_values and item.source not in by_source:
            by_source[item.source] = item
    dims: list[tuple[str, list[Any]]] = []
    for item in schema.fields:
        if item.use != "condition":
            continue
        if item.type == "enum":
            dims.append((item.key, list(item.values)))
        elif item.type == "bool":
            dims.append((item.key, [True, False]))
        elif item.type in {"date", "number"} and item.sample_values:
            dims.append((item.key, list(item.sample_values)))
        elif item.type == "date" and item.key in by_source:
            derived = by_source[item.key]
            dims.append((derived.key, list(derived.sample_values)))
    return [(key, values) for key, values in ((key, _in_population(schema, key, values)) for key, values in dims) if values]


def _in_population(schema: ProfileSchema, key: str, values: list[Any]) -> list[Any]:
    """The values of one dimension that the schema's population allows (all of them when it does not constrain the field)."""
    conditions = [condition for condition in population_predicates(schema) if condition.key == key]
    if not conditions:
        return values
    kind, _ = field_kind(schema, key)
    return [
        value for value in values
        if all(_population_holds(kind, condition, value) for condition in conditions)
    ]


def _population_holds(kind: str, condition, value: Any) -> bool:
    text = str(value).lower() if kind == "bool" else str(value)
    return holds_value(kind, condition.op, condition.values, text)


def _add_months(day: dt.date, months: int) -> dt.date:
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return dt.date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def source_date(derivation: str, target: int, as_of: dt.date) -> dt.date:
    """A source date for which `derivation` at `as_of` is exactly `target`, away from the boundary."""
    if derivation == "years_since":
        return _add_months(as_of, -12 * target) - dt.timedelta(days=182)
    if derivation == "months_since":
        return _add_months(as_of, -target) - dt.timedelta(days=14)
    if derivation == "days_since":
        return as_of - dt.timedelta(days=target)
    return as_of + dt.timedelta(days=target)


def _covering_rows(dims: list[tuple[str, list[Any]]], strength: int, rng: random.Random, limit: int) -> tuple[list[tuple[int, ...]], int]:
    """Greedy covering array over value indices; returns (rows, tuples left uncovered at `limit`)."""
    if not dims:
        return [], 0
    sizes = [len(values) for _, values in dims]
    strength = max(1, min(strength, len(dims)))
    uncovered = {
        (combo, values)
        for combo in combinations(range(len(dims)), strength)
        for values in _product([range(sizes[i]) for i in combo])
    }
    rows: list[tuple[int, ...]] = []
    while uncovered and len(rows) < limit:
        best, best_gain = None, -1
        for _ in range(24):
            combo, values = rng.choice(sorted(uncovered))
            row: dict[int, int] = dict(zip(combo, values))
            order = [i for i in range(len(dims)) if i not in row]
            rng.shuffle(order)
            for dim in order:
                gains = [(_gain(row, dim, value, strength, uncovered), -value) for value in range(sizes[dim])]
                top = max(gains)[0]
                row[dim] = rng.choice([value for value, gain in enumerate(gains) if gain[0] == top])
            full = tuple(row[i] for i in range(len(dims)))
            gain = sum(1 for item in _tuples(full, strength) if item in uncovered)
            if gain > best_gain:
                best, best_gain = full, gain
        rows.append(best)
        uncovered -= set(_tuples(best, strength))
    return rows, len(uncovered)


def _product(ranges):
    out = [()]
    for values in ranges:
        out = [prefix + (value,) for prefix in out for value in values]
    return out


def _tuples(row: tuple[int, ...], strength: int):
    for combo in combinations(range(len(row)), strength):
        yield combo, tuple(row[i] for i in combo)


def _gain(row: dict[int, int], dim: int, value: int, strength: int, uncovered: set) -> int:
    fixed = sorted(row)
    gain = 0
    for others in combinations(fixed, strength - 1):
        combo = tuple(sorted(others + (dim,)))
        values = tuple(value if i == dim else row[i] for i in combo)
        gain += (combo, values) in uncovered
    return gain


def _finish_persona(
    schema: ProfileSchema, profile: dict[str, Any], as_of: dt.date, fingerprint: str,
    expected: dict[str, int] | None = None,
) -> Persona:
    """A `Persona` from a profile without identifier fields: its id hashes the profile, identifiers follow."""
    profile = dict(profile)
    digest = hashlib.sha256(json.dumps(profile, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
    persona_id = "P-" + digest.hexdigest()[:10]
    for item in schema.fields:
        if item.use == "identifier_only":
            profile[item.key] = f"SYNTH-{persona_id[2:]}" if item.type == "id" else f"בדיקה-{persona_id[2:6]}"
    derived_values = derive(schema, profile, as_of)
    wrong = [key for key, value in (expected or {}).items() if derived_values.get(key) != value]
    if problems := profile_errors(schema, profile) + wrong:  # a bug here, not bad input
        raise AssertionError(f"synthetic persona {persona_id} is invalid: {problems}")
    return Persona(
        id=persona_id, as_of=as_of.isoformat(), profile=profile, derived=derived_values,
        user_info=render_user_info(schema, profile) or "", schema_fingerprint=fingerprint,
    )


def _pairs(chosen: dict[str, Any]) -> set[tuple]:
    return {(a, chosen[a], b, chosen[b]) for a, b in combinations(chosen, 2)}


def _settle_same_as(schema: ProfileSchema, chosen: dict[str, Any], covered: set[tuple]) -> None:
    """Make the chosen values of two `same_as` fields agree by changing `other`, never dropping it (D65).

    Of the values that agree with `field`'s, the one that adds the most value pairs not yet covered by
    earlier personas is taken; ties go to the first the constraint lists, so the choice is deterministic.
    """
    for constraint in schema.constraints:
        if not isinstance(constraint, SameAsConstraint) or constraint.field not in chosen or constraint.other not in chosen:
            continue
        choices = same_as_choices(constraint, chosen[constraint.field])
        if not choices or chosen[constraint.other] in choices:
            continue

        def gain(value: Any) -> int:
            return len(_pairs({**chosen, constraint.other: value}) - covered)

        chosen[constraint.other] = max(choices, key=lambda value: (gain(value), -choices.index(value)))


def synthesize_personas(
    schema: ProfileSchema, as_of: dt.date, *, seed: int = 0, strength: int = 2, max_personas: int = 200,
) -> tuple[list[Persona], dict]:
    """Personas covering every `strength`-way combination of condition values, plus diagnostics."""
    dims = dimensions(schema)
    rows, left = _covering_rows(dims, strength, random.Random(seed), max_personas)
    derived_by_key = {item.key: item for item in schema.derived}
    fingerprint = schema_fingerprint(schema)
    personas = []
    covered: set[tuple] = set()
    for row in rows:
        chosen = {key: values[index] for (key, values), index in zip(dims, row)}
        _settle_same_as(schema, chosen, covered)
        profile: dict[str, Any] = {}
        for key, value in chosen.items():
            if key in derived_by_key:
                derived = derived_by_key[key]
                source = schema.field(derived.source)
                profile[derived.source] = source_date(derived.derivation, value, as_of).strftime(source.date_format)
            else:
                profile[key] = value
        profile = apply_constraints(schema, profile, set(profile), as_of)  # an impossible pair loses its dependent side
        expected = {
            key: value for key, value in chosen.items()
            if key in derived_by_key and derived_by_key[key].source in profile
        }
        persona = _finish_persona(schema, profile, as_of, fingerprint, expected)
        if persona.id not in {existing.id for existing in personas}:
            personas.append(persona)
            covered |= _pairs(chosen)
    diagnostics = {
        "persona_version": PERSONA_VERSION,
        "as_of": as_of.isoformat(),
        "seed": seed,
        "strength": max(1, min(strength, len(dims))) if dims else 0,
        "dimensions": {key: len(values) for key, values in dims},
        "personas": len(personas),
        "uncovered_combinations": left,
        "schema_fingerprint": fingerprint,
    }
    return personas, diagnostics


class RulePersona(NamedTuple):
    persona: Persona
    role: str  # satisfies, satisfies_via, violates, missing, boundary_satisfies, boundary_violates
    variable: str = ""  # the profile field the role is about; empty for "satisfies"; the alternative's field for "satisfies_via"


_UNSET = object()  # an update value meaning "remove the field from the profile"


def _variables(schema: ProfileSchema, rule: ProfileRule) -> dict[str, list[RulePredicate]]:
    """Predicates grouped by the profile field they read (a derived key reads its source date), in rule order."""
    derived_by_key = {item.key: item for item in schema.derived}
    groups: dict[str, list[RulePredicate]] = {}
    for predicate in rule.when:
        key = predicate.key.strip()
        groups.setdefault(derived_by_key[key].source if key in derived_by_key else key, []).append(predicate)
    return groups


def _is_no_record_field(schema: ProfileSchema, key: str) -> bool:
    """Whether the field's absence means "no such record" (`absent_means = "none"`, D66): it is never asked for."""
    item = schema.field(key)
    return item is not None and item.use == "condition" and item.absent_means == "none"


def _alternative_updates(
    schema: ProfileSchema, predicate: RulePredicate, base: dict[str, Any], as_of: dt.date, rule: ProfileRule,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """(update that makes the predicate hold, update that makes it fail, its profile field), each None if no
    candidate value does; values the schema's `covered_by` makes ambiguous for the rule are never chosen."""
    derived_by_key = {item.key: item for item in schema.derived}
    key = predicate.key.strip()
    variable = derived_by_key[key].source if key in derived_by_key else key
    holds = fails = None
    for update, _ in _candidate_updates(schema, variable, [predicate], as_of):
        profile = apply_constraints(schema, _apply(base, update), set(update), as_of)
        verdict = evaluate_predicates(schema, [predicate], profile, as_of)
        if verdict is None or any(k == variable for k, _, _ in near_value_conflicts(schema, rule, profile)):
            continue
        if verdict and holds is None:
            holds = update
        if verdict is False and fails is None:
            fails = update
    return holds, fails, variable


class _GroupPlan(NamedTuple):
    met: list[tuple[str, dict[str, Any]]]  # per alternative a persona can meet: (its profile field, update)
    violated: dict[str, Any] | None  # an update making every alternative fail, if some profile can


def _group_plans(schema: ProfileSchema, rule: ProfileRule, base: dict[str, Any], as_of: dt.date) -> list[_GroupPlan]:
    """Per `any_of` group, how a persona meets it by one alternative alone and how it fails it altogether (D63).

    An alternative's update makes it hold and, where a profile value can, every sibling fail, so the persona
    meets the group by that alternative only. An alternative no profile can meet is left out of `met`; a group
    with an empty `met` cannot be satisfied.
    """
    plans = []
    for group in rule.any_of:
        steps = [_alternative_updates(schema, predicate, base, as_of, rule) for predicate in group.predicates]
        violated: dict[str, Any] | None = {}
        for _, fails, _ in steps:
            if fails is None:
                violated = None
                break
            violated.update(fails)
        if violated is not None:
            profile = apply_constraints(schema, _apply(base, violated), set(violated), as_of)
            if evaluate_any_of(schema, [group], profile, as_of) is not False:
                violated = None
        met = []
        for index, (holds, _, variable) in enumerate(steps):
            if holds is None:
                continue
            update = dict(holds)
            for other, (_, fails, _) in enumerate(steps):
                if other != index and fails is not None:
                    for key, value in fails.items():
                        update.setdefault(key, value)
            met.append((variable, update))
        plans.append(_GroupPlan(met, violated))
    return plans


def _number(value: str) -> int | float:
    number = float(value)
    return int(number) if number == int(number) else number


def _candidate_updates(
    schema: ProfileSchema, variable: str, predicates: list[RulePredicate], as_of: dt.date,
) -> list[tuple[dict[str, Any], bool]]:
    """(profile update, is_edge) candidates for one variable: values around every threshold the rule uses.

    Edge candidates sit exactly on a date boundary (the first or last day a derived value holds, and
    the day just outside), where an off-by-one in the chatbot's own date arithmetic would show.
    """
    item = schema.field(variable)
    derived_by_key = {d.key: d for d in schema.derived}
    out: list[tuple[dict[str, Any], bool]] = []
    if item.type == "enum":
        values = list(item.values) + [v.strip() for p in predicates for v in p.values]
        out = [({variable: value}, False) for value in values]
    elif item.type == "bool":
        out = [({variable: True}, False), ({variable: False}, False)]
    elif item.type == "number":
        for predicate in predicates:
            for value in predicate.values:
                base = _number(value)
                out += [({variable: base + step}, False) for step in (0, -1, 1)]
    elif item.type == "date":
        for predicate in predicates:
            key = predicate.key.strip()
            if key in derived_by_key:
                out += _derived_candidates(schema, derived_by_key[key], item, _number(predicate.values[0]), as_of)
                continue
            for value in predicate.values:
                if value.strip() == AS_OF:  # far from the date first (a middle value), then the day itself and its neighbours
                    out += [({variable: (as_of + dt.timedelta(days=step)).strftime(item.date_format)}, abs(step) <= 1)
                            for step in (180, -180, 0, -1, 1)]
                    continue
                day = dt.date.fromisoformat(value.strip())
                out += [({variable: (day + dt.timedelta(days=step)).strftime(item.date_format)}, False) for step in (0, -1, 1)]
    if item.absent_means == "none":
        out.append(({variable: _UNSET}, False))  # no such record: a known answer, not a missing field (D66)
    seen: set[str] = set()
    unique = []
    for update, edge in out:
        marker = json.dumps(update, sort_keys=True, default=str)
        if marker not in seen:
            seen.add(marker)
            unique.append((update, edge))
    return sorted(unique, key=lambda entry: entry[1])


def _derived_candidates(
    schema: ProfileSchema, derived, source: ProfileField, target: int | float, as_of: dt.date,
) -> list[tuple[dict[str, Any], bool]]:
    out: list[tuple[dict[str, Any], bool]] = []
    for step in (0, -1, 1):
        day = source_date(derived.derivation, int(target) + step, as_of)
        out.append(({source.key: day.strftime(source.date_format)}, False))
    center = source_date(derived.derivation, int(target), as_of)
    window = [center + dt.timedelta(days=offset) for offset in range(-400, 401)]
    held = [
        day for day in window
        if derive(schema, {source.key: day.strftime(source.date_format)}, as_of)[derived.key] == int(target)
    ]
    if held:
        first, last = held[0], held[-1]
        for day in (first, last, first - dt.timedelta(days=1), last + dt.timedelta(days=1)):
            out.append(({source.key: day.strftime(source.date_format)}, True))
    return out


def _apply(profile: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    out = dict(profile)
    for key, value in updates.items():
        if value is _UNSET:
            out.pop(key, None)
        else:
            out[key] = value
    return out


def rule_personas(
    schema: ProfileSchema, rule: ProfileRule, as_of: dt.date, base_personas: list[Persona], *,
    seed: int = 0, limit: int = 4, other_rules: list[ProfileRule] | tuple[ProfileRule, ...] = (),
) -> tuple[list[RulePersona], str | None]:
    """Personas that exercise `rule`, at most `limit`, in priority order, and a skip reason if none can.

    Order: one that satisfies every condition; one that violates the first condition; one missing the
    first condition's field (the chatbot should ask); the exact date or number boundary on each side
    for conditions that have one; then violations and missing fields of the remaining conditions.
    A rule that is not `exclusive` gets no violating personas (the evidence never says what holds for
    users outside the conditions), only satisfying, boundary-satisfying and one missing-field one
    (asking for every missing field of several conditions would mostly test the model's patience).
    Other fields come from a base persona picked by seed and rule id, so the set varies between
    rules but not between runs. Which side of the rule a persona is on is classified here by the same
    evaluator the question stage uses, never assumed from how the persona was built.
    A persona sitting exactly on an edge that `other_rules` share with this rule (`band_edge_conflicts`,
    D57, D72) is never used as one that meets the rule: both bands would claim it. If every value that meets
    the rule is such an edge the rule is skipped as `band_edge_conflict`.
    A persona sitting on a value that no band covers, between two touching bands of `other_rules`
    (`band_gap_conflicts`, D74: "over 3 years" and "under 3 years" leave exactly 3 years), is never used as a
    counterexample of either: the evidence is silent there, so neither side's "otherwise" can be trusted.
    A persona holding an enum value that the schema's `covered_by` says one of the rule's values usually
    covers (`near_value_conflicts`, D61) is never used for any role: the documents do not say whether the
    rule reaches it, so it is neither an "applies" persona nor a counterexample.
    """
    groups = _variables(schema, rule)
    rng = random.Random(f"{seed}:{rule.id}")
    base = {
        key: value for key, value in (rng.choice(base_personas).profile if base_personas else {}).items()
        if (field := schema.field(key)) is None or field.use != "identifier_only"
    }
    plans = _group_plans(schema, rule, base, as_of)
    sat: dict[str, dict[str, Any]] = {}
    viol: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, dict[str, Any]]] = {}
    clashing: set[str] = set()
    absent: dict[str, dict[str, Any]] = {}
    for variable, predicates in groups.items():
        for update, edge in _candidate_updates(schema, variable, predicates, as_of):  # middle values come first
            profile = apply_constraints(schema, _apply(base, update), set(update), as_of)
            if not population_met(schema, profile, as_of):
                continue  # every user of the chatbot meets its population (D116): neither side of a rule may leave it
            verdict = evaluate_predicates(schema, predicates, profile, as_of)
            if verdict is None:
                continue
            if update.get(variable) is _UNSET:  # a field whose absence means "no record": a deliberate counterexample
                if verdict is False:
                    absent.setdefault(variable, update)
                continue
            if any(key == variable for key, _, _ in near_value_conflicts(schema, rule, profile)):
                continue  # a value the rule's value usually covers is neither side (D61)
            if verdict and other_rules and band_edge_conflicts(schema, rule, profile, as_of, other_rules, decided=False):
                clashing.add(variable)
                continue
            if verdict is False and other_rules and band_gap_conflicts(schema, rule, profile, as_of, other_rules, decided=False):
                continue  # a value no band covers: the evidence does not say it is outside this rule (D74)
            side = "sat" if verdict else "viol"
            (sat if verdict else viol).setdefault(variable, update)
            if edge:
                edges.setdefault(variable, {}).setdefault(side, update)
    if any(variable not in sat for variable in groups):
        return [], "band_edge_conflict" if any(variable in clashing for variable in groups if variable not in sat) else "rule_unsatisfiable"
    if any(not plan.met for plan in plans):
        return [], "rule_unsatisfiable"  # a group none of whose alternatives a profile can meet
    all_sat: dict[str, Any] = {}
    for variable in groups:
        all_sat.update(sat[variable])
    for plan in plans:
        all_sat.update(plan.met[0][1])

    def missing(variable: str) -> dict[str, Any]:
        return {variable: _UNSET}

    specs: list[tuple[str, str, dict[str, Any]]] = [("satisfies", "", all_sat)]
    variables = list(groups)
    for plan in plans:  # each further alternative of a group on its own: the others fail
        for variable, via in plan.met[1:]:
            specs.append(("satisfies_via", variable, {**all_sat, **via}))
    if rule.exclusive:
        for plan, group in zip(plans, rule.any_of):  # every alternative fails: the group is violated
            if plan.violated is not None:
                specs.append(("violates", decisive_fields(schema, rule.model_copy(update={"when": [], "any_of": [group]}))[0], {**all_sat, **plan.violated}))
    owned = population_fields(schema)
    askable = [variable for variable in variables if not _is_no_record_field(schema, variable) and variable not in owned]  # D75, D116
    if variables:
        first, rest = variables[0], variables[1:]
        if first in viol and rule.exclusive:
            specs.append(("violates", first, {**all_sat, **viol[first]}))
        if askable:  # the chatbot asks only for a field whose absence is unknown, never for a "no record" one (D75)
            specs.append(("missing", askable[0], {**all_sat, **missing(askable[0])}))
        if first in absent and rule.exclusive:
            specs.append(("violates", first, {**all_sat, **absent[first]}))
    else:
        rest = []
        fields = decisive_fields(schema, rule)
        specs.append(("missing", next((key for key in fields if not _is_no_record_field(schema, key)), fields[0]), {**all_sat, **{key: _UNSET for key in fields}}))
    for variable in variables:
        if variable in edges:
            if "sat" in edges[variable]:
                specs.append(("boundary_satisfies", variable, {**all_sat, **edges[variable]["sat"]}))
            if "viol" in edges[variable] and rule.exclusive:
                specs.append(("boundary_violates", variable, {**all_sat, **edges[variable]["viol"]}))
    for variable in rest:
        if variable in viol and rule.exclusive:
            specs.append(("violates", variable, {**all_sat, **viol[variable]}))
        if variable in absent and rule.exclusive:
            specs.append(("violates", variable, {**all_sat, **absent[variable]}))
        if rule.exclusive and variable in askable and variable != askable[0]:  # one clarification per non-exclusive rule is enough
            specs.append(("missing", variable, {**all_sat, **missing(variable)}))

    fingerprint = schema_fingerprint(schema)
    wanted = {"satisfies": True, "satisfies_via": True, "boundary_satisfies": True, "violates": False, "boundary_violates": False, "missing": None}
    out: list[RulePersona] = []
    seen: set[str] = set()
    for role, variable, updates in specs:
        if len(out) >= limit:
            break
        profile = apply_constraints(schema, _apply(base, updates), set(updates), as_of)
        if not population_met(schema, profile, as_of):
            if role == "satisfies":  # no user of the chatbot meets the rule's conditions
                return [], "rule_unsatisfiable"
            continue
        if near_value_conflicts(schema, rule, profile):
            if role == "satisfies":
                return [], "near_value_conflict"
            continue
        if wanted[role] and other_rules and band_edge_conflicts(schema, rule, profile, as_of, other_rules):
            if role == "satisfies":
                return [], "band_edge_conflict"
            continue
        if wanted[role] is False and other_rules and band_gap_conflicts(schema, rule, profile, as_of, other_rules):
            continue
        if evaluate_rule(schema, rule, profile, as_of) is not wanted[role]:
            if role == "satisfies":  # the conditions cannot hold together in a consistent profile
                return [], "rule_unsatisfiable"
            continue
        persona = _finish_persona(schema, profile, as_of, fingerprint)
        if persona.id in seen:
            continue
        seen.add(persona.id)
        out.append(RulePersona(persona, role, variable))
    return out, None


def pair_coverage(schema: ProfileSchema, personas: list[Persona]) -> tuple[int, int]:
    """(covered, total) value pairs over the schema's condition dimensions."""
    dims = dimensions(schema)
    derived_keys = {item.key for item in schema.derived}

    def value(persona: Persona, key: str):
        return persona.derived.get(key) if key in derived_keys else persona.profile.get(key)

    total = covered = 0
    for (a, values_a), (b, values_b) in combinations(dims, 2):
        seen = {(value(p, a), value(p, b)) for p in personas}
        for pair in ((x, y) for x in values_a for y in values_b):
            total += 1
            covered += pair in seen
    return covered, total


def write_personas(personas: list[Persona], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(p.model_dump_json() + "\n" for p in personas), encoding="utf-8")
    return path


def read_personas(path: Path) -> list[Persona]:
    return [Persona.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
