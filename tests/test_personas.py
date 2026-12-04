"""Tests of synthetic personas: pairwise coverage, determinism, derived targets, fake identifiers."""
import datetime as dt
import json
from itertools import combinations
from pathlib import Path

import pytest

from chatbot_eval import cli
from chatbot_eval.conditions import ProfileRule, RulePredicate
from chatbot_eval.personas import (
    dimensions, pair_coverage, read_personas, rule_personas, source_date, synthesize_personas, write_personas,
)
from chatbot_eval.profiles import ProfileSchema, derive, load_profile_schema, profile_errors

ROOT = Path(__file__).resolve().parents[1]
AS_OF = dt.date(2026, 10, 27)


def _schema() -> ProfileSchema:
    return ProfileSchema.model_validate({
        "fields": [
            {"key": "name", "label": "שם פרטי", "type": "text", "sensitivity": "identifier", "use": "identifier_only"},
            {"key": "pn", "label": "מספר מזהה", "type": "id", "sensitivity": "identifier", "use": "identifier_only"},
            {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע", "מילואים"]},
            {"key": "status", "label": "סטטוס", "type": "enum", "values": ["רווק", "נשוי", "גרוש", "אלמן"]},
            {"key": "lone", "label": "חייל בודד", "type": "bool"},
            {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
            {"key": "release", "label": "תאריך שחרור", "type": "date", "use": "excluded"},
            {"key": "note", "label": "הערה", "type": "text"},
        ],
        "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since", "sample_values": [20, 21]}],
    })


def test_dimensions_cover_enums_bools_and_derived_samples_only():
    assert dimensions(_schema()) == [
        ("kind", ["חובה", "קבע", "מילואים"]), ("status", ["רווק", "נשוי", "גרוש", "אלמן"]),
        ("lone", [True, False]), ("age", [20, 21]),
    ]


def test_every_value_pair_is_covered_with_far_fewer_personas_than_the_product():
    schema = _schema()
    personas, diagnostics = synthesize_personas(schema, AS_OF)
    covered, total = pair_coverage(schema, personas)
    assert covered == total == 3 * 4 + 3 * 2 + 3 * 2 + 4 * 2 + 4 * 2 + 2 * 2
    assert diagnostics["uncovered_combinations"] == 0
    assert 12 <= len(personas) < 3 * 4 * 2 * 2


def test_strength_one_uses_every_value_once_at_least():
    schema = _schema()
    personas, _ = synthesize_personas(schema, AS_OF, strength=1)
    assert len(personas) == 4
    assert {p.profile["status"] for p in personas} == {"רווק", "נשוי", "גרוש", "אלמן"}


def test_same_inputs_give_the_same_personas_and_ids_follow_content():
    first, _ = synthesize_personas(_schema(), AS_OF, seed=3)
    again, _ = synthesize_personas(_schema(), AS_OF, seed=3)
    assert [p.model_dump() for p in first] == [p.model_dump() for p in again]
    assert len({p.id for p in first}) == len(first)


def test_personas_are_valid_synthetic_and_hit_their_derived_targets():
    schema = _schema()
    personas, _ = synthesize_personas(schema, AS_OF)
    for persona in personas:
        assert profile_errors(schema, persona.profile) == []
        assert persona.derived == derive(schema, persona.profile, AS_OF)
        assert persona.derived["age"] in {20, 21}
        assert persona.profile["name"].startswith("בדיקה-") and persona.profile["pn"].startswith("SYNTH-")
        assert "release" not in persona.profile and "note" not in persona.profile
        assert persona.user_info.startswith("שם פרטי: בדיקה-") and "תאריך שחרור" not in persona.user_info


@pytest.mark.parametrize("derivation, target", [
    ("years_since", 0), ("years_since", 21), ("months_since", 1), ("months_since", 30),
    ("days_since", 45), ("days_until", 10),
])
@pytest.mark.parametrize("as_of", [dt.date(2026, 3, 31), dt.date(2028, 2, 29), dt.date(2026, 1, 1)])
def test_source_dates_give_exactly_the_target(derivation, target, as_of):
    schema = ProfileSchema.model_validate({
        "fields": [{"key": "d", "label": "ת", "type": "date"}],
        "derived": [{"key": "x", "label": "x", "source": "d", "derivation": derivation}],
    })
    profile = {"d": source_date(derivation, target, as_of).isoformat()}
    assert derive(schema, profile, as_of)["x"] == target


def test_max_personas_reports_what_is_left_uncovered():
    personas, diagnostics = synthesize_personas(_schema(), AS_OF, max_personas=3)
    assert len(personas) == 3 and diagnostics["uncovered_combinations"] > 0


def test_round_trip_and_example_schema(tmp_path):
    schema = load_profile_schema(ROOT / "profile_schema.example.toml")
    personas, _ = synthesize_personas(schema, AS_OF)
    assert pair_coverage(schema, personas)[0] == pair_coverage(schema, personas)[1]
    path = write_personas(personas, tmp_path / "personas.jsonl")
    assert read_personas(path) == personas


def test_personas_command_writes_the_files(tmp_path, capsys):
    out = tmp_path / "personas"
    assert cli.main([
        "personas", "--schema", str(ROOT / "profile_schema.example.toml"), "--as-of", "2026-10-27", "--output", str(out),
    ]) == 0
    summary = json.loads((out / "personas_summary.json").read_text(encoding="utf-8"))
    assert summary["as_of"] == "2026-10-27" and summary["uncovered_combinations"] == 0
    assert summary["value_pairs_covered"]["covered"] == summary["value_pairs_covered"]["total"]
    assert len(read_personas(out / "personas.jsonl")) == summary["personas"]
    assert "value pairs covered" in capsys.readouterr().out


def test_pairs_are_checked_independently_of_the_helper():
    schema = _schema()
    personas, _ = synthesize_personas(schema, AS_OF, seed=7)
    dims = dimensions(schema)
    for (a, va), (b, vb) in combinations(dims, 2):
        get = lambda p, k: p.derived[k] if k == "age" else p.profile[k]
        assert {(x, y) for x in va for y in vb} <= {(get(p, a), get(p, b)) for p in personas}


def _family_schema() -> ProfileSchema:
    return ProfileSchema.model_validate({
        "fields": [
            {"key": "birth", "label": "תאריך לידה", "type": "date"},
            {"key": "children", "label": "מספר ילדים", "type": "number", "sample_values": [0, 1, 2]},
            {"key": "kid.birth", "label": "תאריך לידת ילד", "type": "date"},
        ],
        "derived": [
            {"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since", "sample_values": [20, 26, 40]},
            {"key": "kid_age", "label": "גיל הילד", "source": "kid.birth", "derivation": "years_since", "sample_values": [0, 3, 12, 18]},
        ],
        "constraints": [
            {"kind": "count_matches_entries", "count": "children", "entries": ["kid.birth"]},
            {"kind": "date_gap", "earlier": "birth", "later": "kid.birth", "min_years": 16},
        ],
    })


def _coherent(schema, persona) -> bool:
    profile = persona.profile
    if "kid.birth" not in profile or "birth" not in profile:
        return profile.get("children", 1) >= 1 or "kid.birth" not in profile
    born = dt.date.fromisoformat(profile["birth"])
    child = dt.date.fromisoformat(profile["kid.birth"])
    return profile.get("children", 1) >= 1 and child >= born.replace(year=born.year + 16)


def test_constraints_keep_children_and_parent_dates_consistent_in_every_persona():
    schema = _family_schema()
    personas, _ = synthesize_personas(schema, AS_OF, seed=2)
    assert all(_coherent(schema, persona) for persona in personas)
    assert any(persona.profile.get("children") == 0 and "kid.birth" not in persona.profile for persona in personas)
    assert any(persona.profile.get("children", 0) >= 1 and "kid.birth" in persona.profile for persona in personas)
    unconstrained, _ = synthesize_personas(ProfileSchema.model_validate({**_family_schema().model_dump(), "constraints": []}), AS_OF, seed=2)
    assert not all(_coherent(schema, persona) for persona in unconstrained)  # the same personas would have been incoherent


def _min_age_schema() -> ProfileSchema:
    return ProfileSchema.model_validate({
        "fields": [
            {"key": "birth", "label": "תאריך לידה", "type": "date"},
            {"key": "status", "label": "מצב משפחתי", "type": "enum", "values": ["single", "married", "divorced"]},
            {"key": "children", "label": "מספר ילדים", "type": "number", "sample_values": [0, 1, 3]},
        ],
        "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since", "sample_values": [16, 20, 30]}],
        "constraints": [
            {"kind": "min_age", "birth": "birth", "field": "status", "values": ["married", "divorced"], "min_years": 18},
            {"kind": "min_age", "birth": "birth", "field": "children", "at_least": 1, "min_years": 17},
        ],
    })


def _age_coherent(persona) -> bool:
    age = persona.derived.get("age")
    if age is None:
        return True
    profile = persona.profile
    return (profile.get("status", "single") == "single" or age >= 18) and (profile.get("children", 0) < 1 or age >= 17)


def test_min_age_keeps_married_and_parent_personas_old_enough_and_rule_personas_too():
    schema = _min_age_schema()
    personas, _ = synthesize_personas(schema, AS_OF, seed=3)
    assert personas and all(_age_coherent(persona) for persona in personas)
    assert any(persona.derived["age"] >= 18 and persona.profile.get("status") == "married" for persona in personas)
    free = ProfileSchema.model_validate({**schema.model_dump(), "constraints": []})
    assert not all(_age_coherent(persona) for persona in synthesize_personas(free, AS_OF, seed=3)[0])  # incoherent without it

    def rule(*predicates):
        return ProfileRule(
            id="R-2", source_id="a#1", file="a.md", location="d", consequence="c", quote="q", exclusive=True,
            when=[RulePredicate(key=k, op=o, values=v) for k, o, v in predicates],
        )

    chosen, skipped = rule_personas(schema, rule(("status", "eq", ["married"]), ("age", "lt", ["30"])), AS_OF, personas, seed=1, limit=8)
    assert skipped is None and chosen and all(_age_coherent(item.persona) for item in chosen)
    assert rule_personas(schema, rule(("status", "eq", ["married"]), ("age", "lt", ["18"])), AS_OF, personas, seed=1)[1] == "rule_unsatisfiable"
    assert rule_personas(schema, rule(("children", "gte", ["1"]), ("age", "lt", ["17"])), AS_OF, personas, seed=1)[1] == "rule_unsatisfiable"


def test_rule_personas_are_coherent_and_an_impossible_rule_is_unsatisfiable():
    schema = _family_schema()
    base, _ = synthesize_personas(schema, AS_OF, seed=2)

    def rule(*predicates):
        return ProfileRule(
            id="R-1", source_id="a#1", file="a.md", location="d", consequence="c", quote="q", exclusive=True,
            when=[RulePredicate(key=k, op=o, values=v) for k, o, v in predicates],
        )

    for item in (rule(("kid_age", "gte", ["12"])), rule(("children", "eq", ["0"])), rule(("children", "gte", ["2"]), ("age", "lt", ["30"]))):
        chosen, skipped = rule_personas(schema, item, AS_OF, base, seed=1, limit=8)
        assert skipped is None and chosen
        assert all(_coherent(schema, entry.persona) for entry in chosen)
    # a 26-year-old with a 12-year-old child does not exist; the rule is reported, not given a fake persona
    assert rule_personas(schema, rule(("kid_age", "gte", ["12"]), ("age", "lt", ["27"])), AS_OF, base, seed=1)[1] == "rule_unsatisfiable"


def _service_schema(constraints=True) -> ProfileSchema:
    return ProfileSchema.model_validate({
        "fields": [
            {"key": "birth", "label": "תאריך לידה", "type": "date"},
            {"key": "service", "label": "סוג שירות", "type": "enum", "values": ["compulsory", "permanent", "exempt", "deferral"]},
            {"key": "recruit", "label": "תאריך גיוס", "type": "date", "sample_values": ["2000-01-01", "2014-06-01", "2024-01-01"]},
        ],
        "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since", "sample_values": [14, 20, 40]}],
        "constraints": [
            {"kind": "date_gap", "earlier": "birth", "later": "recruit", "min_years": 18},
            {"kind": "absent_when", "field": "service", "values": ["exempt", "deferral"], "absent": ["recruit"]},
        ] if constraints else [],
    })


def _service_coherent(persona) -> bool:
    profile = persona.profile
    if profile.get("service") in {"exempt", "deferral"} and "recruit" in profile:
        return False
    if "recruit" in profile and "birth" in profile:
        born = dt.date.fromisoformat(profile["birth"])
        return dt.date.fromisoformat(profile["recruit"]) >= born.replace(year=born.year + 18)
    return True


def test_recruitment_dates_come_18_years_after_birth_and_never_with_exempt_or_deferred_service():
    # Round 3 live: personas recruited at 12, and recruitment dates on exempt or deferred personas.
    schema = _service_schema()
    personas, _ = synthesize_personas(schema, AS_OF, seed=4)
    assert personas and all(_service_coherent(persona) for persona in personas)
    assert any("recruit" in persona.profile for persona in personas)
    assert any(persona.profile.get("service") == "exempt" for persona in personas)
    assert not all(_service_coherent(p) for p in synthesize_personas(_service_schema(constraints=False), AS_OF, seed=4)[0])

    def rule(*predicates):
        return ProfileRule(
            id="R-3", source_id="a#1", file="a.md", location="d", consequence="c", quote="q", exclusive=True,
            when=[RulePredicate(key=k, op=o, values=v) for k, o, v in predicates],
        )

    chosen, skipped = rule_personas(schema, rule(("service", "eq", ["compulsory"]), ("age", "gte", ["20"])), AS_OF, personas, seed=1, limit=8)
    assert skipped is None and chosen and all(_service_coherent(item.persona) for item in chosen)
    exempt, skipped = rule_personas(schema, rule(("service", "eq", ["exempt"])), AS_OF, personas, seed=1, limit=8)
    assert skipped is None and all(_service_coherent(item.persona) for item in exempt)
    assert rule_personas(schema, rule(("service", "eq", ["exempt"]), ("recruit", "gte", ["2000-01-01"])), AS_OF, personas, seed=1)[1] == "rule_unsatisfiable"


def test_two_family_status_fields_never_contradict_in_personas():
    mapping = {"single": ["bachelor"], "married": ["wed"], "divorced": ["split"]}
    schema = ProfileSchema.model_validate({
        "fields": [
            {"key": "status", "label": "מצב משפחתי", "type": "enum", "values": list(mapping)},
            {"key": "tash", "label": "מצב משפחתי בתש\"מ", "type": "enum", "values": ["bachelor", "wed", "split"]},
            {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["a", "b"]},
        ],
        "constraints": [{"kind": "same_as", "field": "status", "other": "tash", "mapping": mapping}],
    })
    coherent = lambda p: "status" not in p.profile or "tash" not in p.profile or p.profile["tash"] in mapping[p.profile["status"]]
    personas, _ = synthesize_personas(schema, AS_OF, seed=2)
    assert personas and all(coherent(p) for p in personas)
    plain = schema.model_copy(update={"constraints": []})
    assert not all(coherent(p) for p in synthesize_personas(plain, AS_OF, seed=2)[0])
    rule = ProfileRule(
        id="R-4", source_id="a#1", file="a.md", location="d", consequence="c", quote="q", exclusive=True,
        when=[RulePredicate(key="tash", op="eq", values=["wed"])],
    )
    chosen, skipped = rule_personas(schema, rule, AS_OF, personas, seed=1, limit=8)
    assert skipped is None and chosen and all(coherent(item.persona) for item in chosen)


def test_same_as_conflicts_keep_both_fields_and_prefer_pairs_not_yet_covered():
    schema = ProfileSchema.model_validate({
        "fields": [
            {"key": "status", "label": "סטטוס", "type": "enum", "values": ["נשוי", "גרוש", "רווק"]},
            {"key": "tash", "label": "סטטוס תש", "type": "enum", "values": ["נשוי בפועל", "ידוע בציבור", "פרוד", "עקד"]},
            {"key": "kind", "label": "סוג", "type": "enum", "values": ["חובה", "קבע", "מילואים"]},
        ],
        "constraints": [{
            "kind": "same_as", "field": "tash", "other": "status",
            "mapping": {"נשוי בפועל": ["נשוי"], "ידוע בציבור": ["נשוי"], "פרוד": ["גרוש", "נשוי"]},
        }],
    })
    personas, _ = synthesize_personas(schema, AS_OF)
    assert all("status" in persona.profile and "tash" in persona.profile for persona in personas)
    allowed = schema.constraints[0].mapping
    assert all(persona.profile["status"] in allowed.get(persona.profile["tash"], [persona.profile["status"]]) for persona in personas)
    again, _ = synthesize_personas(schema, AS_OF)
    assert [persona.id for persona in again] == [persona.id for persona in personas]
    assert {persona.profile["status"] for persona in personas if persona.profile["tash"] == "פרוד"} == {"גרוש", "נשוי"}  # both agreeing values are used
