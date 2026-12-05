"""Tests of the profile schema: loading and validation, profile checks without values, derived fields."""
import datetime as dt
import json
from pathlib import Path

import pytest

from chatbot_eval import cli
from chatbot_eval.profiles import (
    ProfileSchema, apply_constraints, derive, display_value, label_warnings, load_profile_schema, missing_keys, profile_errors, profile_value,
    render_user_info, schema_errors, schema_fingerprint, unknown_keys, unlisted_value_keys, user_label,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "profile_schema.example.toml"


def _schema(**extra) -> ProfileSchema:
    data = {
        "fields": [
            {"key": "service.type", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
            {"key": "status", "label": "מצב משפחתי", "type": "enum", "values": ["רווק", "נשוי"], "open_values": True},
            {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
            {"key": "discharge", "label": "תאריך שחרור", "type": "date"},
            {"key": "pn", "label": "מספר מזהה", "type": "id", "sensitivity": "identifier", "use": "identifier_only"},
        ],
        "derived": [
            {"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since"},
            {"key": "since", "label": "חודשים", "source": "discharge", "derivation": "months_since"},
            {"key": "until", "label": "ימים", "source": "discharge", "derivation": "days_until"},
        ],
    }
    data.update(extra)
    return ProfileSchema.model_validate(data)


def test_example_schema_loads_and_keeps_identifiers_out_of_conditions():
    schema = load_profile_schema(EXAMPLE)
    identifiers = {item.key for item in schema.fields if item.sensitivity == "identifier"}
    assert identifiers == {"firstName", "lastName", "id"}
    assert not identifiers & set(schema.condition_keys())
    assert {"gender", "religion", "tashFamilyStatus", "serviceType", "age"} <= set(schema.condition_keys())
    # The platform does not send these yet, so nothing may condition on them.
    assert not {"releaseDate", "endMandatoryService"} & set(schema.condition_keys())


@pytest.mark.parametrize("field, message", [
    ({"key": "pn", "label": "x", "type": "id"}, "sensitivity 'identifier'"),
    ({"key": "n", "label": "x", "type": "text", "sensitivity": "identifier"}, "cannot be conditions"),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a"]}, "at least two"),
    ({"key": "t", "label": "x", "type": "text", "values": ["a", "b"]}, "only enum"),
    ({"key": "d", "label": "x", "type": "date", "date_format": "%Y"}, "round-trip"),
    ({"key": " k", "label": "x", "type": "bool"}, "surrounding spaces"),
    ({"key": "a..b", "label": "x", "type": "bool"}, "empty dotted parts"),
])
def test_schema_errors_name_each_problem(field, message):
    schema = ProfileSchema.model_validate({"fields": [field]})
    assert any(message in error for error in schema_errors(schema))


def test_duplicate_keys_and_bad_derived_sources_are_rejected(tmp_path):
    path = tmp_path / "schema.json"
    path.write_text(json.dumps({
        "fields": [{"key": "a", "label": "x", "type": "bool"}, {"key": "a", "label": "y", "type": "bool"}],
        "derived": [{"key": "b", "label": "z", "source": "a", "derivation": "days_since"}],
    }), encoding="utf-8")
    with pytest.raises(ValueError) as info:
        load_profile_schema(path)
    assert "defined more than once" in str(info.value) and "must be a date field" in str(info.value)


def test_unknown_type_is_a_load_error(tmp_path):
    path = tmp_path / "schema.toml"
    path.write_text('[[fields]]\nkey = "a"\nlabel = "x"\ntype = "color"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="fields.0.type"):
        load_profile_schema(path)


def test_profile_errors_never_include_values():
    schema = _schema()
    profile = {"service": {"type": "סודי-ערך"}, "birth": "2004-05-20", "discharge": "2026-12-01", "pn": True}
    errors = profile_errors(schema, profile)
    assert errors == [
        "service.type: not one of the schema's values",
        "birth: not a date in format %d/%m/%Y",
        "pn: wrong type for id",
    ]
    assert not any("סודי" in error or "2004" in error for error in errors)


def test_open_enum_accepts_unlisted_values_and_reports_the_field():
    schema = _schema()
    profile = {"status": "ידוע בציבור", "service": {"type": "קבע"}, "other": {"x": 1}}
    assert profile_errors(schema, profile) == []
    assert unlisted_value_keys(schema, profile) == ["status"]
    assert profile_value(profile, "service.type") == "קבע"
    assert unknown_keys(schema, profile) == ["other"]
    assert missing_keys(schema, profile) == ["birth", "discharge", "pn"]


def test_derived_fields_count_completed_units_at_the_pinned_date():
    schema = _schema()
    profile = {"birth": "21/05/2004", "discharge": "2026-12-01"}
    assert derive(schema, profile, dt.date(2026, 5, 20)) == {"age": 21, "since": -7, "until": 195}
    assert derive(schema, profile, dt.date(2026, 5, 21))["age"] == 22
    assert derive(schema, {"birth": "bad"}, dt.date(2026, 1, 1)) == {"age": None, "since": None, "until": None}


def test_fingerprint_changes_with_the_schema_only():
    assert schema_fingerprint(_schema()) == schema_fingerprint(_schema())
    changed = _schema()
    changed.fields[0].values.append("מילואים")
    assert schema_fingerprint(changed) != schema_fingerprint(_schema())


def test_profile_check_command_prints_field_names_and_fails_on_problems(tmp_path, capsys):
    profile = tmp_path / "synthetic.json"
    profile.write_text(json.dumps({"gender": "נקבה", "birthDate": "01/12/2004", "tashFamilyStatus": "רווקה"}), encoding="utf-8")
    assert cli.main(["profile-check", "--schema", str(EXAMPLE)]) == 0
    code = cli.main(["profile-check", "--schema", str(EXAMPLE), "--profile", str(profile), "--as-of", "2026-10-27"])
    out = capsys.readouterr().out
    assert code == 1
    assert "birthDate: not a date" in out and "tashFamilyStatus" in out
    assert "01/12/2004" not in out and "רווקה" not in out


def test_platform_enum_objects_yield_their_description():
    schema = _schema()
    profile = {"service": {"type": {"code": "2", "description": "קבע"}}}
    assert profile_value(profile, "service.type") == "קבע"
    assert profile_errors(schema, profile) == []


def test_render_user_info_matches_the_platform_line_and_skips_excluded_fields():
    schema = _schema()
    schema.fields[4].use = "excluded"
    profile = {"pn": "000000000", "status": "נשוי", "service": {"type": {"code": "1", "description": "חובה"}}}
    assert render_user_info(schema, profile) == "סוג שירות: חובה, מצב משפחתי: נשוי"
    assert render_user_info(schema, {}) is None


@pytest.mark.parametrize("field, message", [
    ({"key": "d", "label": "x", "type": "date", "sample_values": ["31/12/2000"]}, "dates in date_format"),
    ({"key": "n", "label": "x", "type": "number", "sample_values": ["3"]}, "must be numbers"),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "sample_values": ["a"]}, "only date and number"),
])
def test_sample_values_are_validated(field, message):
    schema = ProfileSchema.model_validate({"fields": [field]})
    assert any(message in error for error in schema_errors(schema))


def test_derived_sample_values_cannot_duplicate_or_go_negative():
    schema = _schema()
    schema.fields[2].sample_values = ["01/01/2000"]
    schema.derived[0].sample_values = [-1]
    errors = schema_errors(schema)
    assert any("not both" in error for error in errors)
    assert any("cannot be negative" in error for error in errors)


@pytest.mark.parametrize("field, message", [
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "aliases": {"c": ["w"]}}, "not one of the values"),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "aliases": {"a": [" "]}}, "must be nonempty"),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "aliases": {"a": ["w"], "b": ["w"]}}, "given to both"),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "aliases": {"a": ["b"]}}, "itself a value"),
    ({"key": "t", "label": "x", "type": "bool", "aliases": {"a": ["w"]}}, "only enum fields take aliases"),
    ({"key": "t", "label": "x", "type": "bool", "label_aliases": [""]}, "label_aliases must be nonempty"),
])
def test_aliases_are_validated(field, message):
    schema = ProfileSchema.model_validate({"fields": [field]})
    assert any(message in error for error in schema_errors(schema))


@pytest.mark.parametrize("field, message", [
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b", "c"], "covered_by": {"c": ["a"]}}, None),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "covered_by": {"z": ["a"]}}, "not one of the values"),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "covered_by": {"b": ["z"]}}, "names 'z'"),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "covered_by": {"b": []}}, "at least one value"),
    ({"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "covered_by": {"b": ["b"]}}, "by itself"),
    ({"key": "t", "label": "x", "type": "bool", "covered_by": {"a": ["b"]}}, "only enum fields take covered_by"),
])
def test_covered_by_is_validated_and_part_of_the_fingerprint(field, message):
    schema = ProfileSchema.model_validate({"fields": [field]})
    errors = schema_errors(schema)
    assert (not errors) if message is None else any(message in error for error in errors)
    plain = ProfileSchema.model_validate({"fields": [{k: v for k, v in field.items() if k != "covered_by"}]})
    assert schema_fingerprint(plain) != schema_fingerprint(schema)


def test_absent_means_is_validated_and_part_of_the_fingerprint():
    field = {"key": "cert", "label": "תעודה", "type": "date"}
    schema = ProfileSchema.model_validate({"fields": [{**field, "absent_means": "none"}]})
    assert schema_errors(schema) == []
    assert schema_fingerprint(schema) != schema_fingerprint(ProfileSchema.model_validate({"fields": [field]}))
    excluded = ProfileSchema.model_validate({"fields": [{**field, "absent_means": "none", "use": "excluded"}]})
    assert any("absent_means applies only to condition fields" in error for error in schema_errors(excluded))
    with pytest.raises(ValueError):
        ProfileSchema.model_validate({"fields": [{**field, "absent_means": "empty"}]})


def test_a_user_label_replaces_the_label_in_question_text_only_and_is_validated():
    data = {
        "fields": [{"key": "why", "label": "מפרט את הסיבה לסוג השירות", "user_label": " סיבת סוג השירות ", "type": "text"},
                   {"key": "birth", "label": "תאריך לידה", "type": "date"}],
        "derived": [{"key": "age", "label": "גיל במלאות", "user_label": "גיל", "source": "birth", "derivation": "years_since"}],
    }
    schema = ProfileSchema.model_validate(data)
    assert not schema_errors(schema)
    assert user_label(schema.field("why")) == "סיבת סוג השירות" and user_label(schema.derived[0]) == "גיל"
    assert user_label(schema.field("birth")) == "תאריך לידה" and user_label(None, "k") == "k"
    assert render_user_info(schema, {"why": "x"}) == "מפרט את הסיבה לסוג השירות: x"  # the platform's own label
    data["fields"][0]["user_label"] = "   "
    assert any("user_label must be empty or text" in error for error in schema_errors(ProfileSchema.model_validate(data)))
    data["fields"][0].pop("user_label")
    assert schema_fingerprint(ProfileSchema.model_validate(data)) != schema_fingerprint(schema)


def test_aliases_are_part_of_the_schema_fingerprint():
    plain = {"fields": [{"key": "e", "label": "x", "type": "enum", "values": ["a", "b"]}]}
    aliased = {"fields": [{"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "aliases": {"a": ["w"]}}]}
    assert schema_fingerprint(ProfileSchema.model_validate(plain)) != schema_fingerprint(ProfileSchema.model_validate(aliased))


FAMILY = {
    "fields": [
        {"key": "birth", "label": "תאריך לידה", "type": "date"},
        {"key": "children", "label": "מספר ילדים", "type": "number", "sample_values": [0, 1, 2]},
        {"key": "kid.birth", "label": "תאריך לידת ילד", "type": "date"},
    ],
    "constraints": [
        {"kind": "count_matches_entries", "count": "children", "entries": ["kid.birth"]},
        {"kind": "date_gap", "earlier": "birth", "later": "kid.birth", "min_years": 16},
    ],
}


@pytest.mark.parametrize("constraint, message", [
    ({"kind": "count_matches_entries", "count": "birth", "entries": ["kid.birth"]}, "must be a number field"),
    ({"kind": "count_matches_entries", "count": "children", "entries": ["nope"]}, "entries must name fields"),
    ({"kind": "date_gap", "earlier": "children", "later": "kid.birth", "min_years": 16}, "must be a date field"),
    ({"kind": "date_gap", "earlier": "birth", "later": "birth", "min_years": 16}, "must differ"),
    ({"kind": "date_gap", "earlier": "birth", "later": "kid.birth", "min_years": 0}, "at least 1"),
])
def test_constraints_are_validated(constraint, message):
    schema = ProfileSchema.model_validate({**FAMILY, "constraints": [constraint]})
    assert any(message in error for error in schema_errors(schema))
    assert schema_errors(ProfileSchema.model_validate(FAMILY)) == []


def test_apply_constraints_settles_conflicts_on_the_side_that_is_not_pinned():
    schema = ProfileSchema.model_validate(FAMILY)
    fix = lambda profile, *pinned: apply_constraints(schema, profile, set(pinned))
    # no children: the child's fields go; a child's date raises a zero count to one
    assert fix({"children": 0, "kid.birth": "2020-01-01"}, "children") == {"children": 0}
    assert fix({"children": 0, "kid.birth": "2020-01-01"}, "kid.birth")["children"] == 1
    assert fix({"children": 2, "kid.birth": "2020-01-01"}, "children") == {"children": 2, "kid.birth": "2020-01-01"}
    # a child needs a parent at least 16 years older, by moving whichever date is not pinned
    young = {"birth": "2000-06-01", "kid.birth": "2010-01-01"}
    assert fix(young, "birth")["kid.birth"] >= "2016-06-01" and fix(young, "birth")["birth"] == "2000-06-01"
    assert fix(young, "kid.birth")["birth"] <= "1994-01-01" and fix(young, "kid.birth")["kid.birth"] == "2010-01-01"
    # both pinned: the pair cannot exist, so the child's date is dropped
    assert "kid.birth" not in fix(young, "birth", "kid.birth")
    # absent fields are never invented
    assert fix({"birth": "2000-06-01"}) == {"birth": "2000-06-01"}


AS_OF = dt.date(2026, 10, 27)
MIN_AGE = {
    "fields": [
        {"key": "birth", "label": "תאריך לידה", "type": "date"},
        {"key": "status", "label": "מצב משפחתי", "type": "enum", "values": ["single", "married", "divorced"]},
        {"key": "wed", "label": "נשוי", "type": "bool"},
        {"key": "children", "label": "מספר ילדים", "type": "number", "sample_values": [0, 1, 2]},
        {"key": "kid.birth", "label": "תאריך לידת ילד", "type": "date"},
    ],
    "constraints": [
        {"kind": "min_age", "birth": "birth", "field": "status", "values": ["married", "divorced"], "min_years": 18},
        {"kind": "min_age", "birth": "birth", "field": "wed", "values": ["true"], "min_years": 18},
        {"kind": "min_age", "birth": "birth", "field": "children", "at_least": 1, "min_years": 17},
        {"kind": "count_matches_entries", "count": "children", "entries": ["kid.birth"]},
    ],
}


@pytest.mark.parametrize("constraint, message", [
    ({"kind": "min_age", "birth": "status", "field": "children", "at_least": 1, "min_years": 17}, "birth 'status' must be a date field"),
    ({"kind": "min_age", "birth": "birth", "field": "kid.birth", "at_least": 1, "min_years": 17}, "must be an enum, bool or number field"),
    ({"kind": "min_age", "birth": "birth", "field": "status", "values": ["widowed"], "min_years": 18}, "not one of the values"),
    ({"kind": "min_age", "birth": "birth", "field": "status", "min_years": 18}, "needs `values`"),
    ({"kind": "min_age", "birth": "birth", "field": "children", "values": ["1"], "min_years": 18}, "needs `at_least`"),
    ({"kind": "min_age", "birth": "birth", "field": "wed", "values": ["yes"], "min_years": 18}, "true or false"),
    ({"kind": "min_age", "birth": "birth", "field": "status", "values": ["married"], "at_least": 1, "min_years": 18}, "either `values` or `at_least`"),
    ({"kind": "min_age", "birth": "birth", "field": "status", "values": ["married"], "min_years": 0}, "at least 1"),
])
def test_min_age_constraints_are_validated(constraint, message):
    schema = ProfileSchema.model_validate({**MIN_AGE, "constraints": [constraint]})
    assert any(message in error for error in schema_errors(schema)), schema_errors(schema)
    assert schema_errors(ProfileSchema.model_validate(MIN_AGE)) == []


def test_min_age_moves_the_birth_date_or_the_other_field_and_drops_a_pinned_pair():
    schema = ProfileSchema.model_validate(MIN_AGE)
    fix = lambda profile, *pinned: apply_constraints(schema, profile, set(pinned), as_of=AS_OF)
    young = {"birth": "2015-01-01", "status": "married"}  # 11 years old
    older = fix(young, "status")  # status is the point of the persona: the person is made older
    assert older["status"] == "married" and older["birth"] <= "2008-10-27"
    other = fix(young, "birth")  # the age is the point: the status becomes one the age allows
    assert other == {"birth": "2015-01-01", "status": "single"}
    assert fix(young, "birth", "status") == {"birth": "2015-01-01"}  # both pinned: the pair cannot exist
    assert fix({"birth": "2008-10-27", "status": "married"}) == {"birth": "2008-10-27", "status": "married"}  # 18 today
    assert fix({"birth": "2008-10-28", "status": "married"}, "birth")["status"] == "single"  # one day short
    assert fix({"birth": "2015-01-01", "wed": True}, "birth")["wed"] is False
    assert fix({"birth": "2015-01-01", "wed": False}, "birth")["wed"] is False
    assert fix({"birth": "2015-01-01", "status": "single"}) == {"birth": "2015-01-01", "status": "single"}
    assert fix({"status": "married"}, "status") == {"status": "married"}  # a missing date is never invented
    # a number: 2 children need a parent of 17 or more; the count falls to 0 and the child's date goes with it
    kids = fix({"birth": "2015-01-01", "children": 2, "kid.birth": "2025-01-01"}, "birth")
    assert kids == {"birth": "2015-01-01", "children": 0}
    assert fix({"birth": "2015-01-01", "children": 2}, "children")["birth"] <= "2009-10-27"
    with pytest.raises(ValueError, match="as_of"):
        apply_constraints(schema, young)


def test_example_schema_carries_aliases():
    schema = load_profile_schema(EXAMPLE)
    assert schema.field("religion").aliases and schema.field("gender").aliases


SERVICE = {
    "fields": [
        {"key": "birth", "label": "תאריך לידה", "type": "date"},
        {"key": "service", "label": "סוג שירות", "type": "enum", "values": ["compulsory", "permanent", "exempt", "deferral"]},
        {"key": "reserve", "label": "משרת מילואים", "type": "bool"},
        {"key": "rank", "label": "דרגה", "type": "number"},
        {"key": "recruit", "label": "תאריך גיוס", "type": "date"},
        {"key": "unit", "label": "יחידה", "type": "text"},
    ],
    "constraints": [
        {"kind": "date_gap", "earlier": "birth", "later": "recruit", "min_years": 18},
        {"kind": "absent_when", "field": "service", "values": ["exempt", "deferral"], "absent": ["recruit", "unit"]},
    ],
}


@pytest.mark.parametrize("constraint, message", [
    ({"kind": "absent_when", "field": "nope", "values": ["exempt"], "absent": ["recruit"]}, "must be an enum, bool or number field"),
    ({"kind": "absent_when", "field": "service", "values": ["gone"], "absent": ["recruit"]}, "not one of the values"),
    ({"kind": "absent_when", "field": "service", "absent": ["recruit"]}, "needs `values`"),
    ({"kind": "absent_when", "field": "rank", "values": ["1"], "absent": ["recruit"]}, "needs `at_least`"),
    ({"kind": "absent_when", "field": "reserve", "values": ["yes"], "absent": ["recruit"]}, "true or false"),
    ({"kind": "absent_when", "field": "service", "values": ["exempt"], "absent": []}, "`absent` must name"),
    ({"kind": "absent_when", "field": "service", "values": ["exempt"], "absent": ["nope"]}, "`absent` must name"),
    ({"kind": "absent_when", "field": "service", "values": ["exempt"], "absent": ["service"]}, "cannot also be in `absent`"),
])
def test_absent_when_constraints_are_validated(constraint, message):
    schema = ProfileSchema.model_validate({**SERVICE, "constraints": [constraint]})
    assert any(message in error for error in schema_errors(schema)), schema_errors(schema)
    assert schema_errors(ProfileSchema.model_validate(SERVICE)) == []


def test_absent_when_drops_the_dependent_fields_or_changes_the_controlling_one():
    schema = ProfileSchema.model_validate(SERVICE)
    fix = lambda profile, *pinned: apply_constraints(schema, profile, set(pinned), as_of=AS_OF)
    exempt = {"birth": "1990-01-01", "service": "exempt", "recruit": "2010-01-01", "unit": "x"}
    assert fix(exempt) == {"birth": "1990-01-01", "service": "exempt"}  # nothing pinned: the dependent fields go
    assert fix(exempt, "service") == {"birth": "1990-01-01", "service": "exempt"}  # the service type is the point
    other = fix(exempt, "recruit")  # the date is the point: the service type becomes one that has a date
    assert other["recruit"] == "2010-01-01" and other["service"] in {"compulsory", "permanent"} and other["unit"] == "x"
    assert "recruit" not in fix(exempt, "service", "recruit")  # both pinned: the pair cannot exist
    permanent = {"birth": "1990-01-01", "service": "permanent", "recruit": "2010-01-01"}
    assert fix(permanent) == permanent and fix({"service": "exempt"}, "service") == {"service": "exempt"}  # nothing invented
    assert fix({"birth": "1990-01-01", "service": "exempt", "recruit": "2010-01-01"}, "recruit", "birth")["service"] != "exempt"


def test_date_gap_between_birth_and_a_service_date_moves_the_unpinned_side():
    schema = ProfileSchema.model_validate(SERVICE)
    child = {"birth": "2010-01-01", "service": "compulsory", "recruit": "2012-01-01"}  # recruited at 2
    fixed = apply_constraints(schema, child, {"birth"}, AS_OF)
    assert fixed["recruit"] >= "2028-01-01" and fixed["birth"] == "2010-01-01"
    assert apply_constraints(schema, child, {"recruit"}, AS_OF)["birth"] <= "1994-01-01"
    assert "recruit" not in apply_constraints(schema, child, {"birth", "recruit"}, AS_OF)


def test_example_schema_documents_the_service_date_constraints():
    text = EXAMPLE.read_text(encoding="utf-8")
    assert all(kind in text for kind in ("absent_when", "date_gap", "date_state", "date_order", "same_as"))


TWO_STATUS_FIELDS = {
    "fields": [
        {"key": "status", "label": "מצב משפחתי", "type": "enum", "values": ["single", "married", "divorced"]},
        {"key": "tash", "label": "מצב משפחתי בתש\"מ", "type": "enum", "values": ["bachelor", "wed", "split", "widowed"]},
        {"key": "reserve", "label": "משרת מילואים", "type": "bool"},
    ],
    "constraints": [{
        "kind": "same_as", "field": "status", "other": "tash",
        "mapping": {"single": ["bachelor"], "married": ["wed"], "divorced": ["split", "widowed"]},
    }],
}


@pytest.mark.parametrize("change, message", [
    ({"field": "nope"}, "must be an enum field"),
    ({"other": "reserve"}, "must be an enum field"),
    ({"other": "status"}, "must differ"),
    ({"mapping": {}}, "`mapping` must name"),
    ({"mapping": {"gone": ["wed"]}}, "not one of the values of 'status'"),
    ({"mapping": {"single": ["gone"]}}, "not one of the values of 'tash'"),
    ({"mapping": {"single": []}}, "at least one value"),
])
def test_same_as_constraints_are_validated(change, message):
    constraint = {**TWO_STATUS_FIELDS["constraints"][0], **change}
    schema = ProfileSchema.model_validate({**TWO_STATUS_FIELDS, "constraints": [constraint]})
    assert any(message in error for error in schema_errors(schema)), schema_errors(schema)
    assert schema_errors(ProfileSchema.model_validate(TWO_STATUS_FIELDS)) == []


def test_same_as_keeps_two_fields_that_describe_one_thing_consistent():
    # Round 4 live (corpus A): a general family status and a second family-status field contradicted each other.
    schema = ProfileSchema.model_validate(TWO_STATUS_FIELDS)
    fix = lambda profile, *pinned: apply_constraints(schema, profile, set(pinned), as_of=AS_OF)
    clash = {"status": "married", "tash": "bachelor"}
    assert fix({"status": "married", "tash": "wed"}) == {"status": "married", "tash": "wed"}
    assert fix(clash, "status") == {"status": "married", "tash": "wed"}  # the other field gives way
    assert fix(clash, "tash") == {"status": "single", "tash": "bachelor"}  # the first value that allows it
    assert fix(clash, "status", "tash") == {"status": "married", "tash": "wed"}  # both pinned: `other` is given an agreeing value (D65)
    assert fix({"status": "divorced", "tash": "bachelor"}, "status", "tash") == {"status": "divorced", "tash": "split"}
    assert fix({"status": "divorced", "tash": "wed"}, "tash")["status"] == "married"
    assert fix({"status": "married"}, "status") == {"status": "married"}  # nothing invented
    assert fix({"tash": "split", "reserve": True}, "tash") == {"tash": "split", "reserve": True}


def test_positive_aliases_are_for_number_fields_and_leave_the_fingerprint_alone():
    """They only feed the quote check, which runs on every load, so editing them must not re-extract (D71)."""
    number = {"key": "kids", "label": "מספר ילדים", "type": "number"}
    plain = ProfileSchema.model_validate({"fields": [number]})
    aliased = ProfileSchema.model_validate({"fields": [{**number, "positive_aliases": ["הורה"]}]})
    assert schema_errors(aliased) == [] and schema_fingerprint(aliased) == schema_fingerprint(plain)
    on_enum = ProfileSchema.model_validate({"fields": [
        {"key": "e", "label": "x", "type": "enum", "values": ["a", "b"], "positive_aliases": ["w"]}]})
    assert any("positive_aliases applies only to number fields" in error for error in schema_errors(on_enum))
    blank = ProfileSchema.model_validate({"fields": [{**number, "positive_aliases": [" "]}]})
    assert any("positive_aliases must be nonempty words" in error for error in schema_errors(blank))


SERVICE_END = {
    "fields": [
        {"key": "birth", "label": "תאריך לידה", "type": "date"},
        {"key": "service", "label": "סוג שירות", "type": "enum", "values": ["compulsory", "career_terms", "exempt"]},
        {"key": "end", "label": "תאריך שחרור חובה", "type": "date"},
        {"key": "release", "label": "תאריך שחרור", "type": "date"},
    ],
    "constraints": [
        {"kind": "date_state", "field": "service", "values": ["compulsory"], "date": "end", "state": "not_passed"},
        {"kind": "date_order", "earlier": "end", "later": "release"},
        {"kind": "absent_when", "field": "service", "values": ["exempt"], "absent": ["end", "release"]},
        {"kind": "date_gap", "earlier": "birth", "later": "end", "min_years": 19},
    ],
}


@pytest.mark.parametrize("constraint, message", [
    ({"kind": "date_state", "field": "nope", "values": ["compulsory"], "date": "end", "state": "passed"}, "must be an enum, bool or number field"),
    ({"kind": "date_state", "field": "service", "values": ["gone"], "date": "end", "state": "passed"}, "not one of the values"),
    ({"kind": "date_state", "field": "service", "date": "end", "state": "passed"}, "needs `values`"),
    ({"kind": "date_state", "field": "service", "values": ["compulsory"], "date": "service", "state": "passed"}, "must be a date field"),
    ({"kind": "date_state", "field": "service", "values": ["compulsory"], "date": "nope", "state": "passed"}, "must be a date field"),
    ({"kind": "date_order", "earlier": "end", "later": "end"}, "earlier and later must differ"),
    ({"kind": "date_order", "earlier": "end", "later": "service"}, "later 'service' must be a date field"),
])
def test_date_state_and_date_order_constraints_are_validated(constraint, message):
    schema = ProfileSchema.model_validate({**SERVICE_END, "constraints": [constraint]})
    assert any(message in error for error in schema_errors(schema)), schema_errors(schema)
    assert schema_errors(ProfileSchema.model_validate(SERVICE_END)) == []
    with pytest.raises(ValueError, match="date_state"):
        apply_constraints(ProfileSchema.model_validate(SERVICE_END), {"service": "compulsory"})


def test_a_service_that_is_still_running_has_an_end_date_that_has_not_passed():
    """Round 6b, corpus A: a persona with service type "חובה" and a compulsory-service end date in the past."""
    schema = ProfileSchema.model_validate(SERVICE_END)
    fix = lambda profile, *pinned: apply_constraints(schema, profile, set(pinned), as_of=AS_OF)
    base = {"birth": "1990-01-01", "service": "compulsory", "end": "2020-01-01"}
    other = fix(base, "end")  # the date is the point: the service type becomes one that may have ended
    assert other["end"] == "2020-01-01" and other["service"] == "career_terms"
    moved = fix(base, "service")  # the service type is the point: the date moves to the future
    assert moved["service"] == "compulsory" and moved["end"] > AS_OF.isoformat()
    assert "end" not in fix(base, "service", "end")  # both pinned: the pair cannot exist
    assert fix({**base, "end": "2099-01-01"}, "end") == {**base, "end": "2099-01-01"}  # not passed: nothing to repair
    assert fix({"birth": "1990-01-01", "service": "compulsory"}, "service") == {"birth": "1990-01-01", "service": "compulsory"}  # nothing invented
    ended = ProfileSchema.model_validate({**SERVICE_END, "constraints": [{**SERVICE_END["constraints"][0], "state": "passed"}]})
    assert apply_constraints(ended, {**base, "end": "2099-01-01"}, {"service"}, AS_OF)["end"] < AS_OF.isoformat()
    on_the_day = {**base, "end": AS_OF.isoformat()}
    assert fix(on_the_day, "end") == on_the_day  # the as-of day itself has not passed


def test_repairs_that_trigger_each_other_settle_in_a_few_passes():
    """An exempt persona given an end date becomes compulsory (absent_when), then, the date being past, a career-terms one."""
    schema = ProfileSchema.model_validate(SERVICE_END)
    fixed = apply_constraints(schema, {"birth": "1990-01-01", "service": "exempt", "end": "2020-01-01"}, {"end"}, AS_OF)
    assert fixed["service"] == "career_terms" and fixed["end"] == "2020-01-01"
    young = apply_constraints(schema, {"birth": "2008-05-03", "service": "career_terms", "end": "2026-05-05"}, {"end"}, AS_OF)
    assert young["birth"] <= "2006-05-05"  # service ends at 19 at the earliest: the unpinned birth date gives way


def test_a_release_date_is_not_before_the_end_of_compulsory_service():
    schema = ProfileSchema.model_validate(SERVICE_END)
    fix = lambda profile, *pinned: apply_constraints(schema, profile, set(pinned), as_of=AS_OF)
    early = {"birth": "1990-01-01", "service": "career_terms", "end": "2030-01-01", "release": "2029-01-01"}
    assert fix(early, "end")["release"] == "2030-01-01" and fix(early, "end")["end"] == "2030-01-01"
    assert fix(early, "release")["end"] == "2029-01-01"
    assert "release" not in fix(early, "end", "release")
    assert fix({**early, "release": "2031-01-01"}, "end") == {**early, "release": "2031-01-01"}


def test_a_chain_of_dates_is_settled_from_the_pinned_date_whatever_the_order_of_the_entries():
    """Round 7: a pinned release date pulled the free end date back, and the gap from birth then pushed it forward again."""
    entries = SERVICE_END["constraints"]
    order, gap = entries[1], entries[3]
    profile = {"birth": "2008-05-03", "service": "career_terms", "end": "2028-05-03", "release": "2026-11-08"}
    for constraints in ([order, gap], [gap, order]):
        schema = ProfileSchema.model_validate({**SERVICE_END, "constraints": constraints})
        fixed = apply_constraints(schema, profile, {"release"}, AS_OF)
        assert fixed["release"] == "2026-11-08" and fixed["end"] == "2026-11-08"  # the free end date follows the pinned release
        assert fixed["birth"] <= "2006-11-08"  # and the free birth date follows the end
        pulled = apply_constraints(schema, {**profile, "end": "2020-01-01", "release": "2030-01-01"}, {"end"}, AS_OF)
        assert pulled["end"] == "2020-01-01" and pulled["birth"] <= "2000-12-31" and pulled["release"] == "2030-01-01"


def test_value_labels_name_enum_values_in_hebrew_and_do_not_change_the_cache_identity():
    """D78: the platform's religion field holds English words; questions and answers show Hebrew ones."""
    field = {"key": "religion", "label": "דת", "type": "enum", "values": ["Jewish", "Islamic", "Other"]}
    plain = ProfileSchema.model_validate({"fields": [field]})
    labelled = ProfileSchema.model_validate({"fields": [{**field, "value_labels": {"Jewish": "יהודי", "Islamic": " מוסלמי "}}]})
    assert schema_errors(labelled) == []
    assert schema_fingerprint(labelled) == schema_fingerprint(plain)  # display text only: the cached rules stay valid
    item = labelled.fields[0]
    assert [display_value(item, value) for value in ("Jewish", "Islamic", "Other", "Unlisted")] == ["יהודי", "מוסלמי", "Other", "Unlisted"]
    assert display_value(None, True) == "כן" and display_value(None, 7) == "7"
    assert display_value(ProfileSchema.model_validate({"fields": [{"key": "n", "label": "n", "type": "number"}]}).fields[0], 3) == "3"
    for labels, message in (
        ({"Gone": "x"}, "not one of the values"), ({"Jewish": "  "}, "must be text"),
    ):
        broken = ProfileSchema.model_validate({"fields": [{**field, "value_labels": labels}]})
        assert any(message in error for error in schema_errors(broken)), schema_errors(broken)
    on_a_date = ProfileSchema.model_validate({"fields": [{"key": "d", "label": "תאריך", "type": "date", "value_labels": {"a": "b"}}]})
    assert any("only enum fields take value_labels" in error for error in schema_errors(on_a_date))


def _label_schema(**override) -> ProfileSchema:
    fields = [
        {"key": "child", "label": "ילדים - סטטוס ילד", "user_label": "מצב הילד (בחזקתי, לא בחזקתי, חזקה משותפת...)", "type": "enum",
         "values": ["הילד בחזקתי", "הילד לא בחזקתי", "חזקה משותפת"]},
        {"key": "celiac", "label": "אינדיקציה לצליאק", "type": "enum", "values": ["מאושר", "בתהליך לאישור"]},
        {"key": "shakul", "label": "אינדיקציה לשכול", "type": "enum", "values": ["מאושר", "בתהליך לאישור"]},
        {"key": "prisoner", "label": "אינדיקציית אסיר", "type": "bool"},
        {"key": "atuda", "label": "אינדיקצית עתודאי", "type": "bool"},
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
        {"key": "branch", "label": "סוג יחידה", "type": "enum", "values": ["חי\"ר", "שריון"]},
        {"key": "units", "label": 'מספר שעות (גמו"ש)', "type": "number"},
    ]
    return ProfileSchema.model_validate({"fields": fields, **override})


def test_label_warnings_flag_a_value_list_in_parentheses_and_a_shared_database_word():
    """D85. Round 7: "מצב הילד (בחזקתי, ...)" read like a list of answers; "אינדיקציה ל..." is a database word."""
    warnings = label_warnings(_label_schema())
    flagged = {warning.split(":", 1)[0] for warning in warnings}
    assert flagged == {"child", "celiac", "shakul", "prisoner", "atuda"}
    assert any(w.startswith("child:") and "lists values" in w for w in warnings)
    assert any(w.startswith("celiac:") and "shakul" in w and "database word" in w for w in warnings)
    assert any(w.startswith("prisoner:") and "atuda" in w for w in warnings)  # one stem for אינדיקציית and אינדיקצית
    assert not [w for w in warnings if w.startswith(("kind:", "branch:", "units:"))]  # "סוג" opens two enums with different values
    pair = label_warnings(_label_schema(fields=[  # one of two sharing fields has a user_label: only the other still warns
        {"key": "a", "label": "אינדיקציה לצליאק", "type": "enum", "values": ["מאושר", "בתהליך לאישור"]},
        {"key": "b", "label": "אינדיקציה לשכול", "user_label": "מעמד שכול", "type": "enum", "values": ["מאושר", "בתהליך לאישור"]},
    ]))
    assert [w.split(":", 1)[0] for w in pair] == ["a"] and "b" in pair[0]


def test_label_warnings_read_the_name_a_question_uses_and_a_user_label_clears_them():
    schema = _label_schema()
    for item in schema.fields:
        if item.key == "child":
            item.user_label = "מצב הילד"
        elif item.key in {"celiac", "shakul"}:
            item.user_label = {"celiac": "מעמד צליאק", "shakul": "מעמד שכול"}[item.key]
    # the owner's own words are not second-guessed: "מעמד" now starts two names, and only the unlabelled fields warn
    assert {w.split(":", 1)[0] for w in label_warnings(schema)} == {"prisoner", "atuda"}
    for item in schema.fields:
        if item.key in {"prisoner", "atuda"}:
            item.user_label = {"prisoner": "אסיר", "atuda": "עתודאי"}[item.key]
    assert label_warnings(schema) == []


def test_a_parenthesis_naming_one_of_the_fields_own_values_is_flagged_but_a_unit_or_an_abbreviation_is_not():
    schema = _label_schema()
    schema.fields[0].user_label = ""
    schema.fields[0].label = "סטטוס (חזקה משותפת)"  # one item, but it is one of the field's own values
    assert any(w.startswith("child:") for w in label_warnings(schema))
    schema.fields[0].label = "סטטוס (חודשים)"
    assert not any(w.startswith("child:") for w in label_warnings(schema))


def test_profile_check_prints_label_warnings_without_failing(tmp_path, capsys):
    path = tmp_path / "schema.json"
    path.write_text(_label_schema().model_dump_json(), encoding="utf-8")
    assert cli.main(["profile-check", "--schema", str(path)]) == 0
    out = capsys.readouterr().out
    assert "warning: celiac:" in out and "warning: child:" in out
    assert cli.main(["profile-check", "--schema", str(EXAMPLE)]) == 0
    assert "warning:" not in capsys.readouterr().out


def test_date_state_margin_days_moves_the_repaired_date_and_is_not_part_of_the_fingerprint():
    import datetime as dt

    from chatbot_eval.profiles import apply_constraints

    def schema(margin):
        constraint = {"kind": "date_state", "field": "kind", "values": ["a"], "date": "end", "state": "not_passed", **margin}
        return ProfileSchema.model_validate({
            "fields": [
                {"key": "kind", "label": "סוג", "type": "enum", "values": ["a", "b"]},
                {"key": "end", "label": "סיום", "type": "date"},
            ],
            "constraints": [constraint],
        })

    as_of = dt.date(2026, 11, 1)
    profile = {"kind": "a", "end": "2026-01-01"}  # the end has passed although the service is running
    default = apply_constraints(schema({}), profile, {"kind"}, as_of)
    wide = apply_constraints(schema({"margin_days": 400}), profile, {"kind"}, as_of)
    assert default["end"] == (as_of + dt.timedelta(days=180)).isoformat()
    assert wide["end"] == (as_of + dt.timedelta(days=400)).isoformat()
    assert schema_fingerprint(schema({})) == schema_fingerprint(schema({"margin_days": 400}))
    assert any("margin_days" in message for message in schema_errors(schema({"margin_days": 0})))
