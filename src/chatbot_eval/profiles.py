"""Profile schema: the personal-data fields a chatbot sees about its user, described as data.

The schema lists each field the chatbot receives in its profile JSON (key, Hebrew label, group,
type, allowed values, sensitivity and role), plus derived fields such as age or months since
discharge that documents condition on. Adding a field is a schema edit, not a code change; later
stages (rule extraction, synthetic personas, personal questions) read only the schema.

Usage: `load_profile_schema(path)` reads TOML or JSON and raises `ValueError` listing every problem;
`profile_errors(schema, profile)` checks a profile dict without echoing its values (with
`missing_keys`, `unknown_keys` and `unlisted_value_keys` for the rest of a field-by-field check);
`derive(schema, profile, as_of)` computes the derived fields against a pinned date;
`render_user_info(schema, profile)` writes the "label: value, ..." line the chatbot platform puts in
its system prompt; `schema_fingerprint(schema)` is the cache identity of the schema; `label_warnings(schema)` advises on
names that will read badly in a question (D85).

Contracts: no LLM and no I/O beyond reading the schema file. Keys are the chatbot platform's own keys;
a dotted key (`service.type`) addresses a nested object. Identifier fields (names, ID numbers) can
never be conditions. Optional `[[population]]` conditions say who the chatbot serves: every user meets them (D116). Optional `aliases` (enum value -> words the documents use) and `label_aliases`
(other words for a field) feed rule extraction; `[[constraints]]` (`count_matches_entries`,
`date_gap`, `date_order`, `date_state`, `min_age`, `absent_when`, `same_as`) keep synthetic personas believable (`apply_constraints`). Error messages name fields, never
values, so a real profile checked locally does not leak into logs.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, ValidationError

from .hebrew_text import rough_stem

FieldType = Literal["enum", "date", "bool", "number", "text", "id"]
FieldUse = Literal["condition", "identifier_only", "excluded"]
Sensitivity = Literal["ordinary", "special_category", "identifier"]
Derivation = Literal["years_since", "months_since", "days_since", "days_until"]
_MISSING = object()


class ProfileField(BaseModel):
    key: str
    label: str
    group: str = ""
    type: FieldType
    values: list[str] = Field(default_factory=list, description="Allowed values of an enum field")
    # The chatbot may hold values outside `values` (an unconfirmed list); personas still use only
    # the listed ones, but a profile with another value is not an error.
    open_values: bool = False
    sensitivity: Sensitivity = "ordinary"
    use: FieldUse = "condition"
    date_format: str = "%Y-%m-%d"
    # Values synthetic personas may take for a date or number field (dates in `date_format`); enum
    # and bool fields use their whole domain. A field with neither is left out of personas.
    sample_values: list[str | int | float] = Field(default_factory=list)
    # Words the documents use for an enum value or for the field itself when they differ from the
    # platform's (value "Islamic" is written "מוסלמי"; the field "אינדיקציית אסיר" is written "אסיר").
    # Rule extraction checks that a quote names a condition with them and lists them in its prompt;
    # predicates and personas still use only `values` and the label.
    aliases: dict[str, list[str]] = Field(default_factory=dict, description="Enum value -> other words for it")
    label_aliases: list[str] = Field(default_factory=list, description="Other words for the field itself")
    # Number fields only: words that state the count is at least 1 without a number ("הורה" for a number of
    # children). The quote check takes one of them for gte 1 / gt 0 on this field (D71). They never reach the
    # rule prompt, so they are left out of the schema fingerprint (`schema_fingerprint`).
    positive_aliases: list[str] = Field(default_factory=list, description="Number only: words that state at least 1")
    # What the field holds and what it can decide, in the database's words (D59). Rule extraction shows
    # it beside the label, so a concept the documents name ("lone soldier") is expressed through the
    # field that determines it before it is given up as unexpressed.
    description: str = ""
    # Enum only: value -> the values a rule written for one of them usually also covers ({"מילואים בת קבע":
    # ["קבע"]}: a rule on "קבע" probably reaches the first value too). A persona holding such a value is
    # never a counterexample to a rule that names the covering value, and never an "applies" persona for
    # it: the documents do not say (D61).
    covered_by: dict[str, list[str]] = Field(default_factory=dict, description="Enum value -> values whose rules usually cover it")
    # How a person would name the field in a question, when `label` is the database's description of it
    # ("מפרט את הסיבה לסוג השירות"). Used in the question, clarify and answer text, never in the profile
    # line the platform renders (`label` is what the platform shows) (D64).
    user_label: str = ""
    # Enum only: value -> the Hebrew words that name it in question and answer text, for a platform that sends
    # English descriptions ("Islamic" is shown as "מוסלמי"). Never used in the profile line the platform renders,
    # in the cached rule candidates or in the quote check (`aliases` does that), so it is left out of the schema
    # fingerprint like `positive_aliases`. A value without an entry is shown as it is (D78).
    value_labels: dict[str, str] = Field(default_factory=dict, description="Enum value -> Hebrew display words")
    # What an absent value of the field means. "unknown" (the default): the platform did not send it, so a
    # condition on it is undecided and the chatbot should ask. "none": the platform leaves it empty exactly
    # when there is no such record (no valid certificate, no date of death), so absence is a known answer:
    # a condition on it fails, apart from `ne`/`not_in`, which hold (D66).
    absent_means: Literal["unknown", "none"] = "unknown"
    # Number fields: the unit a value is read in ("%", "חודשים"), appended where the value is shown in a reference
    # answer ("אחוז הנכות: 100%"), never in the profile line the platform renders; left out of the schema
    # fingerprint like `value_labels` (D105).
    # "singular|plural" ("חודש|חודשים") takes the first form for exactly 1 and the second for any other number (D111).
    unit: str = ""


class DerivedField(BaseModel):
    key: str
    label: str
    source: str = Field(description="Key of the date field this is computed from")
    derivation: Derivation
    # Values personas may take (e.g. ages); personas set the source date so the field has that value.
    sample_values: list[int] = Field(default_factory=list)
    label_aliases: list[str] = Field(default_factory=list, description="Other words for the field itself")
    user_label: str = ""  # as on ProfileField (D64)
    unit: str = ""  # as on ProfileField (D105)


def display_value(item: ProfileField | None, value: Any) -> str:
    """The text to show for a field's value in a Hebrew question or answer: the enum's `value_labels` entry, a flag as כן/לא, else the value."""
    if item is not None and item.type == "enum" and isinstance(value, str):
        return item.value_labels.get(value.strip(), "").strip() or value
    if isinstance(value, bool):
        return "כן" if value else "לא"
    if item is not None and item.type == "bool" and isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return "כן" if value.strip().lower() == "true" else "לא"  # a rule's predicate value for a flag (D86)
    return str(value)


def shown_value(item: ProfileField | DerivedField | None, value: Any, date_format: str = "") -> str:
    """`display_value` with the field's unit after a number ("100%", "12 חודשים"): the text of a reference answer (D105).

    A unit that starts with a letter or digit is set off by a space, one that starts with a sign ("%") is not; a unit
    written "singular|plural" ("חודש|חודשים") uses the singular for exactly 1 (D111). A date
    field's value, in the profile's own `date_format` or as a rule's ISO `YYYY-MM-DD`, is rewritten with `date_format`
    when one is given (D111); a value that is not a date stays as it is. The drafting prompt keeps the bare
    `display_value`, so neither a unit nor a date format ever re-drafts a question.
    """
    if date_format and isinstance(item, ProfileField) and item.type == "date" and isinstance(value, str):
        day = _parse_date(item, value)
        if day is None:
            try:
                day = dt.date.fromisoformat(value.strip())
            except ValueError:
                day = None
        if day is not None:
            return day.strftime(date_format)
    shown = display_value(item if isinstance(item, ProfileField) else None, value)
    unit = (item.unit if item is not None else "").strip()
    numeric = isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().lstrip("-").replace(".", "", 1).isdigit())
    if not unit or isinstance(value, bool) or not numeric:
        return shown
    if "|" in unit:
        one, many = unit.split("|", 1)
        unit = one if float(value) == 1 else many
    return f"{shown} {unit}" if unit[0].isalnum() else f"{shown}{unit}"


def no_record(schema: ProfileSchema, key: str, profile: dict) -> bool:
    """Whether `key` (a field, or a derived field through its source) is absent and its absence means "no such record"."""
    derived = next((item for item in schema.derived if item.key == key), None)
    item = schema.field(derived.source if derived else key)
    return item is not None and item.use == "condition" and item.absent_means == "none" and profile_value(profile, item.key) is None


def user_label(item: ProfileField | DerivedField | None, fallback: str = "") -> str:
    """The name of the field to use in question text: its `user_label`, else its `label`, else `fallback`."""
    if item is None:
        return fallback
    return item.user_label.strip() or item.label


class CountConstraint(BaseModel):
    """A count field (`numberOfChildren`) and the entry fields that describe one of the counted items.

    A profile holds one entry, so the count is 0 exactly when no entry field is present: a persona with
    a child's birth date has at least one child, one with no children has no child fields.
    """
    kind: Literal["count_matches_entries"]
    count: str
    entries: list[str]


class GapConstraint(BaseModel):
    """The `later` date must fall at least `min_years` after the `earlier` date (a child after its parent)."""
    kind: Literal["date_gap"]
    earlier: str
    later: str
    min_years: int


class MinAgeConstraint(BaseModel):
    """A person whose `field` holds one of `values` (enum, or bool as "true"/"false") or at least `at_least`
    (number) is at least `min_years` old by the `birth` date: a married persona or a parent is not a child."""
    kind: Literal["min_age"]
    birth: str
    field: str
    values: list[str] = Field(default_factory=list)
    at_least: float | None = None
    min_years: int


class AbsentWhenConstraint(BaseModel):
    """The fields in `absent` stay empty while `field` holds one of `values` (enum, or bool as "true"/"false")
    or at least `at_least` (number): no recruitment date for someone exempt from service."""
    kind: Literal["absent_when"]
    field: str
    values: list[str] = Field(default_factory=list)
    at_least: float | None = None
    absent: list[str]


class SameAsConstraint(BaseModel):
    """Two enum fields that describe one thing (a general family status and a second family-status field).

    `mapping` lists, for each value of `field`, the values of `other` that agree with it; a value of
    `field` that is not listed puts no limit on `other`. Nothing about the fields is known to code: the
    schema says which values mean the same. When a caller chose both values on purpose and they
    disagree, `other` takes the first value `mapping` lists for the chosen one (D65).
    """
    kind: Literal["same_as"]
    field: str
    other: str
    mapping: dict[str, list[str]]


class DateOrderConstraint(BaseModel):
    """The `later` date is not before the `earlier` date (the planned release after the end of compulsory service)."""
    kind: Literal["date_order"]
    earlier: str
    later: str


class DateStateConstraint(BaseModel):
    """While `field` holds one of `values` (enum, or bool as "true"/"false") or at least `at_least` (number), the
    date field `date` has not passed the as-of date (`state` "not_passed": the end of a service that is still
    running) or has passed it (`state` "passed")."""
    kind: Literal["date_state"]
    field: str
    values: list[str] = Field(default_factory=list)
    at_least: float | None = None
    date: str
    state: Literal["not_passed", "passed"]
    # How many days from the as-of date a repaired date is put (D76; the first corpus's value, tuned by eye). It
    # changes persona values only, never a cached rule, so it is left out of the schema fingerprint.
    margin_days: int = 180


Constraint = Annotated[
    CountConstraint | GapConstraint | MinAgeConstraint | AbsentWhenConstraint | SameAsConstraint
    | DateOrderConstraint | DateStateConstraint,
    Field(discriminator="kind"),
]


# The operators a condition on each kind of field may use (a rule predicate and a `[[population]]` entry alike).
ALLOWED_OPERATORS = {
    "enum": ("eq", "ne", "in", "not_in"),
    "bool": ("eq", "ne"),
    "number": ("eq", "ne", "lt", "lte", "gt", "gte"),
    "date": ("eq", "ne", "lt", "lte", "gt", "gte"),
}


class PopulationCondition(BaseModel):
    """One condition that every user of the chatbot already meets (D116): `key` (a condition field or a derived field), `op`, `values`.

    Values are written as in a rule predicate: enum values as listed, `true`/`false` for a flag, a number as digits.
    """
    key: str
    op: str = "eq"
    values: list[str]


class ProfileSchema(BaseModel):
    version: int = 1
    fields: list[ProfileField]
    derived: list[DerivedField] = Field(default_factory=list)
    # Relations between fields that make a synthetic persona believable; see `apply_constraints`.
    constraints: list[Constraint] = Field(default_factory=list)
    # Who the chatbot serves: conditions every user meets (a bot for career soldiers: the service type is one of three
    # values). Rule extraction is told so and drops a condition that only restates it, personas always meet it (D116).
    population: list[PopulationCondition] = Field(default_factory=list)

    def field(self, key: str) -> ProfileField | None:
        return next((item for item in self.fields if item.key == key), None)

    def condition_keys(self) -> list[str]:
        """Keys a rule may condition on: condition fields and every derived field."""
        return [item.key for item in self.fields if item.use == "condition"] + [item.key for item in self.derived]


def schema_errors(schema: ProfileSchema) -> list[str]:
    errors: list[str] = []
    keys = [item.key for item in schema.fields] + [item.key for item in schema.derived]
    for key in sorted({key for key in keys if keys.count(key) > 1}):
        errors.append(f"{key}: key defined more than once")
    for item in schema.fields:
        name = item.key or "<empty key>"
        if not item.key.strip() or item.key != item.key.strip() or any(not part for part in item.key.split(".")):
            errors.append(f"{name}: key must be nonempty, without surrounding spaces or empty dotted parts")
        if not item.label.strip():
            errors.append(f"{name}: label is empty")
        if item.user_label and not item.user_label.strip():
            errors.append(f"{name}: user_label must be empty or text")
        if item.positive_aliases and item.type != "number":
            errors.append(f"{name}: positive_aliases applies only to number fields")
        if any(not word.strip() for word in item.positive_aliases):
            errors.append(f"{name}: positive_aliases must be nonempty words")
        errors += _value_label_errors(item)
        if item.unit and (item.type != "number" or item.unit != item.unit.strip()):
            errors.append(f"{name}: unit applies only to number fields and must be text without surrounding spaces")
        errors += _unit_form_errors(name, item.unit)
        if item.absent_means == "none" and item.use != "condition":
            errors.append(f"{name}: absent_means applies only to condition fields")
        if item.type == "enum":
            if len(set(item.values)) < 2 or any(not value.strip() for value in item.values):
                errors.append(f"{name}: an enum needs at least two distinct nonempty values")
            elif len(set(item.values)) != len(item.values):
                errors.append(f"{name}: duplicate enum values")
        elif item.values or item.open_values:
            errors.append(f"{name}: only enum fields take values/open_values")
        if item.type == "id" and item.sensitivity != "identifier":
            errors.append(f"{name}: an id field must have sensitivity 'identifier'")
        if item.sensitivity == "identifier" and item.use == "condition":
            errors.append(f"{name}: identifier fields cannot be conditions (use 'identifier_only' or 'excluded')")
        if item.type == "date":
            try:
                parsed = dt.datetime.strptime(dt.date(2001, 2, 3).strftime(item.date_format), item.date_format).date()
            except ValueError:
                parsed = None
            if parsed != dt.date(2001, 2, 3):
                errors.append(f"{name}: date_format does not round-trip a date")
        elif item.date_format != "%Y-%m-%d":
            errors.append(f"{name}: only date fields take date_format")
        if item.sample_values:
            if item.type == "date":
                if any(_parse_date(item, value) is None for value in item.sample_values):
                    errors.append(f"{name}: sample_values must be dates in date_format")
            elif item.type == "number":
                if any(isinstance(value, (str, bool)) for value in item.sample_values):
                    errors.append(f"{name}: sample_values must be numbers")
            else:
                errors.append(f"{name}: only date and number fields take sample_values")
        errors += _alias_errors(item)
        errors += _covered_by_errors(item)
    for item in schema.derived:
        if item.unit != item.unit.strip():
            errors.append(f"{item.key}: unit must be text without surrounding spaces")
        errors += _unit_form_errors(item.key, item.unit)
        source = schema.field(item.source)
        if not item.label.strip():
            errors.append(f"{item.key}: label is empty")
        if item.user_label and not item.user_label.strip():
            errors.append(f"{item.key}: user_label must be empty or text")
        if any(not alias.strip() for alias in item.label_aliases):
            errors.append(f"{item.key}: label_aliases must be nonempty")
        if source is None or source.type != "date" or source.use == "excluded":
            errors.append(f"{item.key}: source {item.source!r} must be a date field that is not excluded")
        elif source.sample_values and item.sample_values:
            errors.append(f"{item.key}: give sample_values on the derived field or on {item.source!r}, not both")
        if item.derivation in {"years_since", "months_since"} and any(value < 0 for value in item.sample_values):
            errors.append(f"{item.key}: completed years/months sample_values cannot be negative")
    errors += _constraint_errors(schema)
    errors += _population_errors(schema)
    if not schema.fields:
        errors.append("the schema has no fields")
    return errors


_PARENTHESIS = re.compile(r"[(\[]([^)\]]*)[)\]]")
_LIST_SEPARATOR = re.compile(r"[,\u060c/|;]|\.\.\.|\u2026")
_MIN_STEM = 4  # a shorter stem is a preposition, not a word that names a kind of field


def _value_words(item: ProfileField) -> set[str]:
    """Every word that names one of the enum field's values: the values, their Hebrew labels and their aliases."""
    words = {*item.values, *item.value_labels.values(), *(word for words in item.aliases.values() for word in words)}
    return {word.strip() for word in words if word.strip()}


def _lists_values(item: ProfileField | DerivedField, name: str) -> bool:
    """Whether a parenthesis in `name` lists values: two or more items, or one of the field's own value words."""
    words = _value_words(item) if isinstance(item, ProfileField) else set()
    for inner in _PARENTHESIS.findall(name):
        if len([part for part in _LIST_SEPARATOR.split(inner) if part.strip()]) >= 2 or any(word in inner for word in words):
            return True
    return False


def _value_domain(item: ProfileField) -> tuple[str, ...] | None:
    """The values a field holds when they are the field's kind, not its content: a flag, or an enum with a fixed list."""
    if item.type == "bool":
        return ("bool",)
    return tuple(sorted(item.values)) if item.type == "enum" else None


def label_warnings(schema: ProfileSchema) -> list[str]:
    """Names that will read badly in a Hebrew question or clarification (D85); advice, never an error.

    The name a question uses is `user_label(item)`: the field's `user_label`, else its `label`. Two things are
    flagged, both read from the schema itself:
    - a name with a parenthesis that lists values ("מצב הילד (בחזקתי, לא בחזקתי...)": two or more items, or a word
      of the field's own `values`, `value_labels` or `aliases`): it reads as a list of answers, not a name;
    - a field with no `user_label` whose database `label` starts with the same word as the label of another field
      with the same value domain (every bool, or enums with the same list of values): "אינדיקציה לצליאק",
      "אינדיקציה לשכול". That word names the kind of database field, which a person does not say; a `user_label`
      naming the thing itself clears it, and what the owner wrote there is not second-guessed.
    """
    warnings: list[str] = []
    for item in [*schema.fields, *schema.derived]:
        name = user_label(item)
        if _lists_values(item, name):
            warnings.append(f"{item.key}: the name {name!r} has a parenthesis that lists values; "
                            "give the field a user_label that names it without them")
    groups: dict[tuple[str, ...], list[ProfileField]] = {}
    for item in schema.fields:
        if item.use == "condition" and (domain := _value_domain(item)) is not None:
            groups.setdefault(domain, []).append(item)
    for members in groups.values():
        by_stem: dict[str, list[ProfileField]] = {}
        for item in members:
            word = item.label.split()[0] if item.label.split() else ""
            if len(stem := rough_stem(word)) >= _MIN_STEM:
                by_stem.setdefault(stem, []).append(item)
        for sharing in by_stem.values():
            for item in sharing:
                others = [other.key for other in sharing if other is not item]
                if others and not item.user_label.strip():
                    warnings.append(
                        f"{item.key}: the label {item.label!r} starts with {item.label.split()[0]!r}, as does that of "
                        f"{', '.join(others)} (fields with the same kind of value): a database word; give it a "
                        "user_label that names the thing itself")
    return warnings


def _alias_errors(item: ProfileField) -> list[str]:
    errors = []
    if any(not alias.strip() for alias in item.label_aliases):
        errors.append(f"{item.key}: label_aliases must be nonempty")
    if item.aliases and item.type != "enum":
        errors.append(f"{item.key}: only enum fields take aliases")
        return errors
    owner: dict[str, str] = {}
    for value, words in item.aliases.items():
        if value not in item.values:
            errors.append(f"{item.key}: aliases name {value!r}, which is not one of the values")
        for word in words:
            if not word.strip():
                errors.append(f"{item.key}: aliases of {value!r} must be nonempty")
            elif word.strip() in item.values:
                errors.append(f"{item.key}: alias {word.strip()!r} of {value!r} is itself a value")
            elif owner.setdefault(word.strip(), value) != value:
                errors.append(f"{item.key}: alias {word.strip()!r} is given to both {owner[word.strip()]!r} and {value!r}")
    return errors


def _value_label_errors(item: ProfileField) -> list[str]:
    if not item.value_labels:
        return []
    if item.type != "enum":
        return [f"{item.key}: only enum fields take value_labels"]
    errors = []
    for value, label in item.value_labels.items():
        if value not in item.values:
            errors.append(f"{item.key}: value_labels name {value!r}, which is not one of the values")
        if not label.strip():
            errors.append(f"{item.key}: value_labels of {value!r} must be text")
    return errors


def _covered_by_errors(item: ProfileField) -> list[str]:
    if not item.covered_by:
        return []
    if item.type != "enum":
        return [f"{item.key}: only enum fields take covered_by"]
    errors = []
    for value, covering in item.covered_by.items():
        if value not in item.values:
            errors.append(f"{item.key}: covered_by names {value!r}, which is not one of the values")
        if not covering:
            errors.append(f"{item.key}: covered_by of {value!r} must list at least one value")
        for other in covering:
            if other == value:
                errors.append(f"{item.key}: {value!r} cannot be covered by itself")
            elif other not in item.values:
                errors.append(f"{item.key}: covered_by of {value!r} names {other!r}, which is not one of the values")
    return errors


def _population_errors(schema: ProfileSchema) -> list[str]:
    """Problems of the `[[population]]` conditions: each must be a valid condition on a condition field or a derived field (D116)."""
    errors: list[str] = []
    derived = {item.key for item in schema.derived}
    for index, condition in enumerate(schema.population):
        name = f"population[{index}] ({condition.key})"
        item = schema.field(condition.key)
        if condition.key in derived:
            kind = "number"
        elif item is None or item.use != "condition" or item.type in {"text", "id"}:
            errors.append(f"{name}: key must be a condition field or a derived field")
            continue
        else:
            kind = item.type
        if kind == "date":
            errors.append(f"{name}: a population condition applies to enum, yes/no and number fields (and derived fields), not dates")
            continue
        if condition.op not in ALLOWED_OPERATORS[kind]:
            errors.append(f"{name}: operator {condition.op!r} does not fit a {kind} field")
        values = [value.strip() for value in condition.values]
        if not values or any(not value for value in values) or (condition.op not in {"in", "not_in"} and len(values) != 1):
            errors.append(f"{name}: needs one value (several only for in and not_in)")
        elif kind == "enum" and not item.open_values and any(value not in item.values for value in values):
            errors.append(f"{name}: a value is not one of the field's values")
        elif kind == "bool" and any(value not in {"true", "false"} for value in values):
            errors.append(f"{name}: a yes/no value is true or false")
        elif kind == "number" and any(not _is_number(value) for value in values):
            errors.append(f"{name}: a number field takes numbers")
        if kind == "number":
            owner = next((d for d in schema.derived if d.key == condition.key), None)
            sampled = (owner.sample_values or (schema.field(owner.source).sample_values if schema.field(owner.source) else [])) if owner else item.sample_values
            if not sampled:
                errors.append(f"{name}: personas need sample_values on a number field to keep to the population")
    return errors


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _constraint_errors(schema: ProfileSchema) -> list[str]:
    errors = []

    def field_type(key: str) -> str | None:
        item = schema.field(key)
        return item.type if item and item.use != "excluded" else None

    for constraint in schema.constraints:
        if isinstance(constraint, CountConstraint):
            if field_type(constraint.count) != "number":
                errors.append(f"constraint {constraint.kind}: count {constraint.count!r} must be a number field that is not excluded")
            if not constraint.entries or any(field_type(key) is None for key in constraint.entries):
                errors.append(f"constraint {constraint.kind}: entries must name fields of the schema that are not excluded")
            elif constraint.count in constraint.entries:
                errors.append(f"constraint {constraint.kind}: the count field cannot be one of its entries")
        elif isinstance(constraint, MinAgeConstraint):
            errors += _min_age_errors(schema, constraint, field_type)
        elif isinstance(constraint, AbsentWhenConstraint):
            errors += _absent_when_errors(schema, constraint, field_type)
        elif isinstance(constraint, SameAsConstraint):
            errors += _same_as_errors(schema, constraint, field_type)
        elif isinstance(constraint, DateStateConstraint):
            errors += _date_state_errors(schema, constraint, field_type)
        elif isinstance(constraint, DateOrderConstraint):
            for role in ("earlier", "later"):
                if field_type(getattr(constraint, role)) != "date":
                    errors.append(f"constraint {constraint.kind}: {role} {getattr(constraint, role)!r} must be a date field that is not excluded")
            if constraint.earlier == constraint.later:
                errors.append(f"constraint {constraint.kind}: earlier and later must differ")
        else:
            for role in ("earlier", "later"):
                if field_type(getattr(constraint, role)) != "date":
                    errors.append(f"constraint {constraint.kind}: {role} {getattr(constraint, role)!r} must be a date field that is not excluded")
            if constraint.earlier == constraint.later:
                errors.append(f"constraint {constraint.kind}: earlier and later must differ")
            if constraint.min_years < 1:
                errors.append(f"constraint {constraint.kind}: min_years must be at least 1")
    return errors


def _min_age_errors(schema: ProfileSchema, constraint: MinAgeConstraint, field_type) -> list[str]:
    name, errors = f"constraint {constraint.kind}:", []
    if field_type(constraint.birth) != "date":
        errors.append(f"{name} birth {constraint.birth!r} must be a date field that is not excluded")
    errors += _trigger_errors(schema, constraint, name, field_type)
    if constraint.min_years < 1:
        errors.append(f"{name} min_years must be at least 1")
    return errors


def _absent_when_errors(schema: ProfileSchema, constraint: AbsentWhenConstraint, field_type) -> list[str]:
    name, errors = f"constraint {constraint.kind}:", []
    errors += _trigger_errors(schema, constraint, name, field_type)
    if not constraint.absent or any(field_type(key) is None for key in constraint.absent):
        errors.append(f"{name} `absent` must name fields of the schema that are not excluded")
    elif constraint.field in constraint.absent:
        errors.append(f"{name} {constraint.field!r} cannot also be in `absent`")
    return errors


def _date_state_errors(schema: ProfileSchema, constraint: DateStateConstraint, field_type) -> list[str]:
    name, errors = f"constraint {constraint.kind}:", []
    errors += _trigger_errors(schema, constraint, name, field_type)
    if field_type(constraint.date) != "date":
        errors.append(f"{name} date {constraint.date!r} must be a date field that is not excluded")
    elif constraint.date == constraint.field:
        errors.append(f"{name} date and field must differ")
    if constraint.margin_days < 1:
        errors.append(f"{name} margin_days must be at least 1")
    return errors


def _same_as_errors(schema: ProfileSchema, constraint: SameAsConstraint, field_type) -> list[str]:
    name, errors = f"constraint {constraint.kind}:", []
    for role in ("field", "other"):
        if field_type(getattr(constraint, role)) != "enum":
            errors.append(f"{name} {role} {getattr(constraint, role)!r} must be an enum field that is not excluded")
    if constraint.field == constraint.other:
        errors.append(f"{name} field and other must differ")
    if errors:
        return errors
    if not constraint.mapping:
        errors.append(f"{name} `mapping` must name at least one value of {constraint.field!r}")
    first, second = schema.field(constraint.field), schema.field(constraint.other)
    for value, allowed in constraint.mapping.items():
        if value not in first.values:
            errors.append(f"{name} mapping key is not one of the values of {constraint.field!r}")
        if not allowed:
            errors.append(f"{name} every mapping entry needs at least one value of {constraint.other!r}")
        if any(item not in second.values for item in allowed):
            errors.append(f"{name} a mapped value is not one of the values of {constraint.other!r}")
    return errors


def _trigger_errors(schema: ProfileSchema, constraint, name: str, field_type) -> list[str]:
    """Problems of the `field` + `values`/`at_least` part shared by `min_age` and `absent_when`."""
    errors = []
    kind = field_type(constraint.field)
    if kind not in {"enum", "bool", "number"}:
        errors.append(f"{name} field {constraint.field!r} must be an enum, bool or number field that is not excluded")
    elif constraint.values and constraint.at_least is not None:
        errors.append(f"{name} give either `values` or `at_least` for {constraint.field!r}, not both")
    elif kind == "number":
        if constraint.at_least is None:
            errors.append(f"{name} number field {constraint.field!r} needs `at_least`")
    elif not constraint.values:
        errors.append(f"{name} {kind} field {constraint.field!r} needs `values`")
    elif kind == "bool":
        if any(value not in {"true", "false"} for value in constraint.values):
            errors.append(f"{name} values of bool field {constraint.field!r} must be true or false")
    elif any(value not in schema.field(constraint.field).values for value in constraint.values):
        errors.append(f"{name} values for {constraint.field!r} include one that is not one of the values of the field")
    return errors


def load_profile_schema(path: Path) -> ProfileSchema:
    """Read a TOML or JSON schema (`[[fields]]`, `[[derived]]`); raise ValueError naming every problem."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
        schema = ProfileSchema.model_validate(data)
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: cannot parse: {exc}") from exc
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in exc.errors())
        raise ValueError(f"{path}: {problems}") from exc
    errors = schema_errors(schema)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return schema


# Keys that only the quote check reads (it runs on every load), or only the display text of questions and answers
# (`value_labels`, D78): editing them re-extracts nothing.
_VALIDATION_ONLY = {
    "fields": {"__all__": {"positive_aliases", "value_labels", "unit"}}, "derived": {"__all__": {"unit"}},
    "constraints": {"__all__": {"margin_days"}},
}


def schema_fingerprint(schema: ProfileSchema) -> str:
    """Stable identity of the schema, for the cache keys of stages that read it."""
    dump = schema.model_dump(mode="json", exclude=_VALIDATION_ONLY)
    if not dump.get("population"):  # absent for a schema without one, so its cache keys do not change (D116)
        dump.pop("population", None)
    canonical = json.dumps(dump, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def profile_value(profile: dict, key: str, default: Any = None) -> Any:
    """Value at `key` (dotted keys address nested objects), or `default` when absent.

    A `{"code": ..., "description": ...}` object (how the platform's user databases return enums)
    yields its description, which is what the platform shows the model.
    """
    if key in profile:
        value = profile[key]
    else:
        value = profile
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
    if isinstance(value, dict) and "description" in value:
        return value["description"]
    return value


def _unit_form_errors(name: str, unit: str) -> list[str]:
    """A unit with a "|" must be two non-empty forms without surrounding spaces ("שנה|שנים", D111)."""
    if "|" not in unit:
        return []
    forms = unit.split("|")
    if len(forms) != 2 or any(not form or form != form.strip() for form in forms):
        return [f"{name}: a unit with | must be two forms without surrounding spaces (singular|plural)"]
    return []


def _parse_date(item: ProfileField, value: Any) -> dt.date | None:
    if not isinstance(value, str):
        return None
    try:
        return dt.datetime.strptime(value.strip(), item.date_format).date()
    except ValueError:
        return None


def profile_errors(schema: ProfileSchema, profile: dict) -> list[str]:
    """Type and domain problems of the fields present in `profile`; messages never include values."""
    errors = []
    for item in schema.fields:
        value = profile_value(profile, item.key, _MISSING)
        if value is _MISSING or value is None:
            continue
        if item.type == "enum":
            ok = isinstance(value, str) and (value in item.values or item.open_values)
        elif item.type == "date":
            ok = _parse_date(item, value) is not None
        elif item.type == "bool":
            ok = isinstance(value, bool)
        elif item.type == "number":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:  # text, id
            ok = isinstance(value, (str, int)) and not isinstance(value, bool)
        if not ok:
            hint = {"enum": "not one of the schema's values", "date": f"not a date in format {item.date_format}"}
            errors.append(f"{item.key}: {hint.get(item.type, 'wrong type for ' + item.type)}")
    return errors


def render_user_info(schema: ProfileSchema, profile: dict) -> str | None:
    """The profile as the chatbot platform puts it in the prompt: "label: value, label: value".

    Mirrors the platform's user-info string (fields in schema order, excluded and absent fields
    skipped, booleans as JavaScript prints them); None when no field is present.
    """
    parts = []
    for item in schema.fields:
        value = profile_value(profile, item.key)
        if item.use == "excluded" or value is None:
            continue
        text = ("true" if value else "false") if isinstance(value, bool) else str(value)
        parts.append(f"{item.label}: {text}")
    return ", ".join(parts) or None


def unlisted_value_keys(schema: ProfileSchema, profile: dict) -> list[str]:
    """Open enum fields whose value is not in the listed values: the schema's list is incomplete."""
    return [
        item.key for item in schema.fields
        if item.type == "enum" and item.open_values
        and isinstance(value := profile_value(profile, item.key), str) and value not in item.values
    ]


def missing_keys(schema: ProfileSchema, profile: dict) -> list[str]:
    return [item.key for item in schema.fields if profile_value(profile, item.key) is None]


def unknown_keys(schema: ProfileSchema, profile: dict, prefix: str = "") -> list[str]:
    """Leaf keys of `profile` that no schema field names (the chatbot sends more than the schema knows)."""
    known = {item.key for item in schema.fields}
    out = []
    for key, value in profile.items():
        path = f"{prefix}{key}"
        if path in known:
            continue
        if isinstance(value, dict) and any(k.startswith(path + ".") for k in known):
            out += unknown_keys(schema, value, path + ".")
        else:
            out.append(path)
    return out


def _add_years(day: dt.date, years: int) -> dt.date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:  # 29 February
        return day.replace(year=day.year + years, day=28)


def apply_constraints(
    schema: ProfileSchema, profile: dict, pinned: frozenset[str] | set[str] = frozenset(), as_of: dt.date | None = None,
) -> dict:
    """A copy of the flat `profile` made consistent with `schema.constraints`.

    `pinned` are the keys the caller chose on purpose (a persona's condition values) and wants kept.
    A conflict is settled by changing the side that is not pinned; when both are pinned the
    combination cannot exist, so the dependent side (the later date, the count's entries, the field
    that needs an age) is dropped and the caller sees the condition on it as missing; the exception is
    `same_as`, where `other` is given a value that agrees with `field` (D65). Fields that are
    absent are never invented. `as_of` is required when the schema has a `min_age` constraint (ages
    are counted at that date).
    """
    out = dict(profile)
    for _ in range(_MAX_PASSES):  # one repair may break another constraint (a changed service type needs its own dates)
        before = dict(out)
        _constraint_pass(schema, out, pinned, as_of)
        if out == before:
            break
    return out


_MAX_PASSES = 4


def _constraint_pass(schema: ProfileSchema, out: dict, pinned, as_of: dt.date | None) -> None:
    _apply_date_constraints(schema, out, pinned)
    for constraint in schema.constraints:
        if isinstance(constraint, MinAgeConstraint):
            if as_of is None:
                raise ValueError("apply_constraints needs as_of for a min_age constraint")
            _apply_min_age(schema, out, constraint, pinned, as_of)
    for constraint in schema.constraints:
        if isinstance(constraint, AbsentWhenConstraint):
            _apply_absent_when(schema, out, constraint, pinned)
    for constraint in schema.constraints:
        if isinstance(constraint, DateStateConstraint):
            if as_of is None:
                raise ValueError("apply_constraints needs as_of for a date_state constraint")
            _apply_date_state(schema, out, constraint, pinned, as_of)
    for constraint in schema.constraints:
        if isinstance(constraint, SameAsConstraint):
            _apply_same_as(schema, out, constraint, pinned)
    for constraint in schema.constraints:
        if isinstance(constraint, CountConstraint):
            count = profile_value(out, constraint.count)
            present = [key for key in constraint.entries if profile_value(out, key) is not None]
            if isinstance(count, bool) or not isinstance(count, (int, float)) or count >= 1 or not present:
                continue
            if constraint.count not in pinned and any(key in pinned for key in present):
                out[constraint.count] = 1
            else:
                for key in present:
                    out.pop(key, None)


def _min_age_applies(constraint: MinAgeConstraint | AbsentWhenConstraint, value: Any) -> bool:
    if isinstance(value, bool):
        return str(value).lower() in constraint.values
    if constraint.at_least is not None:
        return isinstance(value, (int, float)) and value >= constraint.at_least
    return isinstance(value, str) and value in constraint.values


def _outside_min_age(schema: ProfileSchema, constraint: MinAgeConstraint | AbsentWhenConstraint) -> Any:
    """A value of the constrained field that needs no age, or _MISSING when there is none to name."""
    item = schema.field(constraint.field)
    if item.type == "bool":
        return False if "true" in constraint.values else True if "false" in constraint.values else _MISSING
    if item.type == "number":
        return int(constraint.at_least) - 1 if constraint.at_least >= 1 else _MISSING
    return next((value for value in item.values if value not in constraint.values), _MISSING)


def _apply_min_age(schema: ProfileSchema, profile: dict, constraint: MinAgeConstraint, pinned, as_of: dt.date) -> None:
    born = _parse_date(schema.field(constraint.birth), profile_value(profile, constraint.birth))
    if born is None or not _min_age_applies(constraint, profile_value(profile, constraint.field)):
        return
    if _months_between(born, as_of) // 12 >= constraint.min_years:
        return
    if constraint.birth not in pinned:
        profile[constraint.birth] = _add_years(as_of, -(constraint.min_years + 1)).strftime(schema.field(constraint.birth).date_format)
    elif constraint.field not in pinned and (value := _outside_min_age(schema, constraint)) is not _MISSING:
        profile[constraint.field] = value
    else:
        profile.pop(constraint.field, None)


def _apply_absent_when(schema: ProfileSchema, profile: dict, constraint: AbsentWhenConstraint, pinned) -> None:
    present = [key for key in constraint.absent if profile_value(profile, key) is not None]
    if not present or not _min_age_applies(constraint, profile_value(profile, constraint.field)):
        return
    if constraint.field not in pinned and any(key in pinned for key in present) and (
        (value := _outside_min_age(schema, constraint)) is not _MISSING
    ):
        profile[constraint.field] = value  # the dependent field is the point: the controlling one gives way
        return
    for key in present:
        profile.pop(key, None)


def _same_as_agrees(constraint: SameAsConstraint, value: Any, other: Any) -> bool:
    allowed = constraint.mapping.get(value) if isinstance(value, str) else None
    return allowed is None or other in allowed


def same_as_choices(constraint: SameAsConstraint, value: Any) -> list[str]:
    """The values of the constraint's `other` field that agree with `value` of its `field`, in mapping order."""
    return list(constraint.mapping.get(value, [])) if isinstance(value, str) else []


def _apply_same_as(schema: ProfileSchema, profile: dict, constraint: SameAsConstraint, pinned) -> None:
    value, other = profile_value(profile, constraint.field), profile_value(profile, constraint.other)
    if value is None or other is None or _same_as_agrees(constraint, value, other):
        return
    if constraint.other not in pinned:
        profile[constraint.other] = constraint.mapping[value][0]
    elif constraint.field not in pinned:
        agreeing = [item for item in schema.field(constraint.field).values if _same_as_agrees(constraint, item, other)]
        if agreeing:
            profile[constraint.field] = agreeing[0]
        else:
            profile.pop(constraint.field, None)
    else:  # both chosen on purpose: the first agreeing value of `other` replaces its value (D65)
        profile[constraint.other] = same_as_choices(constraint, value)[0]


def _apply_gap(schema: ProfileSchema, profile: dict, constraint: GapConstraint, pinned) -> None:
    earlier_item, later_item = schema.field(constraint.earlier), schema.field(constraint.later)
    earlier = _parse_date(earlier_item, profile_value(profile, constraint.earlier))
    later = _parse_date(later_item, profile_value(profile, constraint.later))
    if earlier is None or later is None or later >= _add_years(earlier, constraint.min_years):
        return
    if constraint.later not in pinned:
        profile[constraint.later] = _add_years(earlier, constraint.min_years + 1).strftime(later_item.date_format)
    elif constraint.earlier not in pinned:
        profile[constraint.earlier] = _add_years(later, -(constraint.min_years + 1)).strftime(earlier_item.date_format)
    else:
        profile.pop(constraint.later, None)


def _apply_date_constraints(schema: ProfileSchema, profile: dict, pinned) -> None:
    """Settle every `date_gap` and `date_order` constraint, working outward from the pinned dates.

    A constraint with a pinned side is repaired first, and the date it moves then counts as pinned for the
    others, so a chain (birth, end of service, release) is settled from the date the caller chose and the
    free dates give way, whatever the order of the entries. The constraints that no pinned date reaches
    follow, each by its own rule (the later date moves).
    """
    dated = [c for c in schema.constraints if isinstance(c, (GapConstraint, DateOrderConstraint))]
    anchored = set(pinned)

    def repair(constraint) -> set[str]:
        before = dict(profile)
        (_apply_gap if isinstance(constraint, GapConstraint) else _apply_date_order)(schema, profile, constraint, anchored)
        return {key for key in before.keys() | profile.keys() if before.get(key) != profile.get(key)}

    for _ in range(len(dated) + 1):
        progressed = False
        for constraint in dated:
            if constraint.earlier in anchored or constraint.later in anchored:
                changed = repair(constraint) - anchored
                anchored |= changed
                progressed = progressed or bool(changed)
        if not progressed:
            break
    for constraint in dated:
        repair(constraint)


def _apply_date_order(schema: ProfileSchema, profile: dict, constraint: DateOrderConstraint, pinned) -> None:
    earlier_item, later_item = schema.field(constraint.earlier), schema.field(constraint.later)
    earlier = _parse_date(earlier_item, profile_value(profile, constraint.earlier))
    later = _parse_date(later_item, profile_value(profile, constraint.later))
    if earlier is None or later is None or later >= earlier:
        return
    if constraint.later not in pinned:
        profile[constraint.later] = earlier.strftime(later_item.date_format)
    elif constraint.earlier not in pinned:
        profile[constraint.earlier] = later.strftime(earlier_item.date_format)
    else:
        profile.pop(constraint.later, None)


def _apply_date_state(schema: ProfileSchema, profile: dict, constraint: DateStateConstraint, pinned, as_of: dt.date) -> None:
    item = schema.field(constraint.date)
    day = _parse_date(item, profile_value(profile, constraint.date))
    if day is None or not _min_age_applies(constraint, profile_value(profile, constraint.field)):
        return
    if (day >= as_of) == (constraint.state == "not_passed"):
        return
    if constraint.field not in pinned and constraint.date in pinned and (
        (value := _outside_min_age(schema, constraint)) is not _MISSING
    ):
        profile[constraint.field] = value  # the date is the point: the controlling field takes a value that has no such state
    elif constraint.date not in pinned:
        margin = dt.timedelta(days=constraint.margin_days)
        profile[constraint.date] = (as_of + margin if constraint.state == "not_passed" else as_of - margin).strftime(item.date_format)
    elif constraint.field not in pinned:
        profile.pop(constraint.field, None)
    else:
        profile.pop(constraint.date, None)


def _months_between(start: dt.date, end: dt.date) -> int:
    months = (end.year - start.year) * 12 + end.month - start.month
    return months - (end.day < start.day)


def derive(schema: ProfileSchema, profile: dict, as_of: dt.date) -> dict[str, int | None]:
    """Derived values at `as_of` (pinned per question set, so expected answers do not drift).

    `years_since`/`months_since` count completed years/months (age on a birthday is the new age);
    `days_since`/`days_until` are signed day counts. A missing or unparsable source gives None.
    """
    out: dict[str, int | None] = {}
    for item in schema.derived:
        source = schema.field(item.source)
        day = _parse_date(source, profile_value(profile, item.source)) if source else None
        if day is None:
            out[item.key] = None
        elif item.derivation == "years_since":
            out[item.key] = _months_between(day, as_of) // 12
        elif item.derivation == "months_since":
            out[item.key] = _months_between(day, as_of)
        elif item.derivation == "days_since":
            out[item.key] = (as_of - day).days
        else:
            out[item.key] = (day - as_of).days
    return out
