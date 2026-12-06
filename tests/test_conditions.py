"""Tests of profile rules: candidate validation, code-side evaluation, cached extraction, rule personas."""
import datetime as dt
import json

import pytest

from chatbot_eval.cache import CorpusAnalysisCache
from chatbot_eval.rules import AnyOf, ProfileRule, RuleBatch, RuleCandidate, RulePredicate, build_prompt, rule_id, mentions_profile, profile_field_lines, profile_terms, prompt_fingerprint
from chatbot_eval.rule_dedup import consequence_similarity, normalized_conditions
from chatbot_eval.rule_conflicts import decisive_fields, band_edge_conflicts, band_gap_conflicts, evaluate_rule, near_value_conflicts
from chatbot_eval.conditions import check_candidate, extract_rules, validate_candidate
from chatbot_eval.rule_quotes import predicate_stated
from chatbot_eval.documents import Chunk
from chatbot_eval.personas import rule_personas, synthesize_personas
from chatbot_eval.profiles import ProfileSchema, derive
from chatbot_eval.hebrew_text import dedup_tokens, token_similarity

AS_OF = dt.date(2026, 10, 27)
TEXT = "חייל בגיל 21 ומעלה זכאי למענק. חייל בודד זכאי לתוספת."


def _schema(**override) -> ProfileSchema:
    data = {
        "fields": [
            {"key": "name", "label": "שם פרטי", "type": "text", "sensitivity": "identifier", "use": "identifier_only"},
            {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע", "מילואים"]},
            {"key": "lone", "label": "חייל בודד", "type": "bool"},
            {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
            {"key": "release", "label": "תאריך שחרור", "type": "date", "use": "excluded"},
            {"key": "note", "label": "הערה", "type": "text"},
        ],
        "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since"}],
    }
    data.update(override)
    return ProfileSchema.model_validate(data)


def _candidate(key="age", op="gte", values=("21",), quote="חייל בגיל 21 ומעלה זכאי למענק", **kw) -> RuleCandidate:
    return RuleCandidate(
        when=[RulePredicate(key=key, op=op, values=list(values))],
        consequence=kw.get("consequence", "זכאי למענק"), otherwise=kw.get("otherwise", ""),
        otherwise_reason=kw.get("otherwise_reason", "the text names who gets it and says nothing of others"), quote=quote,
        unexpressed_conditions=kw.get("unexpressed_conditions", []),
    )


def _rule(*predicates: tuple[str, str, list[str]], exclusive: bool = True) -> ProfileRule:
    when = [RulePredicate(key=k, op=o, values=v) for k, o, v in predicates]
    return ProfileRule(
        id="R-1", source_id="a#1", file="a.md", location="d", when=when, consequence="c", quote="q", exclusive=exclusive,
    )


CHUNK = Chunk("a.md#chunk-1", "a.md", "document", TEXT)


def test_a_valid_candidate_becomes_a_rule_with_a_content_id():
    rule, reason, unlisted = validate_candidate(_candidate(), CHUNK, _schema(), "fp")
    again, _, _ = validate_candidate(_candidate(), CHUNK, _schema(), "fp")
    assert reason is None and not unlisted
    assert rule.id.startswith("R-") and rule.id == again.id
    assert decisive_fields(_schema(), rule) == ["birth"]  # a derived key stands for its source field


@pytest.mark.parametrize("candidate, reason", [
    (_candidate(key="nope"), "unknown_key"),
    (_candidate(key="name", op="eq", values=["דנה"]), "identifier_field"),
    (_candidate(key="release", op="gt", values=["2026-01-01"]), "field_not_condition"),
    (_candidate(key="note", op="eq", values=["x"]), "field_not_condition"),
    (_candidate(key="kind", op="gt", values=["חובה"]), "invalid_operator"),
    (_candidate(key="kind", op="eq", values=["אחר"]), "value_outside_domain"),
    (_candidate(key="lone", op="eq", values=["maybe"]), "invalid_value"),
    (_candidate(key="age", op="gte", values=["twenty"]), "invalid_value"),
    (_candidate(key="birth", op="lt", values=["01/01/2000"]), "invalid_value"),
    (_candidate(key="kind", op="eq", values=["חובה", "קבע"]), "invalid_value"),
    (RuleCandidate(when=[], consequence="c", otherwise="", otherwise_reason="r", unexpressed_conditions=[], quote="חייל בגיל 21"), "empty_predicates"),
    (_candidate(consequence="  "), "blank_consequence"),
    (_candidate(quote="משפט שאינו במסמך"), "quote_not_verbatim"),
])
def test_invalid_candidates_are_rejected_with_a_named_reason(candidate, reason):
    rule, got, _ = validate_candidate(candidate, CHUNK, _schema(), "fp")
    assert rule is None and got == reason


def test_an_open_enum_accepts_an_unlisted_value_and_reports_it():
    schema = _schema(fields=[{"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה"], "open_values": True}])
    chunk = Chunk("a.md#chunk-1", "a.md", "document", "חייל בקבע זכאי לתוספת.")
    rule, reason, unlisted = validate_candidate(
        _candidate(key="kind", op="eq", values=["קבע"], quote="חייל בקבע זכאי"), chunk, schema, "fp",
    )
    assert rule is not None and reason is None and unlisted


def test_every_condition_must_be_named_in_the_quote():
    # The pilot's prisoner rule quoted a sentence about "special situations" that never mentions imprisonment.
    text = "חייל בקבע בגיל 21 ומעלה זכאי. ישנם מצבים מיוחדים שבהם אין צורך לדווח."
    chunk = Chunk("a.md#chunk-1", "a.md", "document", text)
    schema = _schema()

    def check(candidate):
        return validate_candidate(candidate, chunk, schema, "fp")[1]

    assert check(_candidate(key="lone", op="eq", values=["true"], quote="ישנם מצבים מיוחדים שבהם אין צורך לדווח")) == "condition_not_in_quote"
    assert check(_candidate(key="lone", op="eq", values=["true"], quote="חייל בקבע בגיל 21 ומעלה זכאי")) == "condition_not_in_quote"
    assert check(_candidate(key="kind", op="eq", values=["חובה"], quote="חייל בקבע בגיל 21 ומעלה זכאי")) == "condition_not_in_quote"
    assert check(_candidate(key="kind", op="eq", values=["קבע"], quote="חייל בקבע בגיל 21 ומעלה זכאי")) is None  # prefix tolerated
    assert check(_candidate(key="age", op="gte", values=["21"], quote="חייל בקבע בגיל 21 ומעלה זכאי")) is None
    assert check(_candidate(key="age", op="gte", values=["30"], quote="חייל בקבע בגיל 21 ומעלה זכאי")) == "condition_not_in_quote"
    assert check(_candidate(key="age", op="gt", values=["20"], quote="חייל בקבע בגיל 21 ומעלה זכאי")) is None  # "gt 20" is "from 21"
    assert check(_candidate(key="age", op="gte", values=["99"], quote="חייל בקבע בגיל 21 ומעלה זכאי")) == "condition_not_in_quote"  # the label alone does not give the threshold
    year_chunk = Chunk("a.md#chunk-1", "a.md", "document", "מי שנולד אחרי 2004 זכאי.")
    dated = _candidate(key="birth", op="gt", values=["2004-01-01"], quote="מי שנולד אחרי 2004 זכאי")
    assert validate_candidate(dated, year_chunk, schema, "fp")[1] is None


def _number_schema() -> ProfileSchema:
    return ProfileSchema.model_validate({"fields": [
        {"key": "children", "label": "מספר ילדים", "type": "number", "label_aliases": ["הורה"]},
        {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
        {"key": "valid", "label": "תעודה בתוקף", "type": "number"},
    ], "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since"}]})


@pytest.mark.parametrize("key, op, value, quote, stated", [
    ("age", "gte", "21", "מי ששירת שנתיים", False),  # 21 is not 2
    ("age", "gte", "2", "מי ששירת שנתיים", True),  # a number word, with no field word needed
    ("children", "gte", "6", "משפחה עם שש ילדים ומעלה", True),
    ("children", "gte", "3", "משפחה עם שלושה ילדים", True),
    ("children", "gte", "3", "משפחה עם ארבעה ילדים", True),  # gte 3 may be worded "more than three"
    ("children", "gt", "2", "משפחה עם שלושה ילדים", True),  # the neighbour rule works for words too
    ("children", "gte", "5", "משפחה עם שלושה ילדים", False),
    ("age", "gte", "23", "מי שמלאו לו עשרים ושלוש", True),
    ("age", "gte", "12", "שנים עשר חודשים", True),
    ("children", "gte", "1", "מי שיש לו ילד אחד", True),  # 0/1: a number word next to the field word
    ("children", "gte", "1", "מי שיש לו 1 ילדים", True),
    ("children", "gte", "1", "משפחה עם ילד זכאית לתוספת", False),  # the label word alone no longer states 1
    ("children", "gte", "1", "ילדים מעל גיל 18 זכאים. אחד מהם יקבל", False),  # a number far from the field word
    ("children", "gte", "1", "הורה לילד זכאי", False),  # an alias alone is no threshold either
    ("children", "gte", "1", "מי שיש לו ילד אחד בגיל 21 ומעלה זכאי", True),
    ("children", "eq", "0", "מי שאין לו ילדים", True),  # zero is negation next to the field word
    ("children", "eq", "0", "מי שאין לו כל כוונה", False),
    ("valid", "gte", "1", "תעודה בתוקף", False),
])
def test_a_number_condition_needs_its_number_or_number_word(key, op, value, quote, stated):
    schema = _number_schema()
    assert predicate_stated(schema, RulePredicate(key=key, op=op, values=[value]), quote) is stated


def test_a_gender_alias_sharing_a_stem_names_only_its_own_value():
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "sex", "label": "מין", "type": "enum", "values": ["זכר", "נקבה"],
         "aliases": {"זכר": ["חייל"], "נקבה": ["חיילת"]}},
    ]})

    def stated(value, quote):
        return predicate_stated(schema, RulePredicate(key="sex", op="eq", values=[value]), quote)

    assert stated("זכר", "חייל בקבע זכאי") and not stated("נקבה", "חייל בקבע זכאי")
    assert stated("נקבה", "חיילת בקבע זכאית") and not stated("זכר", "חיילת בקבע זכאית")
    assert stated("זכר", "לחייל בקבע") and not stated("נקבה", "לחייל בקבע")  # prefixes still ignored
    assert stated("זכר", "חיילים בקבע זכאים") and not stated("נקבה", "חיילים בקבע זכאים")  # the regular plural keeps its gender (D71)
    assert stated("נקבה", "חיילות בקבע זכאיות") and not stated("זכר", "חיילות בקבע זכאיות")
    assert stated("זכר", "לחיילים בקבע") and stated("נקבה", "הוראות לחיילות")  # prefixes still ignored
    assert not stated("זכר", "חיילי קבע") and not stated("נקבה", "חיילי קבע")  # a construct form names neither
    assert stated("זכר", "חייל וחיילת") and stated("נקבה", "חייל וחיילת")


def test_evaluation_is_exact_on_the_birthday_and_none_when_a_field_is_missing():
    rule = _rule(("age", "gte", ["21"]))
    on_birthday = {"birth": "27/10/2005"}  # turns 21 on AS_OF
    day_before = {"birth": "28/10/2005"}
    assert evaluate_rule(_schema(), rule, on_birthday, AS_OF) is True
    assert evaluate_rule(_schema(), rule, day_before, AS_OF) is False
    assert evaluate_rule(_schema(), rule, {"kind": "חובה"}, AS_OF) is None


def test_evaluation_combines_enum_bool_and_date_predicates():
    rule = _rule(("kind", "in", ["חובה", "קבע"]), ("lone", "eq", ["true"]), ("birth", "lt", ["2005-01-01"]))
    profile = {"kind": "קבע", "lone": True, "birth": "31/12/2004"}
    assert evaluate_rule(_schema(), rule, profile, AS_OF) is True
    assert evaluate_rule(_schema(), rule, {**profile, "lone": False}, AS_OF) is False
    assert evaluate_rule(_schema(), rule, {**profile, "kind": "מילואים"}, AS_OF) is False
    # One failing predicate decides even when another field is missing.
    assert evaluate_rule(_schema(), rule, {"kind": "מילואים"}, AS_OF) is False
    assert evaluate_rule(_schema(), rule, {"kind": "קבע"}, AS_OF) is None


class _FakeLLM:
    def __init__(self, candidates):
        self.candidates, self.calls = candidates, []

    def generate(self, prompt, schema, model):
        self.calls.append(prompt)
        return RuleBatch(rules=self.candidates)


def test_extraction_prefilters_caches_and_recounts_rejections(tmp_path):
    schema = _schema()
    chunks = [CHUNK, Chunk("b.md#chunk-1", "b.md", "document", "טקסט ללא קשר לפרופיל")]
    good, bad = _candidate(), _candidate(key="nope")
    llm = _FakeLLM([good, good, bad])

    result = extract_rules(chunks, schema, llm, "m", cache=CorpusAnalysisCache(tmp_path / "c"))
    assert len(llm.calls) == 1  # the second chunk names no profile field
    assert [rule.when[0].key for rule in result.rules] == ["age"]
    assert result.diagnostics["chunks_skipped_by_prefilter"] == 1
    assert result.diagnostics["rejected"] == {"unknown_key": 1}
    assert result.diagnostics["rules_merged_duplicates"] == 1
    assert result.diagnostics["llm_calls"] == 1

    again = extract_rules(chunks, schema, llm, "m", cache=CorpusAnalysisCache(tmp_path / "c"))
    assert len(llm.calls) == 1 and again.diagnostics["chunks_cache_hits"] == 1
    assert [rule.id for rule in again.rules] == [rule.id for rule in result.rules]

    # A different schema is a different prompt and key: the chunk is extracted again.
    changed = _schema(fields=_schema().model_dump()["fields"] + [
        {"key": "extra", "label": "שדה נוסף", "type": "bool"},
    ])
    extract_rules(chunks, changed, llm, "m", cache=CorpusAnalysisCache(tmp_path / "c"))
    assert len(llm.calls) == 2

    unfiltered = extract_rules(chunks, schema, llm, "m", prefilter=False)
    assert unfiltered.diagnostics["chunks_sent"] == 2


def test_a_failed_chunk_is_reported_and_not_cached(tmp_path):
    class Failing:
        def generate(self, prompt, schema, model):
            raise RuntimeError("boom")

    cache = CorpusAnalysisCache(tmp_path / "c")
    result = extract_rules([CHUNK], _schema(), Failing(), "m", cache=cache)
    assert result.rules == [] and result.diagnostics["chunks_failed"] == 1
    llm = _FakeLLM([_candidate()])
    extract_rules([CHUNK], _schema(), llm, "m", cache=CorpusAnalysisCache(tmp_path / "c"))
    assert len(llm.calls) == 1


def _personas_for(rule, schema=None, limit=8):
    schema = schema or _schema()
    base, _ = synthesize_personas(schema, AS_OF, seed=1)
    return rule_personas(schema, rule, AS_OF, base, seed=1, limit=limit)


def test_rule_personas_cover_satisfied_violated_missing_and_the_exact_birthday():
    schema, rule = _schema(), _rule(("age", "gte", ["21"]))
    personas, skipped = _personas_for(rule)
    assert skipped is None
    verdicts = {item.role: evaluate_rule(schema, rule, item.persona.profile, AS_OF) for item in personas}
    assert verdicts["satisfies"] is True and verdicts["violates"] is False and verdicts["missing"] is None
    assert verdicts["boundary_satisfies"] is True and verdicts["boundary_violates"] is False
    edge = next(item for item in personas if item.role == "boundary_satisfies").persona
    assert derive(schema, edge.profile, AS_OF)["age"] == 21
    assert edge.profile["birth"] in {"27/10/2005", "28/10/2004"}  # the first or the last day of being 21
    assert "name" in edge.profile and edge.profile["name"].startswith("בדיקה-")
    assert len({item.persona.id for item in personas}) == len(personas)


def test_rule_personas_are_deterministic_and_respect_the_limit():
    rule = _rule(("kind", "eq", ["קבע"]), ("lone", "eq", ["true"]))
    first, _ = _personas_for(rule, limit=3)
    second, _ = _personas_for(rule, limit=3)
    assert [p.persona.id for p in first] == [p.persona.id for p in second] and len(first) == 3
    assert [p.role for p in first] == ["satisfies", "violates", "missing"]


def test_an_unsatisfiable_rule_yields_no_personas():
    rule = _rule(("age", "gt", ["30"]), ("age", "lt", ["20"]))
    personas, skipped = _personas_for(rule)
    assert personas == [] and skipped == "rule_unsatisfiable"


def test_a_rule_that_is_not_exclusive_gets_no_personas_outside_its_conditions():
    schema, rule = _schema(), _rule(("age", "gte", ["21"]), ("lone", "eq", ["true"]), exclusive=False)
    personas, _ = _personas_for(rule)
    roles = {item.role for item in personas}
    assert roles == {"satisfies", "boundary_satisfies", "missing"}
    assert all(evaluate_rule(schema, rule, item.persona.profile, AS_OF) is not False for item in personas)


def _chunk(name: str, text: str) -> Chunk:
    return Chunk(f"{name}#chunk-1", name, "document", text)


def _band(rule_id: str, *predicates: tuple[str, str, list[str]]) -> ProfileRule:
    return _rule(*predicates).model_copy(update={"id": rule_id})


def test_personas_never_sit_on_an_edge_two_bands_share():
    # Round 4 live: "up to 35" and "35 to 45" both inclusive gave age-35 personas two contradicting answers.
    schema = _schema()
    young = _band("R-young", ("age", "lte", ["35"]))
    middle = _band("R-middle", ("age", "gte", ["35"]), ("age", "lte", ["45"]))
    other_right = _band("R-other", ("age", "gte", ["35"]), ("kind", "eq", ["קבע"]))  # another right, not a band of the same table
    base, _ = synthesize_personas(schema, AS_OF, seed=1)
    for rule in (young, middle):
        personas, skipped = rule_personas(schema, rule, AS_OF, base, seed=1, limit=8, other_rules=[young, middle, other_right])
        assert skipped is None
        ages = {derive(schema, item.persona.profile, AS_OF)["age"] for item in personas if item.role.endswith("satisfies")}
        assert ages and 35 not in ages
        assert all(evaluate_rule(schema, rule, item.persona.profile, AS_OF) is not None or item.role == "missing" for item in personas)
    alone, _ = rule_personas(schema, young, AS_OF, base, seed=1, limit=8)  # without the neighbour age 35 is the edge to test
    assert any(derive(schema, item.persona.profile, AS_OF)["age"] == 35 for item in alone)


def test_a_rule_whose_only_values_are_shared_edges_is_skipped_by_name():
    schema = _schema()
    exactly = _band("R-a", ("age", "gte", ["35"]), ("age", "lte", ["35"]))
    neighbour = _band("R-b", ("age", "gte", ["35"]), ("age", "lte", ["35"]))
    base, _ = synthesize_personas(schema, AS_OF, seed=1)
    personas, skipped = rule_personas(schema, exactly, AS_OF, base, seed=1, other_rules=[exactly, neighbour])
    assert personas == [] and skipped == "band_edge_conflict"


def test_the_same_rule_found_in_two_chunks_is_kept_once_with_its_other_sources():
    reworded = _candidate(consequence="המענק חל על החייל זכאי למענק")
    again = _candidate(consequence="זכאי למענק")
    chunks = [_chunk("a.md", TEXT), _chunk("b.md", TEXT)]
    llm = _FakeLLM([again, reworded, _candidate(values=("30",), quote="חייל בגיל 21 ומעלה זכאי למענק. 30")])
    result = extract_rules(chunks, _schema(), llm, "m")
    ages = {rule.when[0].values[0]: rule for rule in result.rules}
    assert set(ages) == {"21"} and result.diagnostics["rules_merged_duplicates"] >= 2
    assert ages["21"].source_id == "a.md#chunk-1" and ages["21"].other_sources == ["b.md#chunk-1"]


def test_the_similarity_bars_are_parameters_of_the_duplicate_merge():
    from dataclasses import replace

    from chatbot_eval.rule_bars import DEFAULT_BARS

    reworded = _candidate(consequence="המענק חל על החייל זכאי למענק")
    again = _candidate(consequence="זכאי למענק")
    chunks = [_chunk("a.md", TEXT), _chunk("b.md", TEXT)]

    def run(bars):
        llm = _FakeLLM([again, reworded, _candidate(values=("30",), quote="חייל בגיל 21 ומעלה זכאי למענק. 30")])
        return extract_rules(chunks, _schema(), llm, "m", bars=bars)

    def count_age_21(result):
        return sum(rule.when[0].values[0] == "21" for rule in result.rules)

    lax = replace(DEFAULT_BARS, same_consequence=0.01, same_quote_consequence=0.01)
    strict = replace(DEFAULT_BARS, same_consequence=1.0, same_quote_consequence=1.0, same_outcome_floor=1.0)
    # The bars decide how many wordings of one right stay apart: raising them in `[rule_merge]` keeps more of them.
    assert count_age_21(run(lax)) == 1 < count_age_21(run(strict))
    assert count_age_21(run(lax)) <= count_age_21(run(DEFAULT_BARS)) <= count_age_21(run(strict))


def test_max_rules_takes_rules_round_robin_across_files_and_is_deterministic():
    schema = _schema()
    text = "חייל בגיל 21 ומעלה זכאי. חייל בקבע בגיל 30 זכאי. חייל בודד זכאי. חייל מילואים בגיל 40 זכאי."
    chunks = [_chunk(f"{name}.md", text) for name in "abc"]
    per_file = {
        "a.md": [("age", "gte", "21", "חייל בגיל 21 ומעלה"), ("lone", "eq", "true", "חייל בודד זכאי")],
        "b.md": [("age", "gte", "30", "בקבע בגיל 30"), ("kind", "eq", "קבע", "חייל בקבע")],
        "c.md": [("kind", "eq", "מילואים", "חייל מילואים"), ("age", "lt", "40", "בגיל 40")],
    }

    class ByFile:
        def generate(self, prompt, schema, model):
            name = next(name for name in per_file if f"[SOURCE_ID: {name}#chunk-1]" in prompt)
            return RuleBatch(rules=[
                RuleCandidate(
                    when=[RulePredicate(key=key, op=op, values=[value])], consequence=f"{name} {key} {value} תוצאה ייחודית",
                    otherwise="", otherwise_reason="r", unexpressed_conditions=[], quote=quote,
                )
                for key, op, value, quote in per_file[name]
            ])

    first = extract_rules(chunks, schema, ByFile(), "m", max_rules=3, seed=1)
    again = extract_rules(chunks, schema, ByFile(), "m", max_rules=3, seed=1)
    assert [rule.id for rule in first.rules] == [rule.id for rule in again.rules]
    assert sorted(rule.file for rule in first.rules) == ["a.md", "b.md", "c.md"]  # one from each file, not three from one
    assert first.diagnostics["rules_over_max_rules"] == 3


def _alias_schema() -> ProfileSchema:
    return ProfileSchema.model_validate({"fields": [
        {"key": "sex", "label": "מין", "type": "enum", "values": ["זכר", "נקבה"],
         "aliases": {"זכר": ["גבר", "גברים"], "נקבה": ["אישה", "נשים"]}},
        {"key": "religion", "label": "דת", "type": "enum", "values": ["Jewish", "Islamic"],
         "aliases": {"Islamic": ["מוסלמי", "מוסלמית"]}},
        {"key": "prisoner", "label": "אינדיקציית אסיר", "type": "bool", "label_aliases": ["כלוא"]},
    ]})


def test_aliases_let_a_quote_name_a_condition_in_the_documents_words():
    # Pilot 2 falsely rejected "(מוסלמית)" for religion Islamic and "חייל/חיילת" for the gender values.
    schema = _alias_schema()
    plain = ProfileSchema.model_validate({"fields": [
        {"key": "religion", "label": "דת", "type": "enum", "values": ["Jewish", "Islamic"]},
    ]})

    def stated(schema, key, value, quote, op="eq"):
        return predicate_stated(schema, RulePredicate(key=key, op=op, values=[value]), quote)

    assert stated(schema, "religion", "Islamic", "יום חג (מוסלמית) ראשון")
    assert stated(schema, "religion", "Islamic", "חג למוסלמים", op="ne")  # endings and prefixes still tolerated
    assert not stated(plain, "religion", "Islamic", "יום חג (מוסלמית) ראשון")  # without the alias it is the false reject
    assert not stated(schema, "religion", "Jewish", "יום חג (מוסלמית) ראשון")  # another value's alias is no evidence
    assert stated(schema, "sex", "נקבה", "נשים בהריון זכאיות") and not stated(schema, "sex", "זכר", "נשים בהריון זכאיות")
    assert not stated(schema, "sex", "זכר", "חייל או חיילת בהריון זכאים")  # a gender-neutral quote names no gender
    assert stated(schema, "prisoner", "true", "חייל כלוא פטור")  # a label alias names a bool
    assert not stated(schema, "prisoner", "true", "חייל פטור")


def test_the_prompt_lists_aliases_and_the_prefilter_uses_them():
    schema = _alias_schema()
    lines = "\n".join(profile_field_lines(schema))
    assert '"value_also_called": {"זכר": ["גבר", "גברים"]' in lines and '"also_called": ["כלוא"]' in lines
    assert "מוסלמית" in profile_terms(schema) and mentions_profile(Chunk("a", "a", "d", "חג מוסלמי"), profile_terms(schema))
    assert prompt_fingerprint(schema) != prompt_fingerprint(ProfileSchema.model_validate({"fields": [
        {"key": "sex", "label": "מין", "type": "enum", "values": ["זכר", "נקבה"]},
    ]}))


def test_gender_rule_naming_men_and_women_is_checked_against_aliases_and_not_exclusive():
    # The lead's gender case: "all men, and women in role X" must not become gender = male, only-for-men.
    schema = _alias_schema()
    chunk = Chunk("a.md#chunk-1", "a.md", "document", "כל הגברים וכן נשים בתפקיד מסוים זכאים לתוספת.")
    men = RuleCandidate(
        when=[RulePredicate(key="sex", op="eq", values=["זכר"])], consequence="זכאים לתוספת",
        otherwise="", otherwise_reason="r", unexpressed_conditions=[], quote="כל הגברים וכן נשים בתפקיד מסוים זכאים לתוספת",
    )
    rule, reason, _ = validate_candidate(men, chunk, schema, "fp")
    assert reason is None and rule.exclusive is False  # the model's default; nothing says "only"


def test_a_non_empty_otherwise_makes_the_rule_exclusive():
    stated = _candidate().model_copy(update={"otherwise": "מי שמתחת לגיל 21 אינו זכאי"})
    rule, _, _ = validate_candidate(stated, CHUNK, _schema(), "fp")
    assert rule.exclusive and rule.otherwise
    silent, _, _ = validate_candidate(_candidate(), CHUNK, _schema(), "fp")
    assert not silent.exclusive
    flagged, _, _ = validate_candidate(_candidate().model_copy(update={"exclusive": True}), CHUNK, _schema(), "fp")
    assert flagged.exclusive


def test_the_model_must_decide_otherwise_for_every_rule_and_explain_an_empty_one():
    # Round 2 live: the model left exclusive false on 22 of 22 rules, so no "does not apply" question existed.
    required = RuleBatch.model_json_schema()["$defs"]["RuleCandidate"]["required"]
    assert {"otherwise", "otherwise_reason"} <= set(required)
    assert "otherwise_reason" in build_prompt(_schema(), CHUNK)
    with pytest.raises(ValueError):
        RuleCandidate.model_validate({"when": [], "consequence": "c", "quote": "q"})


def test_rules_with_neither_otherwise_nor_reason_are_counted_in_the_diagnostics():
    stated = _candidate(otherwise="מי שמתחת לגיל 21 אינו זכאי", otherwise_reason="")
    reasoned = _candidate(values=("22",), otherwise="", otherwise_reason="רשימת זכאים בלבד")
    undecided = _candidate(key="lone", op="eq", values=("true",), quote="חייל בודד זכאי לתוספת", otherwise="", otherwise_reason=" ")
    result = extract_rules([CHUNK], _schema(), _FakeLLM([stated, reasoned, undecided]), "m")
    assert len(result.rules) == 3
    assert result.diagnostics["rules_with_otherwise"] == 1
    assert result.diagnostics["rules_otherwise_reasoned_empty"] == 1
    assert result.diagnostics["rules_otherwise_undecided"] == 1
    assert [rule.exclusive for rule in result.rules] == [True, False, False]


def test_hebrew_morphology_variants_of_one_consequence_are_merged_but_other_amounts_are_not():
    first = "זכאים לתקרות השתתפות חודשיות בשכר דירה השוות לאלה של משרת נשוי"
    second = "זכאות לתקרות השתתפות חודשית בשכר דירה השוות לאלו של משרת נשוי"
    assert consequence_similarity(first, second) >= 0.6
    assert token_similarity(dedup_tokens(first), dedup_tokens(second)) < 0.6  # the old measure missed it
    assert consequence_similarity("תקרת ההלוואה היא 150,000 ש\"ח ללא הגבלת ותק", "תקרת הלוואה היא 180,000 ש\"ח ללא הגבלת ותק") == 0.0
    chunks = [_chunk("a.md", TEXT), _chunk("b.md", TEXT)]
    llm = _FakeLLM([_candidate(consequence=first), _candidate(consequence=second)])
    result = extract_rules(chunks, _schema(), llm, "m")
    assert len(result.rules) == 1 and result.rules[0].other_sources == ["b.md#chunk-1"]


class _ByChunk:
    """A fake model that answers each chunk with its own candidates (keyed by the SOURCE_ID in the prompt)."""

    def __init__(self, by_chunk):
        self.by_chunk = by_chunk

    def generate(self, prompt, schema, model):
        name = next(name for name in self.by_chunk if f"[SOURCE_ID: {name}]" in prompt)
        return RuleBatch(rules=self.by_chunk[name])


BAND = "חייל עד גיל 30 זכאי למענק דיור"


def test_one_band_found_in_two_passages_is_merged_and_keeps_the_copy_that_decided_exclusivity():
    # Round 3 live: both copies of a band survived, and the first kept exclusive=false although its
    # reason named the other band. The same band written `lte 30` and `lt 31` is one condition.
    first = _candidate(
        values=("30",), op="lte", quote=BAND, consequence="זכאי למענק דיור",
        otherwise="", otherwise_reason="הפס השני מופיע בפסקה אחרת",
    )
    second = _candidate(
        values=("31",), op="lt", quote=BAND + " בלבד", consequence="זכאי למענק דיור",
        otherwise="מי שמעל גיל 30 אינו זכאי למענק דיור",
    )
    chunks = [_chunk("a.md", BAND + "."), _chunk("b.md", BAND + " בלבד.")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "b.md#chunk-1": [second]}), "m")
    assert len(result.rules) == 1 and result.diagnostics["rules_merged_duplicates"] == 1
    rule = result.rules[0]
    assert rule.source_id == "a.md#chunk-1" and rule.other_sources == ["b.md#chunk-1"]
    assert rule.exclusive and rule.otherwise == "מי שמעל גיל 30 אינו זכאי למענק דיור"
    assert [(item.source_id, item.quote) for item in rule.other_quotes] == [("b.md#chunk-1", BAND + " בלבד")]
    assert result.diagnostics["rules_exclusive"] == 1


def test_the_same_sentence_in_overlapping_chunks_merges_even_when_the_model_rewords_the_outcome():
    first = _candidate(values=("30",), op="lte", quote=BAND, consequence="זכאי למענק דיור מלא לפי הנהלים")
    second = _candidate(values=("30",), op="lte", quote=BAND, consequence="מגיע מענק דיור מלא")
    assert 0.3 <= consequence_similarity(first.consequence, second.consequence) < 0.6
    chunks = [_chunk("a.md", BAND + "."), _chunk("b.md", BAND + ".")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "b.md#chunk-1": [second]}), "m")
    assert len(result.rules) == 1 and result.rules[0].other_sources == ["b.md#chunk-1"]


def test_different_rules_that_share_a_condition_stay_apart():
    # `age lte 30` heads two different rights (one passage each), so only equal outcomes merge.
    grant = _candidate(values=("30",), op="lte", quote=BAND, consequence="זכאי למענק דיור")
    other = _candidate(
        values=("30",), op="lte", quote="חייל עד גיל 30 מקבל ליווי אישי", consequence="מקבל ליווי אישי מקצין הרווחה",
    )
    one_sentence = _candidate(values=("30",), op="lte", quote=BAND, consequence="חייב להגיש טופס בקשה לפני תחילת החודש")
    chunks = [_chunk("a.md", BAND + "."), _chunk("b.md", "חייל עד גיל 30 מקבל ליווי אישי."), _chunk("c.md", BAND + ".")]
    result = extract_rules(
        chunks, _schema(),
        _ByChunk({"a.md#chunk-1": [grant], "b.md#chunk-1": [other], "c.md#chunk-1": [one_sentence]}), "m",
    )
    assert len(result.rules) == 3 and result.diagnostics["rules_merged_duplicates"] == 0


def test_a_right_worded_differently_in_two_documents_merges_when_the_closing_band_corroborates_it():
    # Round 4 live: two documents gave the same table row (`child_age lte 2`) in different words, each
    # with the band above it as `otherwise`. The consequences alone were too far apart to merge.
    first = _candidate(
        values=("30",), op="lte", quote="חייל עד גיל 30 פטור מדמי השתתפות בקורס",
        consequence="זכאי לפטור מתשלום דמי השתתפות בקורס ההכשרה ואינו מחויב להשלים אותו, אלא אם הסכים לכך מרצונו",
        otherwise="מי שמעל גיל 30 חייב בתשלום דמי השתתפות ובהשלמת הקורס בהתאם לסוג הקורס",
    )
    second = _candidate(
        values=("30",), op="lte", quote="עד גיל 30 אין חובה להשתתף בקורס",
        consequence="אין חובה להשתתף בקורס ההכשרה והחייל פטור מדמי השתתפות. מי שהסכים להשתתף ישלים את הקורס",
        otherwise="חייל מעל גיל 30 חייב בהשתתפות בקורס ובתשלום דמי השתתפות בהתאם לסוג הקורס",
    )
    assert consequence_similarity(first.consequence, second.consequence) < 0.3
    chunks = [_chunk("a.md", "חייל עד גיל 30 פטור מדמי השתתפות בקורס."), _chunk("b.md", "עד גיל 30 אין חובה להשתתף בקורס.")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "b.md#chunk-1": [second]}), "m")
    assert len(result.rules) == 1 and result.rules[0].other_sources == ["b.md#chunk-1"]


def test_two_rights_with_the_same_closing_band_wording_stay_apart():
    # Both `otherwise` texts name the band above 30 in the same words, but the rights differ.
    grant = _candidate(
        values=("30",), op="lte", quote=BAND, consequence="זכאי למענק דיור", otherwise="מי שמעל גיל 30 אינו זכאי למענק דיור",
    )
    escort = _candidate(
        values=("30",), op="lte", quote="חייל עד גיל 30 מקבל ליווי אישי", consequence="מקבל ליווי אישי מקצין הרווחה",
        otherwise="מי שמעל גיל 30 אינו מקבל ליווי אישי",
    )
    chunks = [_chunk("a.md", BAND + "."), _chunk("b.md", "חייל עד גיל 30 מקבל ליווי אישי.")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [grant], "b.md#chunk-1": [escort]}), "m")
    assert len(result.rules) == 2 and result.diagnostics["rules_merged_duplicates"] == 0


BAND_A = "חייל עד גיל 30 מחויב בקורס ההכשרה כפי שייקבע, אף אם אופיו אינו מאפשר זאת"
BAND_B = "עד גיל 30 חובה להשלים את קורסי ההכשרה הנדרשים אף אם אופיים אינו מאפשר זאת, והשחרור בימי חמישי ב-16:30"


def _two_band_copies():
    first = _candidate(
        values=("30",), op="lte", quote=BAND_A, consequence="מחויב בקורס ההכשרה כפי שייקבע אף אם אופיו אינו מאפשר זאת",
        otherwise="מי שמעל גיל 30 פטור מקורס ההכשרה אם אופיו אינו מאפשר זאת",
    )
    second = _candidate(
        values=("30",), op="lte", quote=BAND_B, consequence="חובה להשלים את קורסי ההכשרה הנדרשים אף אם אופיים אינו מאפשר זאת, והשחרור בימי חמישי ב-16:30",
        otherwise="מי שמעל גיל 30 פטור מהשלמת כלל קורסי ההכשרה כאשר אופיים אינו מאפשר זאת",
    )
    return first, second


def test_one_numeric_band_from_two_files_merges_even_when_one_copy_adds_details_but_never_within_a_file():
    # Round 5 review 3c: the same band in two files, one copy with times the other leaves out (D62).
    first, second = _two_band_copies()
    assert consequence_similarity(first.consequence, second.consequence) == 0.0  # the numbers differ
    llm = _ByChunk({"a.md#chunk-1": [first], "b.md#chunk-1": [second]})
    chunks = [_chunk("a.md", BAND_A + "."), _chunk("b.md", BAND_B + ".")]
    result = extract_rules(chunks, _schema(), llm, "m")
    assert len(result.rules) == 1 and result.rules[0].other_sources == ["b.md#chunk-1"]
    same_file = [_chunk("a.md", BAND_A + "."), Chunk("a.md#chunk-2", "a.md", "document", BAND_B + ".")]
    llm = _ByChunk({"a.md#chunk-1": [first], "a.md#chunk-2": [second]})
    assert len(extract_rules(same_file, _schema(), llm, "m").rules) == 2


def test_numbers_that_conflict_keep_two_numeric_bands_apart_even_across_files():
    first, second = _two_band_copies()
    second = second.model_copy(update={"consequence": second.consequence.replace("16:30", "15:00")})
    first = first.model_copy(update={"consequence": first.consequence + " ב-16:30"})
    llm = _ByChunk({"a.md#chunk-1": [first], "b.md#chunk-1": [second]})
    chunks = [_chunk("a.md", BAND_A + "."), _chunk("b.md", BAND_B + ".")]
    assert len(extract_rules(chunks, _schema(), llm, "m").rules) == 2


COUPLES = "חייל עד גיל 30 זכאי למענק דיור, לזוגות בלבד"


def test_the_prompt_and_candidate_schema_ask_for_conditions_no_profile_field_can_express():
    # Round 3 live: "couples only" was dropped and the rule read as true for everyone.
    required = RuleBatch.model_json_schema()["$defs"]["RuleCandidate"]["required"]
    assert "unexpressed_conditions" in required
    prompt = build_prompt(_schema(), CHUNK)
    assert "unexpressed_conditions" in prompt and "never drop" in prompt
    # D107: a population the whole document is written for, which no field decides, is recorded on every rule of the document.
    assert "WHOLE DOCUMENT" in prompt and "המסמך מיועד ל" in prompt and "SOURCE_ID" in prompt
    with pytest.raises(ValueError):
        RuleCandidate.model_validate({"when": [], "consequence": "c", "otherwise": "", "otherwise_reason": "r", "quote": "q"})
    with pytest.raises(ValueError):  # the new field is required too
        RuleCandidate.model_validate({"when": [], "consequence": "c", "otherwise": "", "otherwise_reason": "r", "quote": "q", "exclusive": False})


def test_a_rule_from_a_document_for_a_population_no_field_decides_is_not_asked_of_every_matching_persona():
    """D107. Round 8 corpus B: a refund written for the operational servicemen was asked of any parent of a child aged 3 to 18."""
    stated = _candidate(values=("21",), quote="חייל בגיל 21 ומעלה זכאי למענק", unexpressed_conditions=["המסמך מיועד למשרתים מבצעיים"])
    result = extract_rules([_chunk("a.md", "חייל בגיל 21 ומעלה זכאי למענק.")], _schema(), _FakeLLM([stated]), "m")
    (rule,) = result.rules
    assert rule.unexpressed_conditions == ["המסמך מיועד למשרתים מבצעיים"]  # kept like any other unexpressed condition (D54)
    assert result.diagnostics["rules_with_unexpressed_conditions"] == 1


def test_the_prompt_expresses_the_documents_population_with_a_field_before_listing_it_as_unexpressed():
    """D108: round 9 listed a population as unexpressed although a field decides it (holders of an area certificate, parents of children with a condition)."""
    prompt = build_prompt(_schema(), CHUNK)
    section = prompt[prompt.index("The population the WHOLE DOCUMENT"):prompt.index("- quote:")]
    assert "EXPRESS THE POPULATION FIRST" in section and "put that condition in `when`" in section
    assert "Only when no" in section and "Never list a population that a listed field decides" in section
    assert section.index("EXPRESS THE POPULATION FIRST") < section.index("המסמך מיועד ל")  # the field first, the note last
    assert "population the whole\ndocument is written for" in prompt[:prompt.index("Return at most")]  # also in the express-before-giving-up paragraph


POPULATION_FILE = "תושבי-הצפון.md"
POPULATION_SENTENCE = "תושב זכאי למענק דיור בסך 500 ש\"ח"


def _population_schema() -> ProfileSchema:
    return _schema(fields=[
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע", "מילואים"]},
        {"key": "cert_end", "label": "תאריך תפוגת תעודת צפון", "type": "date"},
        {"key": "lone_end", "label": "תאריך תפוגת תעודת חייל בודד", "type": "date"},  # the shared words are not distinctive
        {"key": "lone", "label": "חייל בודד", "type": "bool"},
        {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
    ], derived=[{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since"}])


def _population_candidate(key, op, values) -> RuleCandidate:
    return RuleCandidate(
        when=[RulePredicate(key=key, op=op, values=values)], consequence="זכאי למענק דיור", otherwise="", otherwise_reason="r",
        unexpressed_conditions=[], quote=POPULATION_SENTENCE,
    )


def test_a_population_the_file_name_gives_is_a_stated_condition_for_an_enum_a_flag_and_a_valid_certificate():
    """D108: the file name is where a whole-document population is named; the rule's sentence cannot repeat it."""
    chunk = Chunk(f"{POPULATION_FILE}#chunk-1", POPULATION_FILE, "document", POPULATION_SENTENCE + ".")
    certificate = _population_candidate("cert_end", "gte", ["as_of"])
    rule, reason, _ = validate_candidate(certificate, chunk, _population_schema(), "fp")
    assert reason is None and rule.when[0].key == "cert_end"
    other_file = Chunk("b.md#chunk-1", "משרתי-קבע.md", "document", POPULATION_SENTENCE + ".")
    assert validate_candidate(certificate, other_file, _population_schema(), "fp")[1] == "condition_not_in_quote"
    named_enum = Chunk("c.md#chunk-1", "הטבות-למשרתי-קבע.md", "document", POPULATION_SENTENCE + ".")
    assert validate_candidate(_population_candidate("kind", "eq", ["קבע"]), named_enum, _population_schema(), "fp")[1] is None
    named_flag = Chunk("d.md#chunk-1", "חיילים-בודדים.md", "document", POPULATION_SENTENCE + ".")
    assert validate_candidate(_population_candidate("lone", "eq", ["true"]), named_flag, _population_schema(), "fp")[1] is None


def test_the_file_name_never_states_a_number_a_calendar_date_or_an_alternative():
    """D108: only a population may come from the file name; a threshold must be in the quote, and so must each `any_of` alternative."""
    schema = _population_schema()
    numbered = Chunk("a.md#chunk-1", "מענק-לגיל-30.md", "document", POPULATION_SENTENCE + ".")
    assert validate_candidate(_population_candidate("age", "lte", ["30"]), numbered, schema, "fp")[1] == "condition_not_in_quote"
    dated = Chunk("b.md#chunk-1", "חיילים-שהתגייסו-2024.md", "document", POPULATION_SENTENCE + ".")
    assert validate_candidate(_population_candidate("birth", "lt", ["2024-01-01"]), dated, schema, "fp")[1] == "condition_not_in_quote"
    named = Chunk("c.md#chunk-1", "חיילים-בודדים.md", "document", POPULATION_SENTENCE + ".")
    group = RuleCandidate(
        when=[], any_of=[AnyOf(predicates=[RulePredicate(key="lone", op="eq", values=["true"]), RulePredicate(key="kind", op="eq", values=["קבע"])])],
        consequence="c", otherwise="", otherwise_reason="r", unexpressed_conditions=[], quote=POPULATION_SENTENCE,
    )
    assert validate_candidate(group, named, schema, "fp")[1] == "condition_not_in_quote"


def test_a_rule_keeps_the_conditions_the_profile_cannot_express_and_they_are_counted():
    stated = _candidate(values=("30",), op="lte", quote=COUPLES, unexpressed_conditions=[" לזוגות בלבד ", ""])
    plain = _candidate(values=("21",), quote="חייל בגיל 21 ומעלה זכאי למענק")
    chunk = _chunk("a.md", COUPLES + ". חייל בגיל 21 ומעלה זכאי למענק.")
    result = extract_rules([chunk], _schema(), _FakeLLM([stated, plain]), "m")
    by_age = {rule.when[0].values[0]: rule for rule in result.rules}
    assert by_age["30"].unexpressed_conditions == ["לזוגות בלבד"] and by_age["21"].unexpressed_conditions == []
    assert result.diagnostics["rules_with_unexpressed_conditions"] == 1
    bare, _, _ = validate_candidate(stated.model_copy(update={"unexpressed_conditions": []}), chunk, _schema(), "fp")
    assert bare.id == by_age["30"].id  # the new field does not change rule ids


def test_duplicates_in_one_file_keep_every_unexpressed_condition_found_in_any_copy():
    first = _candidate(values=("30",), op="lte", quote=BAND, consequence="זכאי למענק דיור")
    second = _candidate(values=("30",), op="lte", quote=BAND, consequence="זכאי למענק דיור", unexpressed_conditions=["לזוגות בלבד"])
    chunks = [_file_chunk("a.md", 1, BAND + "."), _file_chunk("a.md", 2, BAND + ".")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "a.md#chunk-2": [second]}), "m")
    assert len(result.rules) == 1 and result.rules[0].unexpressed_conditions == ["לזוגות בלבד"]
    assert result.diagnostics["rules_with_unexpressed_conditions"] == 1


def _two_files(first_conditions, second_conditions, consequence="זכאי למענק דיור"):
    first = _candidate(values=("30",), op="lte", quote=BAND, consequence=consequence, unexpressed_conditions=first_conditions)
    second = _candidate(values=("30",), op="lte", quote=BAND, consequence=consequence, unexpressed_conditions=second_conditions)
    chunks = [_chunk("a.md", BAND + "."), _chunk("b.md", BAND + ".")]
    return extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "b.md#chunk-1": [second]}), "m")


def test_copies_from_two_files_are_not_merged_when_only_one_has_a_condition_the_other_does_not_state():
    """D84. Round 7 corpus B: a commanders' file (an unexpressed "commander" condition) absorbed the same refund
    from a file for all servicemen, and the 4 questions of the unconditioned copy vanished."""
    for narrow_first in (True, False):
        conditions = (["לזוגות בלבד"], []) if narrow_first else ([], ["לזוגות בלבד"])
        result = _two_files(*conditions)
        assert len(result.rules) == 2 and result.diagnostics["rules_merged_duplicates"] == 0
        assert sorted(bool(rule.unexpressed_conditions) for rule in result.rules) == [False, True]
        assert all(not rule.other_sources for rule in result.rules)


def test_copies_from_two_files_still_merge_when_the_other_passage_states_the_condition_in_its_own_words():
    """The kind of training is a detail of the right, not a different population: the other file words it too."""
    stated = "זכאי למענק דיור בכפוף לאישור הכשרה מסמיכה"
    result = _two_files(["אישור הכשרה מסמיכה"], [], consequence=stated)
    assert len(result.rules) == 1 and result.rules[0].other_sources == ["b.md#chunk-1"]
    assert result.rules[0].unexpressed_conditions == ["אישור הכשרה מסמיכה"]


def test_copies_from_two_files_with_unexpressed_conditions_on_both_sides_still_merge():
    result = _two_files(["לזוגות בלבד"], ["לבעלי ילדים"])
    assert len(result.rules) == 1 and result.rules[0].unexpressed_conditions == ["לזוגות בלבד", "לבעלי ילדים"]


def test_the_second_pass_does_not_fold_a_conditioned_copy_into_another_file_either():
    from chatbot_eval.rule_dedup import consolidate_duplicates

    result = _two_files(["לזוגות בלבד"], [])
    narrow, wide = sorted(result.rules, key=lambda rule: not rule.unexpressed_conditions)
    rules = [narrow, wide]
    assert consolidate_duplicates(_schema(), rules) == 0 and len(rules) == 2


CERT_TEXT = "מי שתעודת הכשירות שלו בתוקף זכאי להטבה."


def _cert_schema() -> ProfileSchema:
    return _schema(fields=[
        {"key": "cert", "label": "תעודת כשירות", "type": "date", "date_format": "%d/%m/%Y",
         "description": "תאריך  תפוגה של התעודה;\nהתעודה בתוקף כל עוד התאריך אינו עבר"},
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
    ], derived=[])


def test_a_field_description_reaches_the_prompt_and_the_prompt_says_to_express_before_giving_up():
    lines = [json.loads(line) for line in profile_field_lines(_cert_schema())]
    cert = next(line for line in lines if line["key"] == "cert")
    assert cert["description"] == "תאריך תפוגה של התעודה; התעודה בתוקף כל עוד התאריך אינו עבר"
    assert "description" not in next(line for line in lines if line["key"] == "kind")
    prompt = build_prompt(_cert_schema(), CHUNK)
    assert "as_of" in prompt and "EXPRESS BEFORE YOU GIVE UP" in prompt


def test_a_date_can_be_compared_with_the_question_date_and_is_checked_like_a_field_word():
    schema, chunk = _cert_schema(), Chunk("a.md#chunk-1", "a.md", "document", CERT_TEXT)
    valid = _candidate(key="cert", op="gte", values=("as_of",), quote="מי שתעודת הכשירות שלו בתוקף זכאי להטבה")
    rule, reason, _ = validate_candidate(valid, chunk, schema, "fp")
    assert reason is None and rule.when[0].values == ["as_of"]
    elsewhere = _candidate(key="cert", op="gte", values=("as_of",), quote="מי שבתוקף זכאי להטבה")
    assert validate_candidate(elsewhere, Chunk("a.md#chunk-1", "a.md", "document", "מי שבתוקף זכאי להטבה."), schema, "fp")[1] == "condition_not_in_quote"
    assert validate_candidate(_candidate(key="cert", op="in", values=("as_of",)), chunk, schema, "fp")[1] == "invalid_operator"
    assert validate_candidate(_candidate(key="cert", op="gte", values=("2026-13-40",)), chunk, schema, "fp")[1] == "invalid_value"


def test_as_of_is_the_pinned_date_so_a_certificate_is_valid_through_its_last_day():
    schema, rule = _cert_schema(), _rule(("cert", "gte", ["as_of"]))
    assert evaluate_rule(schema, rule, {"cert": "27/10/2026"}, AS_OF) is True
    assert evaluate_rule(schema, rule, {"cert": "26/10/2026"}, AS_OF) is False
    assert evaluate_rule(schema, rule, {"cert": "26/10/2026"}, AS_OF + dt.timedelta(days=-1)) is True
    assert evaluate_rule(schema, rule, {}, AS_OF) is None


def test_personas_for_an_as_of_rule_sit_on_both_sides_and_on_the_edge():
    schema, rule = _cert_schema(), _rule(("cert", "gte", ["as_of"]))
    personas, skipped = _personas_for(rule, schema)
    assert skipped is None
    verdicts = {item.role: evaluate_rule(schema, rule, item.persona.profile, AS_OF) for item in personas}
    assert verdicts["satisfies"] is True and verdicts["violates"] is False and verdicts["missing"] is None
    assert verdicts["boundary_satisfies"] is True and verdicts["boundary_violates"] is False


def _near_schema() -> ProfileSchema:
    return _schema(fields=[
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע", "מילואים בת קבע"],
         "covered_by": {"מילואים בת קבע": ["קבע"]}},
        {"key": "lone", "label": "חייל בודד", "type": "bool"},
    ], derived=[])


@pytest.mark.parametrize("op, values", [("eq", ["קבע"]), ("ne", ["קבע"]), ("in", ["קבע", "חובה"]), ("not_in", ["קבע"])])
def test_a_value_a_rules_value_usually_covers_is_in_no_persona_role(op, values):
    schema, rule = _near_schema(), _rule(("kind", op, values), ("lone", "eq", ["true"]))
    personas, skipped = _personas_for(rule, schema)
    assert skipped is None and personas
    assert all(item.persona.profile.get("kind") != "מילואים בת קבע" for item in personas)
    assert {item.role for item in personas} >= {"satisfies", "missing"}


def test_a_rule_that_names_the_near_value_itself_may_use_it():
    schema, rule = _near_schema(), _rule(("kind", "eq", ["מילואים בת קבע"]))
    personas, _ = _personas_for(rule, schema)
    assert next(item for item in personas if item.role == "satisfies").persona.profile["kind"] == "מילואים בת קבע"


def test_near_value_conflicts_name_the_key_the_value_and_the_covering_value():
    schema = _near_schema()
    assert near_value_conflicts(schema, _rule(("kind", "eq", ["קבע"])), {"kind": "מילואים בת קבע"}) == [("kind", "מילואים בת קבע", "קבע")]
    assert not near_value_conflicts(schema, _rule(("kind", "eq", ["קבע"])), {"kind": "חובה"})
    assert not near_value_conflicts(schema, _rule(("kind", "eq", ["חובה"])), {"kind": "מילואים בת קבע"})
    assert not near_value_conflicts(schema, _rule(("kind", "eq", ["קבע"])), {})


def test_a_rule_whose_only_counterexample_is_a_near_value_gets_no_violating_persona_and_is_not_skipped():
    schema = _schema(fields=[
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["קבע", "חובה", "מילואים בת קבע"],
         "covered_by": {"מילואים בת קבע": ["קבע"]}},
    ], derived=[])
    personas, skipped = _personas_for(_rule(("kind", "in", ["קבע", "חובה"])), schema)
    assert skipped is None and "violates" not in {item.role for item in personas}


OR_TEXT = "חייל בודד או חייל בשירות קבע זכאי לתוספת"


def _or_rule(exclusive=True, **kw) -> ProfileRule:
    return ProfileRule(
        id="R-or", source_id="a#1", file="a.md", location="d", consequence="c", quote="q", exclusive=exclusive,
        when=kw.get("when", []),
        any_of=[AnyOf(predicates=[RulePredicate(key="lone", op="eq", values=["true"]), RulePredicate(key="kind", op="eq", values=["קבע"])])],
    )


def test_a_rule_holds_when_any_alternative_holds_and_is_undecided_only_when_no_alternative_does():
    schema, rule = _schema(), _or_rule()
    verdict = lambda **profile: evaluate_rule(schema, rule, profile, AS_OF)
    assert verdict(lone=True, kind="חובה") is True and verdict(lone=False, kind="קבע") is True
    assert verdict(lone=False, kind="חובה") is False
    assert verdict(kind="קבע") is True and verdict(kind="חובה") is None and verdict() is None
    both = _or_rule(when=[RulePredicate(key="age", op="gte", values=["21"])])
    assert evaluate_rule(schema, both, {"kind": "קבע", "birth": "01/01/2010"}, AS_OF) is False  # when fails anyway
    assert decisive_fields(schema, rule) == ["lone", "kind"]


def test_alternatives_must_all_be_stated_in_the_quote_and_a_group_needs_two_of_them():
    schema, chunk = _schema(), Chunk("a.md#chunk-1", "a.md", "document", OR_TEXT)
    group = AnyOf(predicates=[RulePredicate(key="lone", op="eq", values=["true"]), RulePredicate(key="kind", op="eq", values=["קבע"])])
    candidate = _candidate(quote=OR_TEXT, consequence="זכאי לתוספת").model_copy(update={"when": [], "any_of": [group]})
    rule, reason, _ = validate_candidate(candidate, chunk, schema, "fp")
    assert reason is None and rule.any_of == [group] and rule.when == []
    again, _, _ = validate_candidate(
        candidate.model_copy(update={"any_of": [AnyOf(predicates=group.predicates[::-1])]}), chunk, schema, "fp")
    assert again.id == rule.id  # the order of the alternatives does not matter
    plain, _, _ = validate_candidate(_candidate(quote="חייל בגיל 21 ומעלה זכאי למענק"), CHUNK, schema, "fp")
    assert plain.any_of == [] and plain.id == rule_id(plain.when, plain.consequence, chunk.id)  # no any_of key: ids stay
    assert validate_candidate(candidate.model_copy(update={"any_of": [AnyOf(predicates=group.predicates[:1])]}), chunk, schema, "fp")[1] == "invalid_any_of"
    unnamed = candidate.model_copy(update={"quote": "חייל בשירות קבע זכאי לתוספת"})
    assert validate_candidate(unnamed, Chunk("a.md#chunk-1", "a.md", "document", unnamed.quote), schema, "fp")[1] == "condition_not_in_quote"
    assert validate_candidate(candidate.model_copy(update={"any_of": []}), chunk, schema, "fp")[1] == "empty_predicates"


def test_rules_that_differ_only_in_the_order_of_alternatives_are_duplicates():
    schema = _schema()
    flipped = _or_rule().model_copy(update={"any_of": [AnyOf(predicates=_or_rule().any_of[0].predicates[::-1])]})
    assert normalized_conditions(schema, [], _or_rule().any_of) == normalized_conditions(schema, [], flipped.any_of)
    assert normalized_conditions(schema, [], _or_rule().any_of) != normalized_conditions(schema, [], [])


def test_personas_meet_a_group_by_each_alternative_alone_fail_all_of_them_and_stay_consistent():
    schema, rule = _schema(), _or_rule()
    personas, skipped = _personas_for(rule)
    assert skipped is None
    by_role = {}
    for item in personas:
        by_role.setdefault(item.role, []).append(item.persona.profile)
        assert evaluate_rule(schema, rule, item.persona.profile, AS_OF) is {
            "satisfies": True, "satisfies_via": True, "violates": False, "missing": None}[item.role]
    assert by_role["satisfies"][0].get("lone") is True and by_role["satisfies"][0].get("kind") != "קבע"
    assert by_role["satisfies_via"][0].get("kind") == "קבע" and by_role["satisfies_via"][0].get("lone") is False
    assert by_role["violates"][0].get("lone") is False and by_role["violates"][0].get("kind") != "קבע"
    assert "lone" not in by_role["missing"][0] and "kind" not in by_role["missing"][0]


def test_a_rule_with_when_and_a_group_keeps_a_persona_per_when_condition_too():
    schema, rule = _schema(), _or_rule(when=[RulePredicate(key="age", op="gte", values=["21"])])
    personas, skipped = _personas_for(rule)
    assert skipped is None and {"satisfies", "satisfies_via", "violates", "missing"} <= {item.role for item in personas}
    wanted = {"satisfies": True, "satisfies_via": True, "boundary_satisfies": True, "violates": False, "boundary_violates": False, "missing": None}
    assert all(evaluate_rule(schema, rule, item.persona.profile, AS_OF) is wanted[item.role] for item in personas)


def _record_schema(absent_means="none") -> ProfileSchema:
    return _schema(fields=[
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע", "מילואים"]},
        {"key": "cert", "label": "תאריך תפוגת תעודה", "type": "date", "absent_means": absent_means},
    ], derived=[{"key": "cert_days", "label": "ימים עד תפוגת תעודה", "source": "cert", "derivation": "days_until"}])


@pytest.mark.parametrize("predicate, verdict", [
    (("cert", "gte", ["as_of"]), False), (("cert", "lt", ["as_of"]), False), (("cert", "ne", ["2026-01-01"]), True),
    (("cert_days", "gte", ["0"]), False),
])
def test_an_absent_field_that_means_no_record_is_decided_not_missing(predicate, verdict):
    rule = _rule(predicate)
    assert evaluate_rule(_record_schema(), rule, {"kind": "קבע"}, AS_OF) is verdict
    assert evaluate_rule(_record_schema("unknown"), rule, {"kind": "קבע"}, AS_OF) is None
    assert evaluate_rule(_record_schema(), rule, {"cert": "2027-01-01"}, AS_OF) is (predicate[1] in {"gte", "ne"})  # a present value is judged as always


def test_a_rule_on_a_no_record_field_gets_a_deliberate_absent_counterexample_not_a_clarify_persona():
    schema, rule = _record_schema(), _rule(("cert", "gte", ["as_of"]))
    personas, skipped = _personas_for(rule, schema)
    assert skipped is None
    assert "missing" not in {item.role for item in personas}
    absent = [item for item in personas if item.role == "violates" and "cert" not in item.persona.profile]
    assert len(absent) == 1 and evaluate_rule(schema, rule, absent[0].persona.profile, AS_OF) is False
    assert any(item.role == "violates" and "cert" in item.persona.profile for item in personas)  # a lapsed date too
    unknown_schema = _record_schema("unknown")
    assert "missing" in {item.role for item in _personas_for(rule, unknown_schema)[0]}
    assert not any(item.role == "violates" and "cert" not in item.persona.profile for item in _personas_for(rule, unknown_schema)[0])


def test_the_rule_prompt_says_what_absence_of_a_no_record_field_means():
    lines = profile_field_lines(_record_schema())
    assert sum("when_absent" in line for line in lines) == 2  # the date and the days derived from it
    assert not any("when_absent" in line for line in profile_field_lines(_record_schema("unknown")))


def _certificate_schema(twin: bool = True) -> ProfileSchema:
    data = {"fields": [
        {"key": "cert_end", "label": "תאריך תפוגת חייל בודד", "type": "date", "date_format": "%d/%m/%Y"},
        {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
        {"key": "visa_end", "label": "תאריך תפוגת אשרה", "type": "date", "date_format": "%d/%m/%Y"},
    ], "derived": [
        {"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since"},
        {"key": "visa_days", "label": "ימים עד תפוגת אשרה", "source": "visa_end", "derivation": "days_until"},
    ]}
    if twin:
        data["derived"].append({"key": "cert_days", "label": "ימים עד תפוגת חייל בודד", "source": "cert_end", "derivation": "days_until"})
    return ProfileSchema.model_validate(data)


@pytest.mark.parametrize("twin", [False, True])
def test_a_field_s_derived_twin_does_not_take_its_label_words_from_it(twin):
    """The days-left field computed from a date shares its words ("חייל", "בודד"); it must not make the date need its whole label (D70)."""
    schema = _certificate_schema(twin)
    quote = "חייל בודד זכאי ליום סידורים"
    assert predicate_stated(schema, RulePredicate(key="cert_end", op="gte", values=["as_of"]), quote)
    if twin:  # the twin's own check: a 1 must stand beside a distinctive word, and its source's label does not count against it
        one = RulePredicate(key="cert_days", op="lte", values=["1"])
        assert predicate_stated(schema, one, "חייל בודד עם יום אחד לתפוגה")
        assert not predicate_stated(schema, one, "אשרה עם יום אחד לתפוגה")


def test_label_words_still_count_against_unrelated_fields():
    schema = _certificate_schema()
    certificate = RulePredicate(key="cert_end", op="gte", values=["as_of"])
    visa = RulePredicate(key="visa_end", op="gte", values=["as_of"])
    assert not predicate_stated(schema, certificate, "תאריך תפוגת האשרה קרוב")  # only words the other expiry date shares
    assert predicate_stated(schema, visa, "תאריך תפוגת האשרה קרוב")
    assert not predicate_stated(schema, visa, "חייל בודד זכאי ליום סידורים")


def _duration_schema() -> ProfileSchema:
    return ProfileSchema.model_validate({
        "fields": [
            {"key": "entry", "label": "תאריך כניסה לקבע", "type": "date", "date_format": "%d/%m/%Y"},
            {"key": "discharge", "label": "תאריך שחרור מהצבא", "type": "date", "date_format": "%d/%m/%Y"},
            {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
            {"key": "children", "label": "מספר ילדים", "type": "number", "positive_aliases": ["הורה"]},
        ],
        "derived": [
            {"key": "tenure_months", "label": "ותק בקבע בחודשים", "source": "entry", "derivation": "months_since"},
            {"key": "tenure_years", "label": "ותק בקבע בשנים", "source": "entry", "derivation": "years_since"},
            {"key": "left_days", "label": "ימים עד שחרור", "source": "discharge", "derivation": "days_until"},
        ],
    })


@pytest.mark.parametrize("key, op, value, quote, stated", [
    ("tenure_months", "gte", "36", "בעל ותק של 3 שנים בקבע", True),  # years for a field of months
    ("tenure_months", "gte", "36", "בעל ותק של שלוש שנים בקבע", True),
    ("tenure_months", "gte", "24", "ותק של שנתיים לפחות", True),
    ("tenure_months", "gt", "35", "בעל ותק של 3 שנים בקבע", True),  # the neighbour rule works after converting
    ("tenure_months", "gte", "38", "בעל ותק של 3 שנים בקבע", False),
    ("tenure_months", "gte", "48", "בעל ותק של 3 שנים בקבע", False),
    ("tenure_months", "gte", "12", "ותק של שנה בקבע לפחות", True),  # a bare "שנה" is one year beside a word of the field
    ("tenure_months", "gte", "12", "מענק פעם בשנה לבעלי ותק", False),  # "per year" is no length of time
    ("tenure_months", "gte", "12", "ותק קצר ולכן אחרי שנה אחת של מחלה", False),  # a year far from the field word
    ("tenure_months", "gte", "16", "ותק של שנה וארבעה חודשים לפחות", True),  # a sum
    ("tenure_months", "gte", "45", "ותק של 3 שנים ו-9 חודשים", True),
    ("tenure_months", "lt", "6", "ותק של פחות מששת החודשים הראשונים", True),
    ("tenure_years", "gte", "3", "בעל ותק של 36 חודשים", True),  # months for a field of years
    ("tenure_years", "gte", "3", "בעל ותק של 40 חודשים", False),
    ("left_days", "lte", "14", "נותרו שבועיים לשחרור", True),  # weeks for a field of days
    ("left_days", "lte", "7", "נותר שבוע לשחרור", True),
    ("left_days", "lte", "365", "נותרה שנה לשחרור", True),  # calendar units cover a range of days
    ("left_days", "lte", "400", "נותרה שנה לשחרור", False),
    ("children", "gte", "36", "ילדים בגיל 3 שנים", False),  # a field with no unit of time converts nothing
])
def test_a_time_given_in_another_unit_states_the_derived_field_s_number(key, op, value, quote, stated):
    assert predicate_stated(_duration_schema(), RulePredicate(key=key, op=op, values=[value]), quote) is stated


@pytest.mark.parametrize("op, value, quote, stated", [
    ("gte", "1", "הורה לילד זכאי", True),  # the schema lists "הורה" as a word that states a parent
    ("gte", "1", "הורים לילדים זכאים", True),  # by stem
    ("gt", "0", "הורה לילד זכאי", True),
    ("gte", "2", "הורה לילד זכאי", False),  # "at least 1" only
    ("eq", "0", "הורה לילד זכאי", False),
    ("gte", "1", "משפחה עם ילד זכאית", False),  # the label word alone still states no number
])
def test_a_positive_alias_states_at_least_one(op, value, quote, stated):
    assert predicate_stated(_duration_schema(), RulePredicate(key="children", op=op, values=[value]), quote) is stated


def _on_the_edge(**extra) -> dict:
    return {"birth": "27/10/1991", **extra}  # turns 35 on AS_OF


def test_two_bands_with_different_other_conditions_still_share_an_edge_a_persona_meets_both_on():
    """D72: "up to 2" and "2 to 6 for a parent" are one table; a parent with a child of 2 belongs to both."""
    schema = _schema()
    up_to = _band("R-up", ("age", "lte", ["35"]))
    from_35 = _band("R-from", ("age", "gte", ["35"]), ("lone", "eq", ["true"]))
    lone, other = _on_the_edge(lone=True), _on_the_edge(lone=False)
    assert [r.id for r in band_edge_conflicts(schema, up_to, lone, AS_OF, [up_to, from_35])] == ["R-from"]
    assert [r.id for r in band_edge_conflicts(schema, from_35, lone, AS_OF, [up_to, from_35])] == ["R-up"]
    assert not band_edge_conflicts(schema, up_to, other, AS_OF, [up_to, from_35])  # this persona fails the other rest
    assert not band_edge_conflicts(schema, up_to, _on_the_edge(), AS_OF, [up_to, from_35])  # and one without the field is not known to meet it


def test_a_band_that_is_still_being_built_reads_the_other_rest_only_on_fields_it_does_not_read_itself():
    schema = _schema()
    up_to = _band("R-up", ("age", "lte", ["35"]), ("kind", "in", ["חובה", "קבע"]))
    from_35 = _band("R-from", ("age", "gte", ["35"]), ("kind", "eq", ["קבע"]), ("lone", "eq", ["true"]))
    candidate = _on_the_edge(kind="חובה", lone=False)
    # `lone` is not read by up_to, so its value counts; `kind` is, and the finished persona may take קבע for it.
    assert not band_edge_conflicts(schema, up_to, candidate, AS_OF, [from_35], decided=False)
    assert band_edge_conflicts(schema, up_to, {**candidate, "lone": True}, AS_OF, [from_35], decided=False)
    assert not band_edge_conflicts(schema, up_to, {**candidate, "lone": True}, AS_OF, [from_35])  # a finished persona with kind חובה


def test_two_bands_that_both_start_at_the_value_do_not_split_anything_there():
    schema = _schema()
    first = _band("R-1", ("age", "gte", ["35"]))
    second = _band("R-2", ("age", "gte", ["35"]), ("lone", "eq", ["true"]))
    assert not band_edge_conflicts(schema, first, _on_the_edge(lone=True), AS_OF, [first, second])
    ends = _band("R-3", ("age", "lte", ["35"]), ("lone", "eq", ["true"]))
    assert [r.id for r in band_edge_conflicts(schema, first, _on_the_edge(lone=True), AS_OF, [first, ends])] == ["R-3"]


def test_personas_stay_off_an_edge_that_a_neighbour_with_other_conditions_shares():
    schema = _schema()
    up_to = _band("R-up", ("age", "lte", ["35"]))
    from_35 = _band("R-from", ("age", "gte", ["35"]), ("age", "lte", ["45"]), ("lone", "eq", ["true"]))
    base, _ = synthesize_personas(schema, AS_OF, seed=1)
    for rule in (up_to, from_35):
        personas, skipped = rule_personas(schema, rule, AS_OF, base, seed=1, limit=8, other_rules=[up_to, from_35])
        assert skipped is None
        for item in personas:
            profile = item.persona.profile
            met = evaluate_rule(schema, up_to, profile, AS_OF) and evaluate_rule(schema, from_35, profile, AS_OF)
            assert not met, f"{item.role} meets both bands at age {derive(schema, profile, AS_OF)['age']}"


def test_an_enum_alternative_needs_every_listed_value_named_or_its_label_stated():
    """D73: a partner's relation listed as a proxy for "a partner or child with a disability" named only one of its values."""
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "relation", "label": "קרבה לבן זוג", "type": "enum", "values": ["בעל", "אישה", "ידוע בציבור"]},
        {"key": "disabled", "label": "ילד בעל מוגבלות", "type": "bool"},
        {"key": "lone", "label": "חייל בודד", "type": "bool"},
    ]})
    quote = "בן זוג ידוע בציבור או ילד בעל מוגבלות זכאים לרכב"
    chunk = Chunk("a.md#chunk-1", "a.md", "document", quote)
    disabled = RulePredicate(key="disabled", op="eq", values=["true"])

    def reason(*values: str, op: str = "in", where: str = "any_of") -> str | None:
        predicate = RulePredicate(key="relation", op=op, values=list(values))
        groups = {"when": [predicate], "any_of": []} if where == "when" else {"when": [], "any_of": [AnyOf(predicates=[predicate, disabled])]}
        candidate = _candidate(quote=quote, consequence="זכאי לרכב").model_copy(update=groups)
        return validate_candidate(candidate, chunk, schema, "fp")[1]

    assert reason("ידוע בציבור", op="eq") is None  # the one value it lists is named
    assert reason("בעל", "אישה", "ידוע בציבור") == "condition_not_in_quote"  # two values the quote never names
    assert reason("ידוע בציבור", "אישה") == "condition_not_in_quote"  # naming one of them is not enough
    assert reason("בעל", "אישה", "ידוע בציבור", where="when") is None  # a plain condition keeps the looser check


def test_an_alternative_stated_by_its_label_needs_no_value_named():
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "celiac", "label": "צליאק", "type": "enum", "values": ["מאושר", "בבדיקה"]},
        {"key": "food", "label": "רגישות למזון", "type": "enum", "values": ["מאושר", "בבדיקה"]},
    ]})
    quote = "חיילים עם רגישות למזון או צליאק זכאים להסדרי הזנה"
    chunk = Chunk("a.md#chunk-1", "a.md", "document", quote)
    group = AnyOf(predicates=[RulePredicate(key="food", op="in", values=["מאושר", "בבדיקה"]), RulePredicate(key="celiac", op="eq", values=["מאושר"])])
    candidate = _candidate(quote=quote, consequence="זכאים להסדרי הזנה").model_copy(update={"when": [], "any_of": [group]})
    assert validate_candidate(candidate, chunk, schema, "fp")[1] is None


def test_two_touching_bands_leave_a_gap_on_the_one_value_neither_holds():
    """D74: "over 35" and "under 35" say nothing about exactly 35; "up to 34" and "from 36" say nothing about 35."""
    schema = _schema()
    over, under = _band("R-over", ("age", "gt", ["35"])), _band("R-under", ("age", "lt", ["35"]))
    on_the_edge, below, above = _on_the_edge(), {"birth": "27/10/1992"}, {"birth": "27/10/1990"}
    assert [r.id for r in band_gap_conflicts(schema, over, on_the_edge, AS_OF, [over, under])] == ["R-under"]
    assert [r.id for r in band_gap_conflicts(schema, under, on_the_edge, AS_OF, [over, under])] == ["R-over"]
    assert not band_gap_conflicts(schema, over, below, AS_OF, [over, under])  # 34 is "under 35": a counterexample with an answer
    assert not band_gap_conflicts(schema, under, above, AS_OF, [over, under])
    assert not band_gap_conflicts(schema, over, above, AS_OF, [over, under])  # 36 meets the rule, no counterexample to doubt
    up_to, from_36 = _band("R-up", ("age", "lte", ["34"])), _band("R-from", ("age", "gte", ["36"]))
    assert [r.id for r in band_gap_conflicts(schema, up_to, on_the_edge, AS_OF, [up_to, from_36])] == ["R-from"]
    wide = _band("R-wide", ("age", "gte", ["37"]))  # 35 and 36 are both open: a band may be missing, not a gap point
    assert not band_gap_conflicts(schema, up_to, on_the_edge, AS_OF, [up_to, wide])
    overlapping = _band("R-overlap", ("age", "gte", ["35"]))  # two inclusive bands share 35: an edge (D57), not a gap
    assert not band_gap_conflicts(schema, _band("R-lte", ("age", "lte", ["35"])), on_the_edge, AS_OF, [overlapping])


def test_a_gap_needs_the_neighbour_s_other_conditions_and_no_band_of_the_same_file_that_holds_the_value():
    schema = _schema()
    over = _band("R-over", ("age", "gt", ["35"]))
    under_lone = _band("R-under", ("age", "lt", ["35"]), ("lone", "eq", ["true"]))
    assert band_gap_conflicts(schema, over, _on_the_edge(lone=True), AS_OF, [over, under_lone])
    assert not band_gap_conflicts(schema, over, _on_the_edge(lone=False), AS_OF, [over, under_lone])  # not a neighbour for this user
    assert not band_gap_conflicts(schema, over, _on_the_edge(), AS_OF, [over, under_lone])  # not known to meet its rest
    exactly = _band("R-exact", ("age", "eq", ["35"]))
    assert not band_gap_conflicts(schema, over, _on_the_edge(lone=True), AS_OF, [over, under_lone, exactly])  # the table has a 35 band
    elsewhere = exactly.model_copy(update={"file": "other.md"})  # another document's 35 is another table
    assert band_gap_conflicts(schema, over, _on_the_edge(lone=True), AS_OF, [over, under_lone, elsewhere])
    unfinished = _band("R-unfinished", ("age", "lt", ["35"])).model_copy(update={"unexpressed_conditions": ["דרגה"]})
    assert band_gap_conflicts(schema, over, _on_the_edge(), AS_OF, [over, unfinished])  # it still shows the table has a band there


def test_a_gap_reads_dates_against_as_of_and_fractions_only_where_both_bounds_are_exclusive():
    schema = _schema(fields=[
        {"key": "score", "label": "ציון", "type": "number"},
        {"key": "valid_until", "label": "תוקף תעודה", "type": "date"},
    ], derived=[])
    gone, valid = _band("R-gone", ("valid_until", "lt", ["as_of"])), _band("R-valid", ("valid_until", "gt", ["as_of"]))
    assert band_gap_conflicts(schema, gone, {"valid_until": AS_OF.isoformat()}, AS_OF, [gone, valid])  # the day itself
    assert not band_gap_conflicts(schema, gone, {"valid_until": "2030-01-01"}, AS_OF, [gone, valid])
    low, high = _band("R-low", ("score", "lt", ["2.5"])), _band("R-high", ("score", "gt", ["2.5"]))
    assert band_gap_conflicts(schema, low, {"score": 2.5}, AS_OF, [low, high])
    assert not band_gap_conflicts(schema, low, {"score": 3}, AS_OF, [low, high])
    inclusive = _band("R-inclusive", ("score", "gte", ["2.5"]))
    assert not band_gap_conflicts(schema, low, {"score": 2.5}, AS_OF, [low, inclusive])


def test_a_persona_never_stands_on_the_gap_of_two_touching_bands_as_a_counterexample():
    """Round 6b, corpus B: "over 3 years" and "under 3 years" both gave the user with exactly 36 months a "does not apply"."""
    schema = _schema()
    over = _band("R-over", ("age", "gt", ["35"]))
    under = _band("R-under", ("age", "lt", ["35"]))
    base, _ = synthesize_personas(schema, AS_OF, seed=1)
    for rule in (over, under):
        alone, _ = rule_personas(schema, rule, AS_OF, base, seed=1, limit=8)
        assert any(item.role == "violates" and derive(schema, item.persona.profile, AS_OF)["age"] == 35 for item in alone)
        personas, skipped = rule_personas(schema, rule, AS_OF, base, seed=1, limit=8, other_rules=[over, under])
        assert skipped is None
        counterexamples = [derive(schema, item.persona.profile, AS_OF)["age"] for item in personas if item.role.endswith("violates")]
        assert counterexamples and 35 not in counterexamples
        assert all(evaluate_rule(schema, rule, item.persona.profile, AS_OF) is not None for item in personas if item.role != "missing")


def test_the_clarify_persona_of_a_rule_is_missing_a_field_the_chatbot_may_ask_for_never_a_no_record_one():
    """D75: with a certificate date (absent = no record) read first, the rule once got no clarify persona at all."""
    schema = _record_schema()
    rule = _rule(("cert", "gte", ["as_of"]), ("kind", "eq", ["קבע"]), exclusive=True)
    personas, skipped = _personas_for(rule, schema)
    assert skipped is None
    missing = [item for item in personas if item.role == "missing"]
    assert [item.variable for item in missing] == ["kind"]
    assert "kind" not in missing[0].persona.profile and "cert" in missing[0].persona.profile
    assert evaluate_rule(schema, rule, missing[0].persona.profile, AS_OF) is None
    unknown = _personas_for(rule, _record_schema("unknown"))[0]
    assert [item.variable for item in unknown if item.role == "missing"] == ["cert", "kind"]  # unchanged where absence is unknown
    only_certificate = _rule(("cert", "gte", ["as_of"]))
    assert not [item for item in _personas_for(only_certificate, schema)[0] if item.role == "missing"]


def test_an_any_of_of_a_no_record_field_and_an_askable_one_gets_a_clarify_persona_for_the_askable_field():
    schema = _schema(fields=[
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע", "מילואים"]},
        {"key": "cert", "label": "תאריך תפוגת תעודה", "type": "date", "absent_means": "none"},
    ], derived=[])
    rule = _rule().model_copy(update={"when": [], "any_of": [AnyOf(predicates=[
        RulePredicate(key="kind", op="eq", values=["קבע"]), RulePredicate(key="cert", op="gte", values=["as_of"]),
    ])]})
    personas, skipped = _personas_for(rule, schema)
    assert skipped is None
    missing = [item for item in personas if item.role == "missing"]
    assert [item.variable for item in missing] == ["kind"]
    assert "cert" not in missing[0].persona.profile and evaluate_rule(schema, rule, missing[0].persona.profile, AS_OF) is None


def _file_chunk(file: str, number: int, text: str) -> Chunk:
    return Chunk(f"{file}#chunk-{number}", file, "document", text)


SICK_A = "ילדים עד גיל 16 זכאים ל-18 ימי מחלה"
SICK_B = "בטבלה: ילדים עד גיל 16 זכאים ל-18 ימי מחלה בשנה"


def _sick_copies():
    first = _candidate(
        values=("16",), op="lte", quote=SICK_A, consequence="מכסת ימי מחלת ילד שנתית עד גיל 16 היא 18 ימי מחלה",
        otherwise="לבעלי ילד אחד המכסה היא 16 ימי מחלה",
    )
    second = _candidate(
        values=("16",), op="lte", quote=SICK_B, consequence="מכסת ימי מחלת הילד השנתית היא 18 ימי מחלה על חשבון ימי המחלה הצבורים",
        otherwise="למשרת עם ילד אחד המכסה היא 16 ימי מחלה",
    )
    return first, second


def test_a_numeric_band_restated_in_another_chunk_of_one_file_merges_when_the_quote_is_shared_and_the_numbers_nest():
    """D77. Round 6 corpus B: the sick-child quota table, found in two overlapping chunks of one file, gave two question sets."""
    first, second = _sick_copies()
    assert consequence_similarity(first.consequence, second.consequence) == 0.0  # the numbers (16, 18) and (18) differ
    chunks = [_file_chunk("a.md", 1, SICK_A + "."), _file_chunk("a.md", 2, SICK_B + ".")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "a.md#chunk-2": [second]}), "m")
    assert len(result.rules) == 1 and result.rules[0].other_sources == ["a.md#chunk-2"]
    different_quote = second.model_copy(update={"quote": "מכסת ימי מחלה לילדים עד גיל 16"})  # no shared quote, one shared number: apart
    chunks = [_file_chunk("a.md", 1, SICK_A + "."), _file_chunk("a.md", 2, "מכסת ימי מחלה לילדים עד גיל 16. " + SICK_B + ".")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "a.md#chunk-2": [different_quote]}), "m")
    assert len(result.rules) == 2


def test_two_rights_of_one_band_in_one_chunk_or_with_different_numbers_stay_apart_in_one_file():
    first, second = _sick_copies()
    same_chunk = [_file_chunk("a.md", 1, SICK_A + ". " + SICK_B + ".")]
    assert len(extract_rules(same_chunk, _schema(), _ByChunk({"a.md#chunk-1": [first, second]}), "m").rules) == 2  # a chunk lists a right once
    other_amount = second.model_copy(update={"consequence": second.consequence.replace("18", "20")})
    chunks = [_file_chunk("a.md", 1, SICK_A + "."), _file_chunk("a.md", 2, SICK_B + ".")]
    assert len(extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "a.md#chunk-2": [other_amount]}), "m").rules) == 2


MONTHS_A = "חייל עד גיל 30 זכאי לתגמול כספי פי 2 בחודשים ה-31 וה-32 לשירות"
MONTHS_B = "עד גיל 30 דמי הקיום הבסיסיים בחודשים ה-31 וה-32 לשירותו מוכפלים"


def test_a_band_restated_without_a_shared_quote_merges_only_with_two_shared_numbers_and_similar_facts():
    """D77. The 32-month extension: a table row and the sentence that restates it share the months, not the wording."""
    first = _candidate(values=("30",), op="lte", quote=MONTHS_A, consequence="זכאי לתגמול כספי בגובה פי 2 בחודשים ה-31 וה-32 לשירות")
    second = _candidate(values=("30",), op="lte", quote=MONTHS_B, consequence="זכאי לכפל דמי הקיום הבסיסיים בחודשים ה-31 וה-32 לשירותו")
    chunks = [_file_chunk("a.md", 1, MONTHS_A + "."), _file_chunk("a.md", 2, MONTHS_B + ".")]

    def rules_of(other):
        return extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "a.md#chunk-2": [other]}), "m").rules

    assert len(rules_of(second)) == 1
    one_number = second.model_copy(update={"consequence": "זכאי לכפל דמי הקיום הבסיסיים בחודש ה-31 לשירותו"})
    assert len(rules_of(one_number)) == 2  # only one number in common
    other_right = second.model_copy(update={"consequence": "זכאי לשהות בבית החייל עד 3 חודשים, ובחודשים ה-31 וה-32 לשירות מקבל תגמול כספי"})
    assert len(rules_of(other_right)) == 2  # the numbers do not nest: another right that mentions the same months


def test_a_band_copy_that_gained_its_closing_band_later_is_compared_again_with_the_other_file():
    """D77: the copy arrived without `otherwise`, got one from a later passage of its own file, and was never compared again."""
    first, second = _two_band_copies()
    bare = first.model_copy(update={"otherwise": "", "otherwise_reason": "the text names who gets it"})
    chunks = [_file_chunk("a.md", 1, BAND_A + "."), _file_chunk("b.md", 1, BAND_B + "."), _file_chunk("a.md", 2, BAND_A + ".")]
    llm = _ByChunk({"a.md#chunk-1": [bare], "b.md#chunk-1": [second], "a.md#chunk-2": [first]})
    result = extract_rules(chunks, _schema(), llm, "m")
    assert len(result.rules) == 1 and set(result.rules[0].other_sources) == {"a.md#chunk-2", "b.md#chunk-1"}
    assert result.diagnostics["rules_merged_duplicates"] == 2


TRAIN_A = "חייל עד גיל 50 מחויב בקורס ההכשרה הבסיסי"
TRAIN_B = "עד גיל 50 חובה להשלים את קורסי ההכשרה"


def test_a_second_band_of_a_table_seen_in_both_files_merges_at_a_lower_bar():
    """D77. Round 6b corpus B: the training-duty table was merged for its first band and kept twice for the next."""
    first, second = _two_band_copies()
    third = _candidate(
        values=("50",), op="lte", quote=TRAIN_A, otherwise="מי שמעל גיל 50 פטור מקורס ההכשרה אם אופיו אינו מאפשר זאת",
        consequence="מחויב בקורס ההכשרה הבסיסי כפי שייקבע ואינו מחויב בקורסים שאינם קשורים לתפקידו",
    )
    fourth = _candidate(
        values=("50",), op="lte", quote=TRAIN_B, otherwise="משרת בגיל מעל 50 חייב בכל הקורסים וללא הקלות בשחרור לבית",
        consequence="חובה להשלים את קורסי ההכשרה הנדרשים לתפקיד, ובקורס עם לינה יש שחרור לביתו בימי חמישי",
    )
    plain = consequence_similarity(third.consequence, fourth.consequence, nested_numbers=True)
    joint = consequence_similarity(f"{third.consequence} {third.otherwise}", f"{fourth.consequence} {fourth.otherwise}", nested_numbers=True)
    assert 0.12 <= plain and 0.15 <= joint < 0.2  # below the D62 bar, above the corroborated one

    def rules_of(*pairs):
        chunks = [_file_chunk("a.md", 1, ". ".join(c.quote for c, _ in pairs) + "."), _file_chunk("b.md", 1, ". ".join(c.quote for _, c in pairs) + ".")]
        llm = _ByChunk({"a.md#chunk-1": [a for a, _ in pairs], "b.md#chunk-1": [b for _, b in pairs]})
        return extract_rules(chunks, _schema(), llm, "m").rules

    assert len(rules_of((third, fourth))) == 2  # no other band of this table merged: the D62 bar applies
    both = rules_of((first, second), (third, fourth))
    assert len(both) == 2 and all(rule.other_sources == ["b.md#chunk-1"] for rule in both)


def _split_sides(otherwise_a: str = "מי שמלאו לו 40 זכאי לרכיב ההשלמה בהתאם לכללים הקיימים"):
    under = _candidate(
        key="kind", op="eq", values=("קבע",), quote="משרת קבע שטרם מלאו לו 40 זכאי לרכיב ההשלמה בהתאם למודל החדש",
        consequence="זכאי לרכיב ההשלמה בהתאם למודל החדש", otherwise=otherwise_a, unexpressed_conditions=["טרם מלאו לו 40"],
    )
    over = _candidate(
        key="kind", op="eq", values=("קבע",), quote="משרת קבע שמלאו לו 40 זכאי לרכיב ההשלמה בהתאם לכללים הקיימים",
        consequence="זכאי לרכיב ההשלמה בהתאם לכללים הקיימים",
        otherwise="משרת קבע שטרם מלאו לו 40 זכאי לרכיב ההשלמה בהתאם למודל החדש", unexpressed_conditions=["מלאו לו 40"],
    )
    return under, over


def test_the_two_sides_of_one_split_are_not_merged_as_duplicates_even_when_their_conditions_read_alike():
    """D77. Round 6b corpus B: "under 40: the new model" and "40 or more: the current rules" were one rule."""
    under, over = _split_sides()
    assert consequence_similarity(under.consequence, over.consequence) >= 0.5  # alike enough to pass D56's bar
    chunks = [_file_chunk("a.md", 1, under.quote + "."), _file_chunk("a.md", 2, over.quote + ".")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [under], "a.md#chunk-2": [over]}), "m")
    assert len(result.rules) == 2 and result.diagnostics["rules_merged_duplicates"] == 0


def test_a_short_consequence_that_repeats_inside_its_own_closing_band_still_merges_with_its_copy():
    first = _candidate(
        key="kind", op="eq", values=("קבע",), quote="משרת קבע זכאי למענק", consequence="זכאי למענק", otherwise="מי שאינו משרת קבע אינו זכאי למענק",
    )
    second = _candidate(
        key="kind", op="eq", values=("קבע",), quote="לקבע מגיע מענק חודשי", consequence="זכאי למענק חודשי", otherwise="מי שאינו משרת קבע אינו זכאי למענק חודשי",
    )
    chunks = [_file_chunk("a.md", 1, "משרת קבע זכאי למענק."), _file_chunk("a.md", 2, "לקבע מגיע מענק חודשי.")]
    result = extract_rules(chunks, _schema(), _ByChunk({"a.md#chunk-1": [first], "a.md#chunk-2": [second]}), "m")
    assert len(result.rules) == 1


# --- D116: the population the chatbot serves ---------------------------------------------------------------------

CAREER_QUOTE = "חייל בגיל 21 ומעלה זכאי למענק"
CAREER = [{"key": "kind", "op": "in", "values": ["קבע", "מילואים"]}]


def _career_schema(**extra) -> ProfileSchema:
    return _schema(population=CAREER, **extra)


def _career_candidate(*predicates, quote=CAREER_QUOTE) -> RuleCandidate:
    return RuleCandidate(
        when=[RulePredicate(key=k, op=o, values=list(v)) for k, o, v in predicates], consequence="זכאי למענק",
        otherwise="", otherwise_reason="r", unexpressed_conditions=[], quote=quote,
    )


def test_a_condition_that_restates_the_population_is_dropped_and_counted_not_a_reason_to_reject_the_rule():
    """D116. Round 10 corpus B: the model added `service_type` = קבע for a corpus of career soldiers; the quote never says it."""
    schema = _career_schema()
    checked = check_candidate(
        _career_candidate(("age", "gte", ["21"]), ("kind", "in", ["קבע", "מילואים"])), CHUNK, schema, "fp",
    )
    assert checked.reason is None and [p.key for p in checked.rule.when] == ["age"]
    assert checked.population == [("kind", "restates")]
    guess = check_candidate(_career_candidate(("age", "gte", ["21"]), ("kind", "eq", ["קבע"])), CHUNK, schema, "fp")
    assert guess.reason is None and [p.key for p in guess.rule.when] == ["age"], "a guess at the document's population is not a condition"
    assert guess.population == [("kind", "unstated")]
    without = validate_candidate(_career_candidate(("age", "gte", ["21"]), ("kind", "eq", ["קבע"])), CHUNK, _schema(), "fp")
    assert without[0] is None and without[1] == "condition_not_in_quote", "no population declared: the old rejection stands"


def test_a_condition_on_a_population_field_that_the_quote_names_stays_a_condition():
    schema = _career_schema()
    text = "חייל בקבע בגיל 21 ומעלה זכאי למענק"
    chunk = Chunk("a.md#chunk-1", "a.md", "document", text)
    checked = check_candidate(_career_candidate(("age", "gte", ["21"]), ("kind", "eq", ["קבע"]), quote=text), chunk, schema, "fp")
    assert checked.reason is None and [p.key for p in checked.rule.when] == ["age", "kind"] and checked.population == []


def test_a_rule_whose_every_condition_restates_the_population_holds_for_everyone_and_is_rejected_by_name():
    checked = check_candidate(_career_candidate(("kind", "in", ["קבע", "מילואים"])), CHUNK, _career_schema(), "fp")
    assert checked.rule is None and checked.reason == "restates_population"
    result = extract_rules([CHUNK], _career_schema(), _FakeLLM([_career_candidate(("kind", "in", ["קבע", "מילואים"]))]), "m")
    assert result.rules == [] and result.diagnostics["rejected"] == {"restates_population": 1}
    assert result.diagnostics["population_dropped"] == {"kind": {"restates": 1}}


def test_the_prompt_tells_the_model_the_population_and_a_schema_without_one_keeps_its_prompt_and_fingerprint():
    from chatbot_eval.profiles import schema_fingerprint
    prompt = build_prompt(_career_schema(), CHUNK)
    assert "USER POPULATION" in prompt and '"key": "kind", "label": "סוג שירות", "op": "in", "values": ["קבע", "מילואים"]' in prompt
    assert "unexpressed_conditions" in prompt[prompt.index("USER POPULATION"):prompt.index("EVIDENCE:\n")]
    plain = build_prompt(_schema(), CHUNK)
    assert "USER POPULATION" not in plain and "\n\nEVIDENCE:\n" in plain
    assert schema_fingerprint(_career_schema()) != schema_fingerprint(_schema())
    assert "population" not in json.dumps(_schema().model_dump(mode="json", exclude={"population"}))
    assert prompt_fingerprint(_career_schema()) != prompt_fingerprint(_schema())


@pytest.mark.parametrize("op, values, restates", [
    ("in", ["קבע", "מילואים"], True), ("in", ["קבע", "מילואים", "חובה"], True), ("eq", ["קבע"], False),
    ("ne", ["חובה"], True), ("not_in", ["חובה"], True), ("ne", ["קבע"], False), ("in", ["חובה", "קבע"], False),
])
def test_a_predicate_restates_the_population_when_every_user_of_it_meets_the_predicate(op, values, restates):
    from chatbot_eval.rule_population import restates_population
    assert restates_population(_career_schema(), RulePredicate(key="kind", op=op, values=values)) is restates


def test_a_population_on_a_number_and_a_flag_is_compared_by_value_and_a_bad_population_fails_to_load():
    from chatbot_eval.rule_population import restates_population
    adults = _schema(population=[{"key": "age", "op": "gte", "values": ["18"]}, {"key": "lone", "op": "eq", "values": ["true"]}])
    assert restates_population(adults, RulePredicate(key="age", op="gte", values=["16"]))
    assert restates_population(adults, RulePredicate(key="age", op="gt", values=["17.5"]))
    assert not restates_population(adults, RulePredicate(key="age", op="gte", values=["21"]))
    assert restates_population(adults, RulePredicate(key="lone", op="eq", values=["true"]))
    assert not restates_population(adults, RulePredicate(key="lone", op="eq", values=["false"]))
    assert not restates_population(adults, RulePredicate(key="kind", op="eq", values=["קבע"]))  # a field the population does not constrain
    from chatbot_eval.profiles import schema_errors
    bad = _schema(population=[
        {"key": "nope", "op": "eq", "values": ["x"]}, {"key": "kind", "op": "gt", "values": ["קבע"]},
        {"key": "kind", "op": "eq", "values": ["אחר"]}, {"key": "birth", "op": "lt", "values": ["2000-01-01"]},
        {"key": "age", "op": "gte", "values": ["x"]},
    ])
    errors = " | ".join(schema_errors(bad))
    for part in ("nope", "operator 'gt'", "not one of the field's values", "not dates", "takes numbers"):
        assert part in errors


def test_personas_always_meet_the_population_and_never_lack_its_field():
    from chatbot_eval.rule_population import population_met
    schema = _career_schema()
    base, _ = synthesize_personas(schema, AS_OF, seed=1)
    assert base and all(persona.profile["kind"] in {"קבע", "מילואים"} for persona in base)
    rule = ProfileRule(
        id="R-p", source_id="a#1", file="a.md", location="d", consequence="c", quote=CAREER_QUOTE, exclusive=True,
        when=[RulePredicate(key="kind", op="eq", values=["קבע"]), RulePredicate(key="age", op="gte", values=["21"])],
    )
    chosen, skipped = rule_personas(schema, rule, AS_OF, base, seed=1, limit=8)
    assert skipped is None and chosen
    assert all(population_met(schema, item.persona.profile, AS_OF) for item in chosen)
    violators = [item for item in chosen if item.role == "violates"]
    assert any(item.persona.profile["kind"] == "מילואים" for item in violators), "the counterexample for kind is inside the population"
    assert not any(item.role == "missing" and item.variable == "kind" for item in chosen), "the platform always sends the population's field"
    assert any(item.role == "missing" and item.variable == "birth" for item in chosen)
    outside = rule.model_copy(update={"when": [RulePredicate(key="kind", op="eq", values=["חובה"])]})
    assert rule_personas(schema, outside, AS_OF, base, seed=1, limit=8)[1] == "rule_unsatisfiable"


# --- D117: a condition the quote does not name ------------------------------------------------------------------

UNNAMED_TEXT = "חייל בגיל 21 ומעלה זכאי למענק. חייל בודד זכאי לתוספת."


class _Scripted:
    """A model that returns the batch for the extraction prompt and `second` (or fails) for the redraft note."""

    def __init__(self, first, second=None):
        self.first, self.second, self.prompts = first, second, []

    def generate(self, prompt, schema, model):
        self.prompts.append((schema.__name__, prompt))
        if schema is RuleBatch:
            return RuleBatch(rules=[self.first])
        if self.second is None:
            raise RuntimeError("no redraft")
        return self.second


def _unnamed(**kw) -> RuleCandidate:
    return RuleCandidate(
        when=[RulePredicate(key="age", op="gte", values=["21"]), RulePredicate(key="kind", op="eq", values=["קבע"])],
        consequence="זכאי למענק", otherwise="", otherwise_reason="r", unexpressed_conditions=kw.get("unexpressed", []),
        quote=kw.get("quote", "חייל בגיל 21 ומעלה זכאי למענק"),
    )


def test_a_condition_the_quote_does_not_name_is_stated_by_the_heading_of_its_section():
    """D117 (a): "### משרתי קבע" above the sentence names the condition; the quote itself need not."""
    text = "# הטבות\n\n### משרתי קבע\n\nחייל בגיל 21 ומעלה זכאי למענק.\n\n### מילואים\n\nחייל בודד זכאי לתוספת."
    chunk = Chunk("a.md#chunk-1", "a.md", "document", text)
    checked = check_candidate(_unnamed(), chunk, _schema(), "fp")
    assert checked.reason is None and checked.from_context == ["kind"]
    elsewhere = Chunk("a.md#chunk-1", "a.md", "document", text.replace("### משרתי קבע", "### משרתי חובה"))
    assert check_candidate(_unnamed(), elsewhere, _schema(), "fp").reason == "condition_not_in_quote"
    other_section = _unnamed(quote="חייל בודד זכאי לתוספת")
    assert check_candidate(other_section, chunk, _schema(), "fp").reason == "condition_not_in_quote", "a heading of another section states nothing"
    result = extract_rules([chunk], _schema(), _Scripted(_unnamed()), "m")
    assert len(result.rules) == 1 and result.diagnostics["unstated_predicates"] == {"kind": {"context": 1}}


def test_an_unnamed_condition_is_redrafted_once_and_the_redraft_that_names_it_is_the_rule():
    """D117 (b)."""
    chunk = Chunk("a.md#chunk-1", "a.md", "document", "חייל בגיל 21 ומעלה זכאי למענק. חייל בקבע בגיל 21 ומעלה זכאי למענק.")
    llm = _Scripted(_unnamed(), second=_unnamed(quote="חייל בקבע בגיל 21 ומעלה זכאי למענק"))
    result = extract_rules([chunk], _schema(), llm, "m", redraft=True)
    assert [p.key for p in result.rules[0].when] == ["age", "kind"] and result.rules[0].unexpressed_conditions == []
    note = [prompt for name, prompt in llm.prompts if name == "RuleCandidate"]
    assert len(note) == 1 and "NOTE ON A PREVIOUS ATTEMPT" in note[0] and "סוג שירות = קבע" in note[0] and "PREVIOUS RULE (JSON)" in note[0]
    assert result.diagnostics["unstated_predicates"] == {"kind": {"redrafted": 1}}
    assert result.diagnostics["redraft_calls"] == 1 and result.diagnostics["redraft_rules_kept"] == 1 and result.diagnostics["rejected"] == {}


def test_a_condition_that_stays_unnamed_moves_to_the_unexpressed_conditions_and_the_rule_is_kept():
    """D117 (c): the rule is counted and used for no question, instead of vanishing."""
    chunk = CHUNK
    for redraft in (True, False):
        llm = _Scripted(_unnamed())  # the redraft call fails (or is off): the original candidate is demoted
        result = extract_rules([chunk], _schema(), llm, "m", redraft=redraft)
        [rule] = result.rules
        assert [p.key for p in rule.when] == ["age"]
        assert rule.unexpressed_conditions == ["לא מוזכר בציטוט: סוג שירות = קבע"]
        assert result.diagnostics["rules_with_unexpressed_conditions"] == 1 and result.diagnostics["rejected"] == {}
        assert result.diagnostics["unstated_predicates"] == {"kind": {"unexpressed": 1}}
        assert result.diagnostics["redraft_calls"] == int(redraft)
    # a redraft that still names nothing is demoted too, and a rule with nothing left is rejected by name
    stubborn = extract_rules([chunk], _schema(), _Scripted(_unnamed(), second=_unnamed()), "m", redraft=True)
    assert len(stubborn.rules) == 1 and stubborn.diagnostics["redraft_rules_kept"] == 0
    only = RuleCandidate(
        when=[RulePredicate(key="kind", op="eq", values=["קבע"])], consequence="זכאי למענק", otherwise="", otherwise_reason="r",
        unexpressed_conditions=[], quote="חייל בגיל 21 ומעלה זכאי למענק",
    )
    gone = extract_rules([chunk], _schema(), _Scripted(only), "m", redraft=False)
    assert gone.rules == [] and gone.diagnostics["rejected"] == {"condition_not_in_quote": 1}
    assert gone.diagnostics["unstated_predicates"] == {"kind": {"rule_dropped": 1}}


def test_an_any_of_group_with_an_unnamed_alternative_moves_whole_to_the_unexpressed_conditions():
    group = AnyOf(predicates=[RulePredicate(key="lone", op="eq", values=["true"]), RulePredicate(key="kind", op="eq", values=["קבע"])])
    candidate = RuleCandidate(
        when=[RulePredicate(key="age", op="gte", values=["21"])], any_of=[group], consequence="זכאי למענק", otherwise="",
        otherwise_reason="r", unexpressed_conditions=[], quote="חייל בגיל 21 ומעלה זכאי למענק",
    )
    result = extract_rules([CHUNK], _schema(), _Scripted(candidate), "m", redraft=False)
    [rule] = result.rules
    assert rule.any_of == [] and len(rule.unexpressed_conditions) == 1 and " או " in rule.unexpressed_conditions[0]


def test_the_prompt_asks_for_an_in_predicate_over_every_value_the_quote_lists():
    """D119. Round 10, corpus A (R-00c558c72f): the quote lists four service types, the rule kept one."""
    prompt = " ".join(build_prompt(_schema(), CHUNK).split())
    assert 'Use "in" for a list of alternatives. When the quote lists several values of one enum field' in prompt
    assert "ONE predicate with op in and ALL the values the quote lists, never only one of them" in prompt
