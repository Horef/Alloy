"""Profile-conditioned applicability rules: extracted from document chunks, validated and evaluated in code.

A rule says that something in the documents (a right, amount, deadline, procedure) applies only when
the user's profile satisfies conditions: `ProfileRule.when` is a list of `RulePredicate`s (key,
operator, values) over the keys of a `ProfileSchema` (condition fields and derived fields such as
age), `consequence` is what holds then, `otherwise` what the evidence says when it does not, and
`quote` the verbatim sentence. `extract_rules(chunks, schema, llm, model, ...)` asks the model for
candidates per chunk (one call each; a cheap keyword prefilter skips chunks that mention no profile
field), accepts only candidates that pass `validate_candidate`, and returns the rules with
diagnostics counting every rejection reason. `evaluate_rule(schema, rule, profile, as_of)` decides
whether a profile satisfies a rule: True, False, or None when a decisive field is missing. The model
never decides applicability; this code does, so expected behavior is reproducible.
A passage that also conditions the rule on something no profile field can decide lists it in
`unexpressed_conditions` (D54); such a rule is kept and counted but not used for questions.

A rule is `exclusive` only when the evidence says the consequence holds ONLY for users meeting the
conditions (or states what applies to everyone else). Most rules list a group that gets something and
do not say the rest do not; those are not exclusive, so no "does not apply" answer is ever built
from them (`personas.rule_personas`, `personal_questions`). The model must decide this for every rule:
`otherwise` and `otherwise_reason` are required and an empty `otherwise` needs a reason; rules with
neither are counted (`rules_otherwise_undecided`) and kept non-exclusive. A rule's quote must itself name every
condition (`condition_not_in_quote`): the field label or a value for enums, the number for numbers
and derived fields, the year for dates, the label for booleans; an enum, a flag or a still-valid certificate may
also be named by the file name or a heading of the quote's section, for the population the whole document is written for
(D108, D117). A condition the quote still does not name does not cost the rule: it is redrafted once, else listed in
`unexpressed_conditions` (D117); a schema's `population` (conditions every user meets, D116) is never a condition, a predicate
that only restates it is dropped and counted. The same rule found in several chunks
(equal `normalized_conditions`, the same outcome) is kept once: `other_sources` and `other_quotes` list where
else it was found and the copy that decided exclusivity supplies `exclusive` and `otherwise` (D52, D56). Copies
from different files are not one rule when only one has an unexpressed condition the other does not state (D84).
`max_rules` picks rules round-robin across files.

Contracts: values in predicates are strings parsed by field type (dates as ISO `YYYY-MM-DD`,
compared against the field's own `date_format`); identifier and excluded fields can never be
conditions; rule ids are content hashes, so they survive re-runs. The raw model candidates are cached
per chunk (cache kind `profile_rules`) under a key covering the chunk, the schema, the rendered
prompt, the model and the transport; validation runs on every load, so improving it needs no
re-extraction. `as_of` is deliberately not part of extraction: it matters only when a rule meets a
persona.
"""
from __future__ import annotations

import hashlib
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


from .documents import Chunk
from .hebrew_text import (
    quote_normalized,
)
from .llm import StructuredLLM
from .profiles import ProfileSchema, schema_fingerprint, user_label

from .rule_dedup import consolidate_duplicates, merge_duplicate, same_rule
from .rule_population import population_fields, restates_population
from .rule_quotes import document_context, predicate_errors, predicate_stated
from .rule_bars import DEFAULT_BARS, RuleMatchBars
from .rules import AnyOf, MAX_RULES_PER_CHUNK, ProfileRule, RuleBatch, RuleCandidate, RulePredicate, build_prompt, build_redraft_prompt, mentions_profile, profile_terms, prompt_fingerprint, rule_id

logger = logging.getLogger(__name__)


@dataclass
class Checked:
    """What `check_candidate` found: the rule or the reason it is rejected, and what it did to the predicates on the way (D116, D117)."""
    rule: ProfileRule | None = None
    reason: str | None = None
    unlisted: bool = False
    candidate: RuleCandidate | None = None  # the candidate after the population's restatements were dropped
    unstated: list[RulePredicate] = field(default_factory=list)  # predicates of `when` that neither the quote nor its context names
    unstated_groups: list[AnyOf] = field(default_factory=list)  # `any_of` groups with an alternative the quote does not name
    from_context: list[str] = field(default_factory=list)  # keys of predicates the file name or a heading states, the quote does not
    population: list[tuple[str, str]] = field(default_factory=list)  # (key, "restates" | "unstated") of predicates dropped for the population


def check_candidate(candidate: RuleCandidate, chunk: Chunk, schema: ProfileSchema, fingerprint: str) -> Checked:
    """Validate one candidate: a rule, or a named reason; with `condition_not_in_quote` the unstated predicates are listed.

    A predicate the population already states (`rule_population.restates_population`), or one on a population field that
    the quote does not name (the model's guess at the document's population), is dropped and counted: a rule left with no
    condition is rejected as `restates_population`. A predicate whose condition the quote does not name but the file name
    or a heading of the quote's section does counts as stated (`from_context`, D108, D117).
    """
    if not candidate.when and not candidate.any_of:
        return Checked(reason="empty_predicates")
    if any(len(group.predicates) < 2 for group in candidate.any_of):
        return Checked(reason="invalid_any_of")
    unlisted = False
    for predicate in [*candidate.when, *(p for group in candidate.any_of for p in group.predicates)]:
        reason, extra = predicate_errors(schema, predicate)
        if reason:
            return Checked(reason=reason)
        unlisted = unlisted or extra
    if not candidate.consequence.strip():
        return Checked(reason="blank_consequence")
    quote = quote_normalized(candidate.quote)
    if not quote or quote not in quote_normalized(chunk.text):
        return Checked(reason="quote_not_verbatim")
    context = document_context(chunk.file, chunk.text, candidate.quote)
    population: list[tuple[str, str]] = []
    when: list[RulePredicate] = []
    owned = population_fields(schema)
    for predicate in candidate.when:
        key = predicate.key.strip()
        if restates_population(schema, predicate):
            population.append((key, "restates"))
        elif _on_population(schema, key, owned) and not predicate_stated(schema, predicate, candidate.quote, context=context):
            population.append((key, "unstated"))
        else:
            when.append(predicate)
    any_of = []
    for group in candidate.any_of:  # an alternative every user meets makes the whole group true: it conditions nothing
        vacuous = [p for p in group.predicates if restates_population(schema, p)]
        if vacuous:
            population.append((vacuous[0].key.strip(), "restates"))
        else:
            any_of.append(group)
    candidate = candidate.model_copy(update={"when": when, "any_of": any_of})
    if not when and not any_of:
        return Checked(reason="restates_population", candidate=candidate, population=population, unlisted=unlisted)
    unstated, from_context = [], []
    for predicate in when:
        if predicate_stated(schema, predicate, candidate.quote):
            continue
        if predicate_stated(schema, predicate, candidate.quote, context=context):
            from_context.append(predicate.key.strip())
        else:
            unstated.append(predicate)
    groups = [
        group for group in any_of
        if not all(predicate_stated(schema, p, candidate.quote, alternative=True) for p in group.predicates)
    ]
    if unstated or groups:
        return Checked(
            reason="condition_not_in_quote", candidate=candidate, unstated=unstated, unstated_groups=groups,
            from_context=from_context, population=population, unlisted=unlisted,
        )
    rule = _build_rule(candidate, chunk, fingerprint)
    return Checked(rule=rule, candidate=candidate, from_context=from_context, population=population, unlisted=unlisted)


def _on_population(schema: ProfileSchema, key: str, owned: set[str]) -> bool:
    """Whether a predicate reads a field the population constrains (a derived key reads its source date)."""
    derived = next((item for item in schema.derived if item.key == key), None)
    return (derived.source if derived else key) in owned


def _build_rule(candidate: RuleCandidate, chunk: Chunk, fingerprint: str) -> ProfileRule:
    def clean(p: RulePredicate) -> RulePredicate:
        return RulePredicate(key=p.key.strip(), op=p.op, values=[v.strip() for v in p.values])

    when = [clean(p) for p in candidate.when]
    any_of = [AnyOf(predicates=[clean(p) for p in group.predicates]) for group in candidate.any_of]
    return ProfileRule(
        id=rule_id(when, candidate.consequence, chunk.id, any_of), source_id=chunk.id, file=chunk.file,
        location=chunk.location, when=when, any_of=any_of, consequence=candidate.consequence.strip(),
        otherwise=candidate.otherwise.strip(), otherwise_reason=candidate.otherwise_reason.strip(),
        exclusive=candidate.exclusive or bool(candidate.otherwise.strip()),
        quote=candidate.quote.strip(),
        unexpressed_conditions=list(dict.fromkeys(" ".join(text.split()) for text in candidate.unexpressed_conditions if text.strip())),
        schema_fingerprint=fingerprint,
    )


def validate_candidate(
    candidate: RuleCandidate, chunk: Chunk, schema: ProfileSchema, fingerprint: str,
) -> tuple[ProfileRule | None, str | None, bool]:
    """(rule, rejection reason, unlisted): exactly one of rule and reason is set. See `check_candidate`."""
    checked = check_candidate(candidate, chunk, schema, fingerprint)
    return checked.rule, checked.reason, checked.unlisted


_OPERATOR_SIGN = {"eq": "=", "ne": "≠", "in": "=", "not_in": "≠", "lt": "<", "lte": "≤", "gt": ">", "gte": "≥"}


def _predicate_text(schema: ProfileSchema, predicate: RulePredicate) -> str:
    key = predicate.key.strip()
    item = schema.field(key) or next((d for d in schema.derived if d.key == key), None)
    values = " / ".join(value.strip() for value in predicate.values)
    return f"{user_label(item, key)} {_OPERATOR_SIGN.get(predicate.op, predicate.op)} {values}"


def demote_unstated(checked: Checked, chunk: Chunk, schema: ProfileSchema, fingerprint: str) -> ProfileRule | None:
    """The rule without the conditions its quote does not name, which move to `unexpressed_conditions` (D117).

    The rule is kept and counted, and no question is written from it (D54). None when no condition is left, since a rule
    that holds for everyone says nothing.
    """
    candidate = checked.candidate
    dropped = {id(p) for p in checked.unstated} | {id(g) for g in checked.unstated_groups}
    when = [p for p in candidate.when if id(p) not in dropped]
    any_of = [g for g in candidate.any_of if id(g) not in dropped]
    if not when and not any_of:
        return None
    notes = [f"לא מוזכר בציטוט: {_predicate_text(schema, p)}" for p in checked.unstated]
    notes += ["לא מוזכר בציטוט: " + " או ".join(_predicate_text(schema, p) for p in g.predicates) for g in checked.unstated_groups]
    kept = candidate.model_copy(update={
        "when": when, "any_of": any_of, "unexpressed_conditions": [*candidate.unexpressed_conditions, *notes],
    })
    return _build_rule(kept, chunk, fingerprint)


def spread_over_files(rules: list[ProfileRule], limit: int, seed: int = 0) -> list[ProfileRule]:
    """`limit` rules taken round-robin across files (file order fixed by `seed`, document order within a file)."""
    by_file: dict[str, list[ProfileRule]] = {}
    for rule in rules:
        by_file.setdefault(rule.file, []).append(rule)
    order = sorted(by_file, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode("utf-8")).hexdigest())
    picked: list[ProfileRule] = []
    depth = 0
    while len(picked) < limit and any(depth < len(by_file[name]) for name in order):
        for name in order:
            if depth < len(by_file[name]) and len(picked) < limit:
                picked.append(by_file[name][depth])
        depth += 1
    return picked


def resolve_unstated(
    checked: Checked, chunk: Chunk, schema: ProfileSchema, fingerprint: str, llm: StructuredLLM | None, model: str,
    outcomes: dict[str, Counter[str]], calls: Counter[str],
) -> Checked:
    """What becomes of a candidate with conditions its quote does not name (D117): one redraft, else those conditions move to `unexpressed_conditions`.

    `llm` None skips the redraft. The result is a `Checked` with a rule, or `condition_not_in_quote` when no condition is
    left. `outcomes` counts every originally unstated predicate by key; `calls` counts redraft calls and the rules they kept.
    """
    keys = [p.key.strip() for p in checked.unstated] + [p.key.strip() for g in checked.unstated_groups for p in g.predicates]

    def count(outcome: str) -> None:
        for key in keys:
            outcomes.setdefault(key, Counter())[outcome] += 1

    base = checked
    if llm is not None:
        named = [_predicate_text(schema, p) for p in checked.unstated]
        named += [" או ".join(_predicate_text(schema, p) for p in g.predicates) for g in checked.unstated_groups]
        try:
            calls["calls"] += 1
            second = llm.generate(build_redraft_prompt(schema, chunk, checked.candidate, named), RuleCandidate, model)
        except Exception as exc:  # the rule is still kept without the condition
            logger.warning("rule_redraft_failed chunk=%s error=%s", chunk.id, type(exc).__name__)
        else:
            again = check_candidate(second, chunk, schema, fingerprint)
            if again.rule is not None:
                calls["rules_kept"] += 1
                count("redrafted")
                return again
            if again.reason == "condition_not_in_quote":
                base = again
    rule = demote_unstated(base, chunk, schema, fingerprint)
    if rule is None:
        count("rule_dropped")
        return Checked(reason="condition_not_in_quote")
    count("unexpressed")
    return Checked(rule=rule, unlisted=checked.unlisted)


@dataclass
class RuleExtraction:
    rules: list[ProfileRule]
    diagnostics: dict[str, Any]


def extract_rules(
    chunks: list[Chunk], schema: ProfileSchema, llm: StructuredLLM, model: str, *,
    cache=None, transport: str = "direct", prefilter: bool = True, max_rules: int = 0,
    max_concurrency: int = 1, seed: int = 0, bars: RuleMatchBars = DEFAULT_BARS, redraft: bool = False,
) -> RuleExtraction:
    """Rules from `chunks`: prefilter, one model call per remaining chunk (cached), validation, de-duplication.

    A rule repeated in another chunk is merged into the first (`other_sources`, `other_quotes`; the
    copy that decided exclusivity supplies it, D52). `max_rules` > 0 keeps
    that many rules round-robin across files, the file order set by `seed`. Diagnostics count chunks
    skipped by the prefilter, sent, served from the cache and failed, candidates per rejection
    reason, duplicates merged (also a second pass over the finished list, D77), and rules kept. `bars` are the
    similarity bars of the duplicate merge (config `[rule_merge]`, D90).

    A candidate with a condition its quote does not name is not lost (D117): `redraft` asks the model once to quote it or
    drop it (one call, counted in `redraft_calls`); a condition still unnamed moves to the rule's `unexpressed_conditions`.
    `unstated_predicates` in the diagnostics counts each such predicate by key and outcome (`context`: stated by the file
    name or a heading, `redrafted`, `unexpressed`, `rule_dropped`); `population_dropped` counts the conditions the schema's
    population made redundant (D116).
    """
    fingerprint = schema_fingerprint(schema)
    terms = profile_terms(schema)
    selected = [chunk for chunk in chunks if not prefilter or mentions_profile(chunk, terms)]
    candidates: dict[str, list[dict] | None] = {}
    cache_events = Counter()

    def extract(chunk: Chunk) -> list[dict] | None:
        try:
            batch = llm.generate(build_prompt(schema, chunk), RuleBatch, model)
        except Exception as exc:  # one failed chunk must not lose the others; it is retried next run
            logger.warning("rule_extraction_failed chunk=%s error=%s", chunk.id, type(exc).__name__)
            return None
        return [item.model_dump(mode="json") for item in batch.rules]

    if cache is not None:
        candidates, cache_events = cache.load_profile_rules(
            selected, schema_fingerprint=fingerprint, prompt_sha256=prompt_fingerprint(schema), model=model,
            transport=transport, extract=extract, max_concurrency=max_concurrency,
        )
    else:
        for chunk in selected:
            candidates[chunk.id] = extract(chunk)
        cache_events = Counter(miss=len(selected))

    rejected: Counter[str] = Counter()
    rules: list[ProfileRule] = []
    merged = 0
    unlisted = 0
    population_dropped: dict[str, Counter[str]] = {}
    unstated_outcomes: dict[str, Counter[str]] = {}
    calls: Counter[str] = Counter()
    for chunk in selected:
        raw = candidates.get(chunk.id)
        if raw is None:
            continue
        for index, item in enumerate(raw):
            if index >= MAX_RULES_PER_CHUNK:
                rejected["over_chunk_limit"] += 1
                continue
            try:
                candidate = RuleCandidate.model_validate(item)
            except ValueError:
                rejected["malformed_candidate"] += 1
                continue
            checked = check_candidate(candidate, chunk, schema, fingerprint)
            for key, kind in checked.population:
                population_dropped.setdefault(key, Counter())[kind] += 1
            for key in checked.from_context:
                unstated_outcomes.setdefault(key, Counter())["context"] += 1
            if checked.reason == "condition_not_in_quote":
                checked = resolve_unstated(checked, chunk, schema, fingerprint, llm if redraft else None, model, unstated_outcomes, calls)
            rule, reason, was_unlisted = checked.rule, checked.reason, checked.unlisted
            if rule is None:
                rejected[reason] += 1
            elif (first := same_rule(schema, rules, rule, bars)) is not None:
                merged += 1
                merge_duplicate(first, rule)
            else:
                rules.append(rule)
                unlisted += was_unlisted
    merged += consolidate_duplicates(schema, rules, bars)
    capped = 0
    if max_rules > 0 and len(rules) > max_rules:
        capped = len(rules) - max_rules
        rules = spread_over_files(rules, max_rules, seed)
    diagnostics = {
        "chunks_total": len(chunks),
        "chunks_skipped_by_prefilter": len(chunks) - len(selected),
        "chunks_sent": len(selected),
        "chunks_cache_hits": cache_events.get("hit", 0),
        "chunks_failed": sum(1 for chunk in selected if candidates.get(chunk.id) is None),
        "llm_calls": cache_events.get("miss", 0) + cache_events.get("refresh", 0),
        "rules": len(rules),
        "rules_merged_duplicates": merged,
        "rules_over_max_rules": capped,
        "rules_with_unlisted_values": unlisted,
        "rules_with_unexpressed_conditions": sum(bool(rule.unexpressed_conditions) for rule in rules),
        "rules_with_otherwise": sum(bool(rule.otherwise) for rule in rules),
        "rules_otherwise_reasoned_empty": sum(not rule.otherwise and bool(rule.otherwise_reason) for rule in rules),
        "rules_otherwise_undecided": sum(not rule.otherwise and not rule.otherwise_reason for rule in rules),
        "rules_exclusive": sum(rule.exclusive for rule in rules),
        "rejected": dict(sorted(rejected.items())),
        "unstated_predicates": {key: dict(sorted(counts.items())) for key, counts in sorted(unstated_outcomes.items())},
        "population_dropped": {key: dict(sorted(counts.items())) for key, counts in sorted(population_dropped.items())},
        "redraft": redraft, "redraft_calls": calls["calls"], "redraft_rules_kept": calls["rules_kept"],
        "prefilter": prefilter,
        "schema_fingerprint": fingerprint,
    }
    return RuleExtraction(rules=rules, diagnostics=diagnostics)


def write_rules(rules: list[ProfileRule], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(rule.model_dump_json() + "\n" for rule in rules), encoding="utf-8")
    return path
