# 22. Personalization (`profiles.py`, `personas.py`, `conditions.py`, `rules.py`, `rule_quotes.py`, `rule_population.py`, `rule_conflicts.py`, `rule_dedup.py`, `rule_bars.py`, `personal_questions.py`, `question_context.py`, `persona_report.py`)

Status: current (verified 2026-12-06)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md).
The full plan, with research and the stages still to build, is
[plans/personalized-questions.md](../plans/personalized-questions.md) (D16, D17).

## 22.1 How the chatbot platform sees a profile

Read from the platform server's preProd code on 2026-10-27 (D17); recheck when the platform changes.

- A chatbot model has per-field toggles (personal: first and last name, gender, birth date,
  religion, family status; service: ID, service type, release date, end of mandatory service) and
  a user-data source. The server reads the signed-in user's record from that source, keeps the
  enabled fields, and renders them as one line, `label: value, label: value`, using its own Hebrew
  labels (for example `מין` and `סטטוס`, not the admin screen's `מגדר` and `מצב משפחתי`) and, for
  enum objects, their description.
- The values in that line are the platform's own words, and Alloy keeps them (D86). An enum object prints its code-table
  `description`, which for religion is English (`Jewish`, `Islamic`; D78), and a flag prints as JavaScript prints it
  (`true`, `false`). `render_user_info` therefore writes `דת: Jewish` and `אינדיקציית אסיר: false`, and the Excel
  column `פרטי משתמש` of a question set shows the same line: it is what the chatbot would receive, so a Hebrew rendering
  would change what is measured. `value_labels` and כן/לא appear only in text Alloy builds for a reader (the "does not
  apply" reason, the `personal_basic` answer, the drafting prompt's condition line).
- That line is appended to the system prompt with an instruction to tailor answers to it unless the
  question states other details, and it is also prefixed to the retrieval query.
- The three service toggles other than service type (ID, release date, end of mandatory service)
  are neither fetched nor labelled, so they never reach the prompt; the example schema marks them
  `excluded`.
- The dataset-evaluation endpoint (XLSX upload with question and expected-answer columns) calls the
  chatbot with no user line at all. Delivering a persona needs a platform change (section 22.6).

## 22.2 Profile schema (`profiles.py`)

The schema describes each field by the platform's key and printed label, so the field list can
grow without code changes. `load_profile_schema` reads TOML or JSON and rejects, with every problem
named at once:

- duplicate or malformed keys, empty labels, enums with fewer than two distinct values, `values` on
  non-enum fields, date formats that do not round-trip, `sample_values` that are not dates in the
  field's format or numbers, or that are given both on a derived field and on its source;
- an `id` field whose sensitivity is not `identifier`, and any identifier field used as a
  condition: names and ID numbers must never decide an answer;
- derived fields whose source is not a date field that the platform sends;
- `aliases` (enum value to other words the documents use) that name a non-value, are empty, are
  themselves a value, or belong to two values, `aliases` on a non-enum field, and empty
  `label_aliases`;
- `[[population]]` conditions (D116) on an unknown or non-condition field, a date, an operator or value that does not fit the field, or a number field with no `sample_values`;
- `[[constraints]]` (below) that name unknown fields or the wrong types.

**Descriptions (D59).** An optional `description` per field says what the field means in the
platform's terms (the cookie database's description, population and code table, plus what a value
implies: an expiry date, a passing date, a status). The rule prompt lists it with the field, and tells
the model to express a passage's condition with the fields before listing it as unexpressed: a
certificate's validity, whether someone has passed away, a child's own fields, a duration worked out
from a number or date field. It is part of the schema fingerprint and of the prompt, so changing it
re-extracts the rules. It is never sent to the chatbot or used by the persona generator.

**User labels (D64).** `label` is the database's description of a field and can read badly in a question
("מפרט את הסיבה לסוג השירות": "what is the reason ... of my service type?"). An optional `user_label` (also on
`[[derived]]`) is how a person names it; `profiles.user_label(item)` returns it or the label. The question
stage uses it where a person reads the text: the "any one of"/condition lines of the draft prompt, the
clarification ("כדי לקבוע ... אני צריך לדעת: ..."), the topic, the "does not apply" reason (`own_reason`) and
the basic question and its claim. The profile line `user_info` keeps `label`, because that is what the
platform renders for the chatbot; the rule-extraction prompt keeps `label` and `also_called` too, since the
documents are matched to the database's words. `user_label` is in the schema fingerprint, so adding one
re-keys the rule cache and persona ids (D64).
`profiles.label_warnings(schema)` (printed by `profile-check` as `warning:` lines, D85) says which names will read
badly, from the schema alone: a name (`user_label`, else `label`) with a parenthesis that lists values (two or more
items, or a word of the field's own `values`, `value_labels` or `aliases`: "מצב הילד (בחזקתי, לא בחזקתי...)" reads as a
list of answers), and a field with no `user_label` whose label starts with the same stemmed word as another field's with
the same value domain (every bool, or enums with the same value list): "אינדיקציה לצליאק" and "אינדיקציה לשכול" begin
with the database's word for the kind of field. The fix is a `user_label` that names the thing ("מעמד צליאק", "מצב
הילד"); a `user_label` is never flagged for its first word. Round 8 gave corpus A seven such labels and corpus B
four (their schemas had 8 and 6 warnings before, none after).

**Display values (D78).** The platform's religion field holds the code table's English descriptions (`Jewish`,
`Islamic`), and the profile line the chatbot sees keeps them. The text built in code for a Hebrew question or
answer must not: the "does not apply" reason once read "דת שלך: Jewish (הכלל חל על דת = Islamic)". An enum field's
`value_labels` (value -> Hebrew words) name each value for the reader. `profiles.display_value` returns the label (else
the value, or כן/לא for a bool); `own_reason`, the `personal_basic` answer and the drafting prompt's condition line
("Islamic (מוסלמי)") use it, and the "question restates a condition" check also looks for the Hebrew words. The raw
value stays in rules, predicates, persona profiles and `user_info`. A flag in a predicate (`"true"`) is shown as כן/לא in the
"does not apply" reason, not in the drafting prompt (D86). `value_labels` is display text only, so it is left
out of the schema fingerprint like `positive_aliases`. The code table has no Hebrew descriptions for this field; the
labels are the field's own `aliases` words in their base form, written by hand in the schema.

**Absent values (D66).** By default an absent field is unknown: a condition on it is undecided and the chatbot
should ask. `absent_means = "none"` on a field says the platform leaves it empty exactly when there is no such record
(no valid certificate, no date of death), so absence is a known answer: every predicate on it, and on a derived field
computed from it, is False except `ne` and `not_in`. A rule on `certificate date gte as_of` then gets a deliberate
counterexample persona with the field absent (role `violates`, after the lapsed-date one) instead of a clarify
persona, and the does-not-apply answer says the user has no such record. The rule prompt marks the field
`when_absent`. It is a claim about the platform, set per field only where the database description says so
(limitations item 13).

**Clarifications skip no-record fields (D75).** A field with `absent_means = "none"` is never asked for. Every
place that builds a clarification checks the schema, not a field name: `rule_personas` builds the `missing` persona
on the first field the chatbot may ask for (before, a rule whose first field was a no-record certificate got no
clarify persona at all, because the persona without the certificate was decided, not missing), and
`personal_questions.clarification_for` leaves such a field out of "אני צריך לדעת: ..." (an `any_of` of a city and a
certificate date asked for both; the date is empty exactly when there is no certificate, so only the city is asked).

**Aliases.** The documents rarely print the platform's label or value: they say "מוסלמית" for
`Islamic` or "גברים" for `זכר`. `aliases` and `label_aliases` list those words; the rule prompt shows
them (`also_called`), the prefilter counts them as field terms and the quote check accepts them. They
are compared by stem, so "חייל" and "חיילת" (one stem) tell the values apart only by their exact word or its
regular plural of the same gender (`hebrew_text.plural_forms`: חיילים is `זכר`, חיילות is `נקבה`, D71); a
construct form ("חיילי קבע") or a gender-neutral quote ("חייל/חיילת") names neither and rightly fails the check.
The aliases themselves belong in the schema: "חייל" for `זכר` and "חיילת" for `נקבה` are the owner's call, since
a document that says "חייל" of everyone does not state a gender. A number field may also list `positive_aliases`
(`["הורה"]` for a number of children): words that state "at least 1" without a number, so `gte 1` or `gt 0` passes the
quote check on them (D71). They never reach the prompt and are left out of the schema fingerprint, since only the
quote check reads them. The
stem comparison is loose for short words ("אישה" would match "אישור"), so prefer aliases of four
letters or fewer only when they are unambiguous ("אשה"), and review accepted rules.

**Constraints.** `[[constraints]]` state relations personas must keep. `count_matches_entries`
(`count`, `entries`): a count of 0 means no entries, an entry means a count of at least 1.
`date_gap` (`earlier`, `later`, `min_years`): the later date is at least `min_years` after the
earlier (a child's birth date after the parent's). `min_age` (`birth`, `field`, `values` or `at_least`,
`min_years`): when an enum or bool `field` holds one of `values` (a bool as "true"/"false") or a number
`field` is at least `at_least`, the `birth` date makes the person at least `min_years` old at the
as-of date (a married persona, or a parent, is not a child; one entry per status or tier; D25).
`absent_when` (`field`, `values` or `at_least`, `absent`): while the controlling `field` holds one of `values`
(or is at least `at_least`), every field in `absent` is empty (no recruitment date for an exempt or deferred
service type; D53). `date_order` (`earlier`, `later`): the later date is not before the earlier (the planned release is not before the
end of compulsory service; D76). `date_state` (`field`, `values` or `at_least`, `date`, `state`): while the controlling
`field` holds one of `values` (or is at least `at_least`), the `date` field has not passed the as-of date
(`not_passed`: a conscript's end of compulsory service is still ahead) or has passed it (`passed`; D76); a date that has to move is put `margin_days` (default 180, D90) from the as-of date. `margin_days` is not part of the schema fingerprint: it changes persona values, never a cached rule. `same_as` (`field`, `other`, `mapping`): two enum fields that describe one thing never
contradict; `mapping` gives, per value of `field`, the values of `other` that agree, and an unlisted value of
`field` limits nothing (D58; round 4 live: a general and a second family-status field contradicted in about a
third of corpus A personas). Round 3 personas were recruited at 12 and carried recruitment dates on exempt types because the
schema declared neither a `date_gap` from birth to recruitment nor this constraint. The
mechanism is data-driven, so new relations are
new schema entries. `apply_constraints(schema, profile, pinned, as_of)` repairs a profile: it changes the
side that is not pinned (fields a rule's predicates fix), drops the dependent side when both are
pinned (except `same_as`, below), and never invents an absent field. For `min_age` an unpinned birth date moves to
`min_years + 1` years before `as_of`; otherwise an unpinned field takes a value that needs no age
(an enum value outside `values`, the other bool, `at_least - 1`), and a pair that is both pinned loses
the field. For `absent_when` an unpinned controlling field takes a value outside `values` when a pinned
field in `absent` is present, otherwise the fields in `absent` are dropped. For `same_as` an unpinned `other` takes the first value that agrees
with `field`; else an unpinned `field` takes the first of its values that agrees with `other` (or is dropped when none
does); when both are pinned `other` takes the first value `mapping` lists for `field`'s value (D65: it is not
dropped, so no persona loses its general status). The persona generator settles the conflict one step earlier,
among the agreeing values choosing the one that adds the most pairs not yet covered, ties to the mapping's order.
For `date_state` an unpinned controlling field takes a value outside `values` when the pinned date breaks the state
(a pinned past end date turns the service type `חובה` into `חובה בתנאי קבע`); otherwise an unpinned date moves 180 days to the
right side of the as-of date, and a pair that is both pinned loses the date. For `date_order` the unpinned side moves onto
the other date. `date_gap` and `date_order` entries are settled from the pinned date outward: an entry with a pinned
side is repaired first and the date it moves counts as pinned for the others, so a chain (birth, end of service,
release) keeps the date the rule fixed and the free dates give way, whatever the order of the entries. The whole set of
constraints is applied again until the profile stops changing (at most four passes), since one repair can need another
(an exempt persona given an end date becomes a conscript through `absent_when`, then, the date being past, a
career-terms one through `date_state`). `as_of` is required when the schema has
a `min_age` or `date_state` entry. Dates apply before ages, ages before absences, absences before dates' states,
states before `same_as`, `same_as` before counts.

`condition_keys()` is the vocabulary a later rule-extraction stage may use: condition fields plus
derived fields. `schema_fingerprint` (SHA-256 of the canonical JSON) will key the caches of the
stages that read the schema (section 9).

`profile_value` reads a dotted key and turns a `{"code", "description"}` object into its
description, as the platform does. `profile_errors` checks a profile's present fields against their
types and domains; `missing_keys`, `unknown_keys` and `unlisted_value_keys` report fields absent
from the profile, keys the schema lacks, and open-enum values outside the list. Messages contain
field names only, so checking a real profile locally (the `profile-check` command) leaks nothing
into logs. `render_user_info` writes the platform's line for a profile (schema order, excluded and
absent fields skipped).

`derive` computes derived fields against a pinned `as_of` date: completed years or months
(`years_since`, `months_since`; age changes on the birthday) and signed day counts (`days_since`,
`days_until`). A question set will store its `as_of`, so expected answers do not drift with the
calendar.

## 22.3 Synthetic personas (`personas.py`)

`synthesize_personas` builds a covering array over the condition dimensions: enum and bool fields
with their whole domain, date and number fields with `sample_values`, and derived fields with
`sample_values` (the first such derived field per source date; its source date is set by
`source_date` so the derived value is exact, half a year or two weeks away from the boundary).
With strength 2 every pair of values of two dimensions appears in some persona; strength 1 only
requires every value. The search is greedy (AETG-style: each new persona starts from an uncovered
combination and fills the other dimensions with the values that cover most new combinations), uses
`random.Random(seed)` only, and stops at `max_personas`, reporting combinations left uncovered.
On the example schema, 540 combinations need 30 personas, the minimum (the two largest domains,
6 and 5 values, already need 30).

Persona IDs hash the condition values. Identifier fields get values nobody can mistake for real ones
(`בדיקה-…`, `SYNTH-…`); excluded fields are left out. Each persona is checked with `profile_errors`
and `derive` before it is returned, and stores its `user_info` line and the schema fingerprint.

Without constraints a persona may be absurd (a child older than the parent, three children and no
child dates). With the schema's `[[constraints]]` (section 22.2) every row of the covering array and
every rule persona passes through `apply_constraints`; personas that become equal are merged. A pair
the constraints forbid (age 22 with a 12-year-old child) is thus not generated, so `pair_coverage`
stays below 100% for it. Boundary values taken from document rules come from `rule_personas`
(section 22.4); `PERSONA_VERSION` 4 marks this behavior in the cache keys (3 until the date constraints and repeated passes of D76).

## 22.4 Applicability rules and personal questions (`conditions.py`, `rules.py`, `rule_quotes.py`, `rule_population.py`, `rule_conflicts.py`, `rule_dedup.py`, `rule_bars.py`, `personal_questions.py`, `hebrew_text.py`)

Where the code lives (D89): `rules.py` the models, the extraction prompt, the prefilter, the schema lookups and rule ids;
`rule_quotes.py` the quote checks (`predicate_errors`, `predicate_stated`); `rule_conflicts.py` the evaluation of a rule against
a profile and the edges, gaps and near values between rules; `rule_dedup.py` the duplicate merge, whose similarity bars are `rule_bars.RuleMatchBars` (config `[rule_merge]`, D90); `conditions.py` candidate
validation and the cached, per-chunk extraction stage. The sections below name functions, not files.

**Rule extraction.** `extract_rules` shows each chunk the schema's condition fields (key, label,
type, listed values, derived fields) and asks for rules `{when: [predicate], consequence, otherwise,
exclusive, unexpressed_conditions, quote}`; a predicate is `{key, op, values}` with ops `eq, ne, in, not_in, gt, gte, lt, lte`. A date predicate's value is an ISO date or `as_of` (D60): the date the question is asked (the run's `--as-of`), so "a certificate still valid" is `gte as_of` on its expiry date and "has passed away" is `lte as_of` on the passing date. One
call per chunk (`RuleBatch`), at most six rules per chunk. Everything the model returns is checked
in code (`validate_candidate`): the key must exist and be a condition (not an identifier, not
`excluded`), the operator must fit the type, values must lie in the field's domain (an `open_values`
enum may hold an unlisted value, which is kept and counted as `rules_with_unlisted_values`), the
consequence must be non-blank, the quote must occur verbatim in the chunk and must name every
condition (`condition_not_in_quote`, `predicate_stated`). Rejections are counted by reason, never
dropped silently. A rule's id is a hash of its predicates, consequence and source, so re-runs keep
ids.

**Alternatives (`any_of`, D63).** A passage that says "A or B" ("celiac, or another food sensitivity") is a
rule that holds when ANY of several conditions holds. `any_of` is a list of groups, each `{predicates: [two or
more single predicates]}`: the rule holds when all of `when` hold and every group has at least one predicate that
holds (conjunctive normal form; `when` may be empty). `evaluate_any_of` is three-valued like `evaluate_predicates`:
a group holds when one predicate does, fails when all do, and is undecided when none holds and a field it reads
is missing. A group needs two predicates (`invalid_any_of`) and every predicate must pass the same checks as one
of `when`, including being named in the quote; one enum field with several values stays a single `in`. An alternative is
one claim of its own, so an enum alternative passes the quote check only when the field's label words are in the quote or
EVERY value it lists is named (`predicate_stated(..., alternative=True)`, D73): a rule that listed a partner's relation
(four values, one of them in the quote) as a stand-in for "a partner or child with a disability" no longer passes. Rule ids,
`normalized_conditions` (a group is one entry, alternatives sorted) and `_same_rule` read the groups, so copies of
one "or" merge whatever the order; a rule without groups keeps its old id. `decisive_fields`, near-value checks and
the draft prompt (one line "any one of: ... | ...") read every predicate. Personas (`rule_personas`): `satisfies`
meets the first alternative, `satisfies_via` (one per further alternative) meets that one while the siblings fail,
`violates` makes every alternative of a group fail, `missing` leaves the fields out; each persona's side is still
classified by `evaluate_rule`. A "does not apply" answer names the user's own value of every alternative
(`own_reason`). Band edges (D57) and band merging (D62) read `when` only, and an alternative is a single
predicate: a condition with several parts that must all hold within one alternative has no form (limitations).

**Conditions no field can express (D54).** The old prompt told the model to skip a rule whose passage
depends on anything the profile cannot decide; round 3 showed the model instead keeping the rule and
dropping the extra condition ("couples only" gave a question that read as true for everyone; a refund rule that
also excludes low activity levels gave an over-confident "yes"). `RuleCandidate.unexpressed_conditions` (required)
now holds each such condition as a short Hebrew phrase, and the prompt forbids dropping one silently. A rule
with any is kept in `profile_rules.jsonl` and counted (`rules_with_unexpressed_conditions`), and
`build_personal_questions` skips it (`rule_has_unexpressed_conditions`, no model call), because any verdict
on a persona would be a guess about the part no field decides. Copies of one rule merge the union of the lists.
The alternative (use the rule only for personas that cannot contradict it) is not built: no persona field
says whether a persona is a couple.

**A population the whole document addresses (D107).** A passage can omit a condition that the document states once,
in its title or file name: a refund written for operational servicemen was asked of any parent of a child aged 3 to 18
(round 8, corpus B, R-c8ab500987, whose file is the operational-servicemen envelope). The rule prompt now also asks
for that population, when no listed field decides it and the rule's own sentence does not repeat it, as one more
unexpressed condition ("המסמך מיועד ל..." and the population), on every rule of the document; a population a field decides
goes in `when`, and a subject (a benefit, a topic) is not a population. The instruction is general (no word list: the
model reads the file name in `SOURCE_ID`, the title and the table headings), and the rule is then skipped like any other with an unexpressed
condition.

**Express the population first (D108).** Round 9 showed that the note was also written where a field decides the population
(Arava and Eilat servants by the certificate or the address city, parents of children with disabilities by the child fields, a
service type). The instruction now says: look in the fields first and put the population in `when`; list it only when none
decides it. A population named only by the file cannot be quoted, so `rule_quotes.predicate_stated` also takes the file name
(`document_context`) as naming an enum value, a flag or a certificate still valid, never a number, a calendar date or an
`any_of` alternative. Live behaviour is unmeasured; offline, the cached round-9 rules show how many populations a field decides
(D108 consequences). This changes the rule prompt, hence its fingerprint: **the next live run re-extracts every chunk** and needs the
model; offline, replay the cached candidates under the old prompt (the replay script patches it) to compare.

**A list of values is one predicate (D119).** When the quote lists several values of one enum field the prompt asks for one `in`
predicate over all of them: round 10's complaint rule kept one of four listed service types, so its clarification and its
"applies" personas were wrong for the other three. The prompt only; a quote naming a second value may be a contrast.

**The population the chatbot serves (D116).** Round 10 showed D108 pushing the model to add the document's population as a
condition (corpus B: `service_type` = קבע on 33 candidates of a career-service corpus), which the quote never states, so
`condition_not_in_quote` dropped the whole rule. A schema may declare `[[population]]` conditions every user already meets.
`rules.population_block` shows them to the model after the field list ("every user already meets these: no condition, not an
unexpressed one"); `conditions.check_candidate` drops a predicate that `rule_population.restates_population` finds implied by
them (every user of the population meets it) and a predicate on a population field that the quote and its context do not name
(the model's guess), counting both in `population_dropped` by key (`restates`, `unstated`); a rule left with no condition is
rejected as `restates_population`. A predicate on a population field that the quote names ("career soldiers" for `קבע`) is a
real, narrower condition and stays. Personas meet the population (`personas.dimensions` keeps only its values,
`rule_personas` skips every candidate profile outside it, and the population's fields are never the "missing" persona's
field), so a rule that cannot hold inside the population is `rule_unsatisfiable`. A schema without a population has the same
prompt and cache keys as before (`schema_fingerprint` leaves an empty population out).

**A condition the quote does not name (D117).** `check_candidate` no longer rejects the whole rule for one such predicate:
(a) the file name or a heading of the quote's own section (`rule_quotes.section_headings`, the nearest heading above the quote and
those enclosing it) names it, for an enum, a flag or a certificate still valid, as in D108; (b) otherwise, with
`personalization.rule_redraft` on, one more call per candidate shows the model the previous rule and the unnamed conditions
(`rules.REDRAFT_NOTE`) and asks for a quote that names them or for them to be listed as unexpressed; a redraft that passes is the rule;
(c) otherwise the unnamed predicates (a whole `any_of` group when one alternative is unnamed) move to `unexpressed_conditions`
("לא מוזכר בציטוט: ..."), so the rule is kept and counted in the unexpressed share and no question is written from it (D54); a
rule with no condition left is rejected as `condition_not_in_quote`. The diagnostics break the predicates down:
`unstated_predicates[key]` = counts of `context`, `redrafted`, `unexpressed`, `rule_dropped`; also `redraft_calls` and
`redraft_rules_kept`. The redraft goes through the call cache like any other prompt, so a re-run costs nothing.

`exclusive` separates a *sufficient* condition ("a lone soldier is entitled to a supplement", which
says nothing about others) from an *exclusive* one ("only lone soldiers", or "otherwise X"). The
pilot showed the model inventing a "does not apply" answer for the first kind; now only exclusive
rules get violating personas and a not-side answer. The flag defaults to false, the safe side, but
round 1 showed the model then under-used it: the prompt now lists the wording that makes a rule
exclusive ("רק", "בלבד", a closed list of the entitled, an eligibility-criteria section, an
exemptions list, bands that split everyone), and `validate_candidate` treats a non-empty `otherwise`
as exclusive, since a text that says what applies to everyone else is exclusive by definition.
Round 2 still left corpus A at 0 of 22 exclusive rules, because the model could skip the decision
unnoticed. D24: `otherwise` and `otherwise_reason` are now required fields of the candidate (an empty
`otherwise` needs a reason, such as "lists who gets it, silent about others"). A rule with neither is
kept as non-exclusive and counted (`rules_otherwise_undecided`; `rules_with_otherwise`,
`rules_otherwise_reasoned_empty` and `rules_exclusive` complete the picture), so a model that skips the
question shows up in the diagnostics instead of silently producing no "does not apply" questions.

The quote check is a floor, not a proof, and is cheap on purpose: an enum predicate needs the field's
distinctive label words (those no unrelated field's label uses; a date field and the derived "days until" field
computed from it share their words and do not count against each other, D70) or a listed value or alias, a boolean the label, a number or derived predicate
the number as digits or as a Hebrew number word (`hebrew_text.py`: שנתיים, שש, עשרים ושלוש; for an
ordered operator also its neighbour, since "מעל 24" is `gte 25`; a derived field of months, years or days also
takes a time given in another unit, "3 שנים" for 36 months, "שנה וארבעה חודשים" for 16, `hebrew_text.find_durations`
and `rule_quotes._in_field_unit`, D71), a date the year. A threshold of 0 or
1 must also stand within three words of a word of the field ("ילד אחד", "אין לו ילדים"; D26): the
field word alone no longer states it, which had accepted a paragraph that merely mentions a child for
`numberOfChildren >= 1`. Thresholds of 2 or more may stand anywhere, since quotes like "מי שמלאו לו 18"
do not repeat the field word. Words are compared by stem
(Hebrew prefixes and plural endings ignored), except that a word whose stem fits the aliases of two
values (חייל for זכר, חיילת for נקבה) names a value only as that value's exact word or its regular
plural of the same gender (חיילים, חיילות), so a construct form or a gender-neutral quote names neither gender. Known false rejections: a synonym the schema does
not list (the text says "גברים", the value is `זכר`), a number written as a fraction or an ordinal,
and a table row naming the value only by a
section heading. Synonyms are now covered by schema `aliases` (section 22.2). On the 44 candidates cached from the pilot (made with the older prompt, which did
not ask for a quote naming every condition) it rejects 20 and keeps 23 plus one merged duplicate;
the new prompt should reject fewer. That count predates D26 and was not re-measured.

**Duplicates and the cap.** A rule found in several chunks (same `normalized_conditions`, equal or
similar consequence, threshold `SAME_CONSEQUENCE` 0.6) is kept once, the first in file order, with
the other chunks in `other_sources` and their quotes in `other_quotes` (`rules_merged_duplicates`).
Conditions compare as a set of (field, operator, values): `in` with one value is `eq`, and an integer bound on a
derived field has one form (`lt 31` is `lte 30`). A copy from another chunk that quotes the same sentence
(overlapping chunks) also merges at `SAME_QUOTE_CONSEQUENCE` 0.3, since the model words the outcome
differently each time; one sentence can state several rights, so a shared quote alone never merges. Two
copies that both state what holds outside the band (`otherwise`) also merge when their consequences plus
those texts reach `SAME_OUTCOME` 0.35, provided the consequences alone reach `SAME_OUTCOME_FLOOR` 0.25: two
documents giving the same table row in other words describe the neighbouring band in matching words too
(D56), while the floor keeps two rights that merely share a "above 30: not entitled" sentence apart. The copy
that decided exclusivity (`exclusive` or an `otherwise` text) supplies `exclusive`, `otherwise` and
`otherwise_reason` (D52); round 3 had kept the first copy's `exclusive=false` although its reason named the
band the other passage covered. Similarity (`consequence_similarity`) is the larger of the plain token
Jaccard and the Jaccard of stemmed tokens (Hebrew prefix and up to two suffixes stripped), so
morphology variants ("מגיע"/"זכאי", "לחודש"/"בחודש") merge; a pair whose digit tokens differ (150,000
vs 180,000) scores 0 and stays apart, so different amounts are never merged. A numeric band (an ordered
bound on a number or date in `when`) quoted from another **file** also merges when one copy only omits the
other's details (D62): the digit tokens then need only nest (one copy lists times the other leaves out),
and consequence plus `otherwise` reach `SAME_BAND_OUTCOME` 0.2 with the consequences alone at
`SAME_BAND_FLOOR` 0.12. The file condition keeps two rights of one file under one band apart (the round 5
replay found two false merges in one file at any threshold that also merged the true pairs), so a restatement
within one file needs stronger evidence than text similarity (D77). It must come from another chunk (a chunk lists
each right once; two rights in one chunk are two rights), its digit tokens must nest, and either its quote overlaps
the other's and the consequences are `SAME_FILE_QUOTE_SIMILARITY` 0.3 similar with a number in common (the
sick-child quota table found in two overlapping chunks), or the consequences state `SAME_FILE_NUMBERS` 2 numbers
in common (digits only; "1,000" is one number) and are `SAME_FILE_SIMILARITY` 0.4 similar (the 32-month table row
and the sentence that repeats it). A right that overlaps another and mentions the same two numbers but is a
different right scored 0.32 on the replay and stays apart. Two further changes remove order dependence (D77):
`consolidate_duplicates` repeats the comparison over the finished list until nothing merges, since a copy that
arrived without an `otherwise` and gained one from a later passage of its own file was never compared with the other
file's copy; and two files that already share a merged band on one key (`_band_tables`) are one table, so another band
on that key merges at `SAME_BAND_TABLE` 0.15 instead of 0.2 (the second training-duty band after the first was
merged). Two copies that are the two sides of one split ("under 40: the new model" and "40 or more: the current
rules": each one's consequence sits inside the other's `otherwise`) are never merged. Nor are two copies **from
different files** of which only one has unexpressed conditions that the other copy's passage does not state (D84):
an unexpressed condition says the right holds only for people it names, so the copy that has it is written for a
narrower population (a file for commanders and a file for every serviceman gave "the same" refund; folding them
kept the commanders' condition and the other copy's four questions vanished). A condition counts as stated by the
other passage when `CONDITION_STATED` 0.25 of its stemmed tokens occur in that copy's consequence, `otherwise` and
quotes (the training-duty copies, 0.36 to 0.38: a detail of the same right worded at another length; the commander
condition, 0.11). When both copies have unexpressed conditions they still merge (the rule is skipped either way), and
copies within one file still merge with the union of conditions kept, since a chunk that lacks a condition another
chunk of the file lists most likely did not see it. `max_rules` then picks rules round-robin by file, in a seeded order, so
a cap no longer spends itself on the first document. Rules are extracted before the cap, so the cap
saves question calls, not rule calls.

The **prefilter** skips a chunk before any call when it contains no condition field label, enum
value or derived label (`profile_terms`, normalized substring match). It is a cost cut with a known
miss (a chunk saying "בן 21" without "גיל"); `--no-prefilter` and `personalization.rule_prefilter`
turn it off. A failed call is counted (`chunks_failed`) and not cached.

**Evaluation in code.** `evaluate_rule(schema, rule, profile, as_of)` returns True, False or None
(a decisive field is missing). Derived fields are computed with `profiles.derive`. The model never
decides which side of a rule a persona is on.

**Rule personas.** `rule_personas` starts from a base persona and edits only the fields the rule
mentions: a persona that satisfies every predicate, one with a decisive field removed (derived
predicates remove the source date), for each numeric, date or derived predicate the exact boundary
(the first and last value that satisfy it; for derived values, the first and last day found by
scanning around `as_of`), and, for an exclusive rule only, personas that violate a predicate,
including the value just outside each boundary. A non-exclusive rule gets at most one persona with
a missing field (one clarification per rule is enough). Every candidate and final profile passes
through `apply_constraints` (predicate fields pinned), and a persona is kept only if the rule's
verdict on it matches its role (a "satisfies" persona must evaluate True, and so on), so constraint
repairs cannot flip a persona to the wrong side; a rule whose satisfying persona fails is skipped. Output is
deduplicated by persona id, ordered and capped by `personas_per_rule`; a rule no persona can satisfy
is skipped as `rule_unsatisfiable`.

**Band edges (D57).** Sources say "up to 35" in one place and "35 to 45" in another, and the extractor
encodes both edges inclusive, so a persona at 35 meets both bands and their consequences contradict
(21 of 109 "applies" questions in round 4, corpus B). `rule_conflicts.band_edge_conflicts` finds, for a persona
and a rule, the other rules (without unexpressed conditions) that share an ordered key (number, derived or
date) with it, bound it from the other side at the persona's value (one from above with `lt`/`lte`, the other
from below with `gt`/`gte`; two bands that both start at 35 split nothing there), are satisfied on that key and have the
persona's value as a threshold in both rules. The rest of the other rule's conditions need not equal this
rule's (D72): the persona must meet them, so a parent whose child is 2 belongs to "up to 2" (child age only)
and to "2 to 6 for a parent" (child age and a child count). Round 6 corpus B had such a pair across two files, and the
old check, which wanted equal remaining conditions, let both answer an age-2 persona with opposite answers.
While a persona is still being built (`decided=False`) the other rule's conditions on the fields this rule
reads count as met (the finished persona takes them from this rule) and only its conditions on other fields are
read from the profile. `rule_personas(..., other_rules=)` never picks such a value for a persona that meets
the rule, including the exact-boundary one (the edge is where the documents disagree, so nothing there has a
reliable expected answer), and skips the rule as `band_edge_conflict` when every satisfying value is such an edge.
Personas that violate or miss the rule are unaffected: a profile outside one band cannot contradict it. The
"safer" choice for an unavoidable conflict is no question rather than a guess; `build_personal_questions` passes
all its rules. Two rules about unrelated rights that happen to share a child-age edge and a persona who meets both
also count as neighbours, which costs that persona and no question.

**Gaps between bands (D74).** The mirror of an edge: "over 3 years" (`gt 36`) and "under 3 years" (`lt 36`)
touch and leave exactly 36 months. Both rules are exclusive, so the persona with 36 months was a "does not apply"
persona of each, and their `otherwise` answers ("proportional quota", "full quota") contradicted each other,
while the source says nothing about exactly three years (round 6b corpus B, R-f2f77f0178 and R-3fa8ec67f0).
`rule_conflicts.band_gap_conflicts` finds, for a persona and a rule, the other rules that share an ordered key
with it where the persona fails both rules' conditions on that key, a bound of one from above and a bound of the
other from below leave the persona's value as the only value between them (`_gap_point`), the persona meets the
rest of the other rule's conditions (as for edges, D72) and no third rule from the same file as either holds the
value (another document's table may use the same number for something else). A gap point is found by counting
in whole steps (days; numbers whose two thresholds are whole): `lt 36` with `gt 36` and `lte 35` with `gte 37` both
leave 36; two thresholds that leave several values (`lte 34`, `gte 37`) have no gap point because the extractor
may have missed a band there; fractional thresholds touch only as `lt t` and `gt t`; a date threshold may be
`as_of`. `rule_personas` never uses such a persona as a counterexample (`violates`, `boundary_violates`) of either band, and drops the
candidate while it is built; the next candidate (35 months) is a real counterexample with an answer. An "applies"
persona cannot sit in a gap (it meets its own band there by definition), so the gap needs no skip reason and
no rule is lost. A rule with unexpressed conditions counts as a neighbour, since it shows that the source has a
band there. The lowest and highest band of a table have no neighbour on the open side, so "23 months, below
the 24-month minimum" stays a counterexample.

**Why the edges stay inclusive (D62).** Round 5 still extracted "up to 2", "2 to 6", "6 to 13" with inclusive
edges. The extractor sees one chunk, and the source may well mean "inclusive"; rewriting a band to half-open
would be a silent guess that changes the rule's evidence. So the rules stay as extracted and the personas
stay off every shared edge (D57); the round 5 review measured 0 conflicting answers at a shared edge.

**Near values (D61).** A rule written for service type "קבע" usually also reaches "מילואים בת קבע", but the
passage does not say so. The schema's per-field `covered_by` (`{"מילואים בת קבע" = ["קבע"]}`) declares that
a value is usually covered by another. `rule_conflicts.near_value_conflicts` finds, for a profile, the
predicates that name a covering value (any operator) while the profile holds the covered one and the
rule does not name it. `rule_personas` never uses such a profile for any role: not as the persona that
meets the rule (it might not), not as a counterexample (it might), so the rule's persona set avoids it
and a rule with no other value is skipped as `near_value_conflict`.

**Why a persona does not meet the rule (D61).** The draft's `answer_if_not` is one text for every
persona outside the rule, and in round 5 it often described the rule's other bands rather than the
user's own situation. The draft prompt now forbids listing other bands or groups and the user's own
value, and `own_reason` adds, in code, a first sentence and claim for each persona: "הכלל אינו חל עליך:
<label> שלך: <own value>, והכלל חל על <requirement>", from the persona's profile and
the predicates that fail. The requirement is words, never a symbol or a prefix (D104): "ותק בקבע (חודשים) פחות מ-12
חודשים", "רמת ההשכלה: תואר שני או תואר שלישי" (a list has one colon, D111). `Wording.condition` builds it from one template per
operator (`wording.cond_*`, and `date_cond_*` for date fields), and the other phrases of the reason come from the same
`[wording]` table, so another domain or language sets its own; an operator without a template keeps its name, so a new
operator shows instead of vanishing. The drafting prompt keeps its symbols (the model reads them, and a changed prompt
re-drafts every rule). A number with a `unit` in the schema carries it in the reason and in the `personal_basic` answer
(D105; a unit may be `singular|plural`, "שנה|שנים", D111, and the live schemas set one for ages, months, days and percentages),
and a date is written with `wording.date_format` (default `%d.%m.%Y`, D111), never as the ISO `2004-01-01` of the rule.
A hyphenated one-letter prefix before a Hebrew word is joined to it ("מהתאריך שבו נשאלת השאלה", never "מ-התאריך", `wording.join_prefixes`, D114);
before a number or a Latin word it keeps the hyphen ("מ-12").

**Questions.** One call per rule (`PersonalDraft`): the question, the answer if the rule applies,
for an exclusive rule the answer if not, claims for each, and one general-rule claim. A draft is
rejected when an answer or claims are missing or the question states the condition's value
(`question_restates_condition`, since the persona's profile should carry it; the draft is first written once more with a
note naming the value, D109, and rejected only if the second still has it). For each persona the
verdict picks the side: applies, does not apply (exclusive rules only; a non-exclusive rule's
outside persona is skipped and counted as `non_exclusive_rule_persona_outside`), or `clarify` (form
`ambiguous`, no claims). The clarification is built in code by `clarification_for` from the labels of
the decisive fields the persona lacks, so it asks for exactly those and never for a field the persona
holds, and it names what those fields settle: the draft's `clarify_decision` ("אם מגיע לך מענק דיור") completes
"כדי לקבוע ..." (D55). Round 3 clarify questions were a third of the integration questions and read as
generic ("to answer you I need to know: ..."). A draft without a decision falls back to the generic sentence and is
counted (`clarify_without_decision`); the one-clarification-per-rule cap for non-exclusive rules is unchanged.
**A clarification names the decision only (D110).** Round 9 sample 52: the decision phrase was the rule's consequence
("if you receive X from Y and not from Z"), so the clarification gave the answer away. The prompt now says the phrase names
what is decided and never states the consequence, amounts, requirements or outcome, and `question_context.copied_run`
drops a phrase that copies at least `personalization.clarify_decision_max_copy` (default 9) consecutive words from the
consequence or otherwise-text; the sentence then falls back to the generic "כדי לענות לך אני צריך לדעת: ..."
(`clarify_decision_dropped`). On the cached round-9 drafts the check drops 4 of 96 decisions.
**A "does not apply" answer states what the otherwise text requires (D113).** The draft's `answer_if_not` follows D61 (no
other bands, not the user's own value) with one exception: when the rule's otherwise text gives a requirement or step for
users outside the conditions (an approval, a form, a condition, a deadline) the reply states it, per group when the
text splits by group, since the draft does not know the persona. Round 9 sample 25 answered only "not required" for a user
one year over a band. The effect is the model's (prompt only; the offline count is the exposure, D113).
**A question names only what its rule says (D106).** The draft sees the whole passage and sometimes puts a detail of it
into the question (round 8, corpus A: "... ברשת אלפא" where neither the quote nor the consequence names the network), so
the reference answer does not cover what was asked. `question_context.absent_context_words` finds such words without a
word list: a question word is flagged when it is in the rule's passage, not in the rule's quote, consequence,
otherwise-text, other quotes or the schema's field, value and alias names, occurs in at most
`personalization.question_context_max_share` of the corpus's chunks (default 5%, at least 2 chunks), and is not in the
questions of three or more rules of the run (the model's habitual wording: "האם", "אני"); words are compared by
`rough_stem`. A flagged draft is written once more with a note naming the words (one extra call, counted in
`llm_calls.personal_redraft`); a second draft that still has one is rejected (`question_names_absent_context`). The
first prompt is unchanged, so no cached draft is lost. `0` turns the check off. Replayed on the cached round-8 drafts it
flags 1 of 38 rule drafts in corpus A (the known case) and 6 of 82 in corpus B (D106).
A question that restates a condition value gets the same single redraft with its own note (D109: round 9 lost a rule's 2
questions to a rejection; the note is appended after the D106 one, so cached redrafts of D106 still hit); the counts are
`question_restates_condition.{redrafted,rejected_after_redraft}`.
**One question per set of read values (D115).** The personas of one rule include one that meets it and one on its boundary,
and a boundary value that the personas share (a seniority of 48 months, the only value that meets "at least 48") gave the
same question, the same reply and the same values: round 10 had 60 of 197 questions in corpus B in such groups. An
answered question is skipped (`identical_question_and_answer`) when an earlier one of the same rule has the same
normalised question and expected answer and the persona's values of every condition key of the rule are equal (a derived
key such as age by its own value, `personal_questions.read_values`); the first persona in role order stays. A reply that
is equal for different values (two ages that both meet "at least 21") stays: the check does not guess that a band is the
same band. Clarifications are handled by the twin check below. Replayed on the cached round-10 drafts: B 197 to 174
questions, A unchanged (101).
**Twin rules ask once (D103).** Rules that split one table by band (before / from 2004; one child, two, three or more;
loan ceilings by seniority) each get a missing-field persona, drafted from the same table, and the model words their
question the same way, so the chatbot was asked the same clarification once per band (round 8, corpus B: 4 groups, 10
questions). A clarification is now keyed by (source file, the fields the rule reads, the fields it asks for, the question
text); the first rule in rule order asks and a later twin skips it (`clarify_twin_rule_already_asked` in the
diagnostics), while its answered questions stay. Rules of another file, on other field sets, asking for other fields or
worded differently are not twins: the holiday rows of one table (one right each, "which religion are you") all ask. The
persona's identity is not part of the key (each rule builds its own persona, so no two twins share one). The draft also says whether the answer `depends_on_profile` (default true); when it is false
(a phone number, a procedure anyone gets) and the rule is non-exclusive, the missing-field persona is
skipped (`clarify_skipped_generic_consequence`), because asking the user for a field the answer does
not need is a wrong expectation. The flag only removes questions; exclusive rules are unaffected. Claims are the branch claims plus the general-rule claim, so
a judge can tell a correct conclusion from a lucky one. The quote and chunk are the question's
evidence. `personal_basic` questions need one call per distinct profile field for the question text;
the answer ("לפי הפרופיל שלך, label: value", a number with its `unit`: "אחוז הנכות: 100%") is built from the persona and cites no document.
The N questions take one pair per field first (`_spread_over_fields`, D112), so a run with enough fields asks N different ones.
A yes/no flag is asked as a yes/no question (its own prompt) and answered "כן, לפי הפרופיל שלך יש לך <label>" or
"לא, ... אין לך <label>" (`wording.flag_yes`, `wording.flag_no`, D105); its claim stays "<label>: כן/לא".

`SilverQuestion` gains `persona_id`, `profile_keys` (source fields the rule depends on) and
`user_info`; they join the stable-id identity only when `persona_id` is set, so existing ids do not
change. `review-export` adds a read-only `persona_readable` column.

Limits: one draft per rule, so a persona-specific conclusion is the branch text; personas keep only
the relations the schema's constraints state (anything else is independent); as-of is not part of the rule cache key (rules do not depend on it) but
is part of the questions' content.

## 22.5 Evaluating personal questions (`adapters.py`, `evaluator.py`, `persona_report.py`, D44)

**Delivery.** `HttpChatbotAdapter` gets `persona_delivery` and, for `user_line`, `user_line_field`. For a
question with a `persona_id`: `user_line` posts `user_info` in the flat request property
`user_line_field` next to the question; `prompt_prefix` prepends `wording.persona_prefix` ("details of the
asking user ... the question ...") to the question text; `none` posts the bare question and is the
control. A personal question with no strategy raises instead of being asked bare, and the strategy is
stored on the result (`ChatbotResult.persona_delivery`). The evaluation contract carries the strategy,
the field name and a hash of the preamble, only when the set has personal questions. Which strategy
the real platform consumes is open (D17 is provisional): the options exist so the three can be measured
against each other rather than assumed.

**Verdict.** `SilverQuestion.persona_verdict` (`applies`, `does_not_apply`, `clarify`, `profile_lookup`)
is set by `personal_questions.py` from the same code decision that wrote the expected answer.
`persona_report.persona_verdict` reads it and, for a set written before it existed, derives it from the
task and the rationale (`unknown` when that fails, so the row stays visible).

**Judge.** For a persona question the judge prompt gets `PERSONA_NOTE`: the profile, the decisive fields
and the verdict as fixed facts, the instruction to set `answered_for_wrong_persona` when a conclusion holds
for another profile but not this one, and nothing about the delivery. `classify` returns
`answered_for_wrong_persona` after the hallucination, clarification and abstention steps. It is outside
`report.RISKY` and the misinformation rate: it is a wrong-fit answer, not a claim contradicted by evidence.

**Metrics.** `persona_report.summarize_personal` (summary key `personalization`) gives accuracy by verdict
class and delivery, the clarify-handling rate, the unneeded-clarification rate (a clarification on a row the
profile decides), the wrong-persona rate and a paired comparison against `--compare-with` rows of the same
id, question and persona (typically the `none` run): gained and lost questions. Counts only; a
significance test is E8's.

Limits: a judge that sets the wrong-persona flag is an LLM call like any other and is covered by the
second vote only through the `risky_outcome` trigger; the real platform's use of the line is unverified;
offline tests use fake LLMs and prove the wiring, not live behavior.

## 22.6 Why

- Pinning the vocabulary to the schema is what makes the field list dynamic and keeps model output
  checkable: a rule naming a key or value outside the schema can be rejected in code.
- Mirroring the platform's keys, labels and line format means a persona can be handed to the
  platform unchanged, and a question's expected answer is judged against what the model actually
  saw. Delivery is proposed as one optional per-row "user details" column in the dataset-evaluation
  upload, passed to the same function that builds the normal chat prompt (D17, provisional).
- Pairwise coverage follows combinatorial-testing practice: most failures involve few interacting
  parameters, so all pairs catch most of them at a small fraction of the full product.
- `open_values` exists because the value lists (family status, service type) are not yet confirmed
  against the platform's data; it lets a real profile pass while `profile-check` shows which lists
  need extending.
- Gender and religion are `special_category` but may be conditions (owner, D16); the plan's
  invariance checks test that answers do not change with them where no document conditions on them.
