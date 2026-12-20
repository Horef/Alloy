"""The domain wording of the prompts and checks, as data: who asks, which examples to show, what the chatbot says when it fails.

`Wording` holds every word the pipeline would otherwise hard-code about one corpus or platform: the noun
for the people who type the questions (`user_noun`), example populations and example broad questions for the
broad-question prompt, the kinds of named things the graph extraction looks for (`entity_hint`), the
chatbot's placeholder answers that count as a failure, the preamble that carries a persona's profile line
(`persona_prefix`) and the defaults of `generate-prompt` (`assistant_name`, `audience`). The defaults are the
text the first corpus ran with, so a config without a `[wording]` table renders every prompt byte for byte as
before (D81); another domain sets the keys in `config.toml`. `config.load_settings` reads one config key per
field, so a new field needs no loader change, only a README row and an example line (a test checks).

The same table holds the words the code builds into reference answers: how each operator of a rule condition
reads in a "does not apply" reason (D104: `cond_*`, `date_cond_*`, `list_joiner`, `own_value_reason`,
`reason_prefix`, `alternatives_reason`, `as_of_text`, `no_record_text`) and how a yes/no profile flag is answered
in a `personal_basic` question (D105: `flag_yes`, `flag_no`), and how a date is written there (D111: `date_format`).

A leaf module: it imports nothing from the package. `join_prefixes` writes a Hebrew prefix and the word after it as one word (D114).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_HEBREW_LETTER = "\u05d0-\u05ea"
_HYPHENATED_PREFIX = re.compile(rf"(?<![{_HEBREW_LETTER}])([ובכלמש])-(?=[{_HEBREW_LETTER}])")


def join_prefixes(text: str) -> str:
    """A one-letter prefix written with a hyphen before a Hebrew word is joined to it: "מ-התאריך" is "מהתאריך" (D114).

    The hyphen belongs before a number or a Latin word ("מ-12"), never before a Hebrew word. The article after ב, כ or ל
    merges with the prefix ("בתאריך", not "בהתאריך") but a word that merely starts with ה in its root looks the same, so
    that case keeps its hyphen rather than guess; מ keeps the article ("מהתאריך").
    """
    def join(match: re.Match) -> str:
        if match.group(1) in "בכל" and match.string[match.end()] == "ה":
            return match.group(0)
        return match.group(1)
    return _HYPHENATED_PREFIX.sub(join, text)


# The chatbot's own message when answer generation failed behind a successful search: not an answer.
_SUMMARY_FAILURE = "לא הצלחנו ליצור סיכום לשאילתת החיפוש שלך, אבל כן מצאנו כמה תוצאות."


@dataclass(frozen=True)
class Wording:
    user_noun: str = "soldier"
    broad_example_questions: tuple[str, ...] = ("מה הזכויות שלי?", "אני חייל בודד, מה מגיע לי?")
    # Line breaks are kept as written: they are part of the prompt text the caches were keyed on.
    population_examples: str = (
        "lone soldiers, married soldiers, parents, combat soldiers, new immigrants,\n"
        "volunteers, soldiers with dietary needs"
    )
    entity_hint: str = (
        "organizations, military units, roles,\n"
        "  ranks, forms, benefits, programs, allowances, places, systems, or named procedures"
    )
    placeholder_answers: tuple[str, ...] = (_SUMMARY_FAILURE,)
    persona_prefix: str = "פרטי המשתמש ששואל: {user_info}\n\nהשאלה: {question}"
    assistant_name: str = "העוזר הדיגיטלי"
    audience: str = "משתמשי הארגון"
    # Owner decisions for `generate-prompt`, authoritative for the generator (scope, referral wording, audience...);
    # empty: the generator lists such choices as assumptions to review (D127).
    prompt_decisions: tuple[str, ...] = ()
    # Exact lines code appends to a generated prompt as a fixed block, one per sensitive situation with its contact
    # ("מצוקה נפשית: ..."); never written by the model. Empty: no block (D127).
    emergency_referrals: tuple[str, ...] = ()
    # How a rule condition reads in a "does not apply" reason (D104). Placeholders: {label} the field's name, {value}
    # the one value, {values} a list written "a, b or c". `date_cond_*` apply to date fields, the rest to everything else.
    cond_eq: str = "{label}: {value}"
    cond_ne: str = "{label}: לא {value}"
    cond_in: str = "{label}: {values}"
    cond_not_in: str = "{label}: כל ערך מלבד {values}"
    cond_lt: str = "{label} פחות מ-{value}"
    cond_lte: str = "{label} לכל היותר {value}"
    cond_gt: str = "{label} יותר מ-{value}"
    cond_gte: str = "{label} לפחות {value}"
    date_cond_lt: str = "{label} לפני {value}"
    date_cond_lte: str = "{label} עד {value} (כולל)"
    date_cond_gt: str = "{label} אחרי {value}"
    date_cond_gte: str = "{label} מ-{value} ואילך"
    list_joiner: str = "או"
    reason_prefix: str = "הכלל אינו חל עליך: "
    own_value_reason: str = "{label} שלך: {shown}, והכלל חל על {requirement}"
    alternatives_reason: str = "אף אחד מהתנאים החלופיים אינו מתקיים: "
    as_of_text: str = "התאריך שבו נשאלת השאלה"
    no_record_text: str = "אין רשומה כזו"
    # How a date reads in a reference answer (a strftime format, D111): the user's own date and the dates of a condition.
    date_format: str = "%d.%m.%Y"
    # The reference answer of a `personal_basic` question about a yes/no flag; {label} is the field's name (D105).
    flag_yes: str = "כן, לפי הפרופיל שלך יש לך {label}"
    flag_no: str = "לא, לפי הפרופיל שלך אין לך {label}"

    def condition(self, op: str, label: str, values: list[str], *, date: bool = False) -> str:
        """One rule condition as words, for a "does not apply" reason: "ותק בקבע (חודשים) פחות מ-12", never "< 12" (D104).

        A list is written "a, b or c" with `list_joiner`; an operator without a template (a future one) keeps its
        own name, so it shows instead of vanishing.
        """
        template = getattr(self, f"date_cond_{op}", "") if date else ""
        template = template or getattr(self, f"cond_{op}", "") or "{label} {op} {values}"
        return join_prefixes(template.format(label=label, value=values[0] if values else "", values=self.join_list(values), op=op))

    def join_list(self, values: list[str]) -> str:
        if len(values) < 2:
            return "".join(values)
        return f"{', '.join(values[:-1])} {self.list_joiner} {values[-1]}"

    def broad_examples(self) -> str:
        """The example questions as the broad prompt shows them: `"a" or "b"`."""
        return " or ".join(f'"{question}"' for question in self.broad_example_questions)


DEFAULT_WORDING = Wording()

# The placeholders each template field may use (`config` rejects others, so a typo fails at load, not mid-run).
_CONDITION_PLACEHOLDERS = frozenset({"label", "value", "values", "op"})
TEMPLATE_PLACEHOLDERS: dict[str, frozenset[str]] = {
    **{f"{prefix}cond_{op}": _CONDITION_PLACEHOLDERS
       for prefix in ("", "date_") for op in ("eq", "ne", "in", "not_in", "lt", "lte", "gt", "gte")
       if (prefix, op) not in {("date_", "eq"), ("date_", "ne"), ("date_", "in"), ("date_", "not_in")}},
    "own_value_reason": frozenset({"label", "shown", "requirement"}),
    "flag_yes": frozenset({"label"}),
    "flag_no": frozenset({"label"}),
}
