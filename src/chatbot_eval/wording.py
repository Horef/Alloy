"""The domain wording of the prompts and checks, as data: who asks, which examples to show, what the chatbot says when it fails.

`Wording` holds every word the pipeline would otherwise hard-code about one corpus or platform: the noun
for the people who type the questions (`user_noun`), example populations and example broad questions for the
broad-question prompt, the kinds of named things the graph extraction looks for (`entity_hint`), the
chatbot's placeholder answers that count as a failure, the preamble that carries a persona's profile line
(`persona_prefix`) and the defaults of `generate-prompt` (`assistant_name`, `audience`). The defaults are the
text the first corpus ran with, so a config without a `[wording]` table renders every prompt byte for byte as
before (D81); another domain sets the keys in `config.toml`. `config.load_settings` reads one config key per
field, so a new field needs no loader change, only a README row and an example line (a test checks).

A leaf module: it imports nothing from the package.
"""
from __future__ import annotations

from dataclasses import dataclass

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

    def broad_examples(self) -> str:
        """The example questions as the broad prompt shows them: `"a" or "b"`."""
        return " or ".join(f'"{question}"' for question in self.broad_example_questions)


DEFAULT_WORDING = Wording()
