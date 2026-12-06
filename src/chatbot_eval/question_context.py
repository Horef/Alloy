"""Context a personal question borrows from the document that its rule does not state (D106).

The drafting model sees the whole passage and sometimes puts a detail of it into the question: a network's name
that the rule's quote and consequence never mention. The chatbot is then asked about something the reference answer
does not cover. `absent_context_words` finds such words in code, with no word list: a word of the question counts when
it (1) is in the rule's own passage, (2) is not in the rule's quote, consequence, otherwise-text, other quotes or the
profile schema's field and value names, (3) is rare across the corpus's chunks (a distinctive name or term, not
a common word), and (4) is not one the model uses in a quarter of the run's questions (its habitual wording:
"האם", "אני"). Words are compared by `hebrew_text.rough_stem`, so a prefix or an ending does not hide a match.

Pure functions over text; `personal_questions.build_personal_questions` calls them and redrafts a flagged question once.
`copied_run` measures how much of a clarification's decision phrase is copied from the rule's outcome (D110).
"""
from __future__ import annotations

from collections import Counter

from .hebrew_text import quote_words, rough_stem
from .profiles import ProfileSchema
from .rules import ProfileRule

HABITUAL_SHARE = 0.25  # a word in this share of the questions (and at least 3) is the model's own phrasing, not borrowed context


def stems(text: str) -> set[str]:
    """The comparable stems of the words (three letters or more) of `text`."""
    return {rough_stem(word) for word in quote_words(text)}


def document_frequency(chunk_texts: list[str]) -> Counter[str]:
    """For each stem, in how many chunks it occurs."""
    frequency: Counter[str] = Counter()
    for text in chunk_texts:
        frequency.update(stems(text))
    return frequency


def habitual_words(questions: list[str]) -> set[str]:
    """Stems that occur in at least `HABITUAL_SHARE` of the questions (and in 3 or more)."""
    counts: Counter[str] = Counter()
    for question in questions:
        counts.update(stems(question))
    return {stem for stem, count in counts.items() if count >= max(3, HABITUAL_SHARE * len(questions))}


def rule_vocabulary(schema: ProfileSchema, rule: ProfileRule) -> set[str]:
    """Stems the rule itself says: its texts and the names of the profile fields and values it can use."""
    texts = [rule.quote, rule.consequence, rule.otherwise, *(other.quote for other in rule.other_quotes)]
    for item in schema.fields:
        texts += [item.label, item.user_label, *item.values, *item.value_labels.values(), *item.label_aliases,
                  *(alias for aliases in item.aliases.values() for alias in aliases)]
    for item in schema.derived:
        texts += [item.label, item.user_label, *item.label_aliases]
    return set().union(*(stems(text) for text in texts if text))


def absent_context_words(
    question: str, vocabulary: set[str], passage: str, frequency: Counter[str], max_frequency: int, habitual: set[str],
) -> list[str]:
    """The distinctive words of `question` that its rule does not state (see the module text); in question order."""
    passage_stems = stems(passage)
    found: list[str] = []
    for word in quote_words(question):
        stem = rough_stem(word)
        if (stem in passage_stems and stem not in vocabulary and stem not in habitual
                and frequency[stem] <= max_frequency and len(stem) >= 3 and word not in found):
            found.append(word)
    return found


def copied_run(text: str, sources: list[str]) -> int:
    """The longest run of consecutive words (stems, three letters or more) that `text` shares with any of `sources` (D110).

    A short phrase that names a right shares a few words with the rule's consequence; one that shares a long run states
    the consequence itself.
    """
    mine = [rough_stem(word) for word in quote_words(text)]
    best = 0
    for source in sources:
        theirs = [rough_stem(word) for word in quote_words(source)]
        for start in range(len(mine)):
            for other in range(len(theirs)):
                length = 0
                while start + length < len(mine) and other + length < len(theirs) and mine[start + length] == theirs[other + length]:
                    length += 1
                best = max(best, length)
    return best
