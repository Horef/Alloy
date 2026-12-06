"""How far a PDF's text layer can be trusted: a score from signals of broken Hebrew extraction (D101).

Many Hebrew PDFs store text so that an extractor returns reversed words, glued words, flipped numbers or mirrored
brackets. `pdf_markdown.convert_gemini` compares a model's transcription of a page with that text layer; when they
disagree, the question is who is wrong. `assess_layer` answers it from the layer alone (plus, for two signals, the
model's page and the words the corpus's own verified model pages have used):

| signal | what it measures | broken text shows |
|---|---|---|
| `reversed_finals` | Hebrew words with a final-form letter (ך ם ן ף ץ) before the last letter | words written backwards put the final letter first |
| `long_tokens` | Hebrew tokens of 16 letters or more | words glued together |
| `digit_mixing` | digit-bearing tokens with letters stuck to the digits, or a number before its prefix (`18-ל`) | numbers and prefixes in visual order |
| `digit_reversal` | the layer's digit runs that appear reversed in the model's page | numbers written backwards |
| `digit_disagreement` | the layer's digit runs absent from the model's page (and the model's from the layer's) although the words agree | digits mapped to other digits by the font |
| `script_mismatch` | the share of Hebrew among the letters of the model's page minus that of the layer | OCR run without the Hebrew language: Latin letter soup |
| `brackets` | brackets with no partner in reading order | mirrored brackets (`)text(`) |
| `unknown_words` | Hebrew letters in words no verified model page of the corpus has used | letter soup |

Each signal is mapped to `[0, 1]` by a ramp (`_RAMPS`: below `low` harmless, from `high` certain) and the page's score
is the noisy-or of the ramped values times their weights, so one strong signal, or several moderate ones, push it up. A signal that real documents show on their own (list markers
like `1)`, a number written next to its unit) weighs under the bar alone. A
signal with too little text to measure is absent, not zero. The ramps and weights are the method's own constants,
set on synthetic broken text (`tests/test_layer_reliability.py`); the bar above which a layer counts as unreliable is
`conversion.layer_distrust_threshold`, task-scale, and stays in the config.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .hebrew_text import HEBREW_PREFIXES, NIQQUD

_HEBREW_RUN = re.compile(r"[א-ת]+")
_HEBREW_LETTER = re.compile(r"[א-ת]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_MID_FINAL = re.compile(r"[ךםןףץ][א-ת]")
_DIGIT_RUN = re.compile(r"\d{2,}")
_LETTER_AND_DIGIT = re.compile(r"[א-ת]\d|\d[א-ת]")
_NUMBER_BEFORE_PREFIX = re.compile(r"\d[-־][א-ת]{1,2}(?![א-ת])")
_MARKUP = re.compile(r"<!--.*?-->|<br>|^\s*-{3,}\s*$|^\s*\|?(?:\s*-{3,}\s*\|)+\s*$|[#*|>`]", re.MULTILINE | re.DOTALL)
_ENUMERATOR = re.compile(r"(?:^|\s)(?:\d{1,3}|[א-תA-Za-z])$")  # what precedes the closer of a list item such as "1)" or "א)"
_BRACKETS = {"(": ")", "[": "]"}
_CLOSERS = {")": "(", "]": "["}

LONG_TOKEN_LETTERS = 16
MIN_HEBREW_WORDS = 12  # fewer Hebrew words than this and the word-level signals are absent
MIN_DIGIT_TOKENS = 3
MIN_DIGIT_RUNS = 4  # digit runs each page needs for `digit_disagreement`
MIN_AGREEING_WORDS = 0.7  # share of the model's Hebrew letters that must be in words the layer has too, for `digit_disagreement`
MIN_SCRIPT_LETTERS = 40  # Hebrew plus Latin letters each page needs for `script_mismatch`
MIN_BRACKETS = 4
MIN_VOCABULARY = 300  # distinct words the corpus's verified pages must have used before `unknown_words` counts

# signal -> (value at which it starts to count, value at which it is certain, weight in the score)
_RAMPS: dict[str, tuple[float, float, float]] = {
    "reversed_finals": (0.03, 0.15, 1.0),
    "long_tokens": (0.02, 0.20, 0.8),
    "digit_mixing": (0.10, 0.50, 0.45),
    "digit_reversal": (0.15, 0.50, 0.8),
    "digit_disagreement": (0.30, 0.70, 0.8),
    "script_mismatch": (0.30, 0.70, 1.0),
    "brackets": (0.20, 0.60, 0.45),
    "unknown_words": (0.45, 0.85, 0.7),
}
_LABELS = {
    "reversed_finals": "final letters inside words", "long_tokens": "over-long tokens", "digit_mixing": "digits stuck to letters or before their prefix",
    "digit_reversal": "numbers written backwards", "digit_disagreement": "numbers that differ from the model's page",
    "script_mismatch": "Latin letters where the model reads Hebrew", "brackets": "unpaired brackets", "unknown_words": "words the corpus has not used",
}


def _ramp(name: str, value: float) -> float:
    low, high, weight = _RAMPS[name]
    return weight * min(1.0, max(0.0, (value - low) / (high - low)))


def _hebrew_words(text: str) -> list[str]:
    return [word for word in _HEBREW_RUN.findall(NIQQUD.sub("", _MARKUP.sub(" ", text))) if len(word) >= 2]


def _stems(word: str) -> list[str]:
    stems = [word]
    if len(word) >= 4 and word[0] in HEBREW_PREFIXES:
        stems.append(word[1:])
        if len(word) >= 5 and word[1] in HEBREW_PREFIXES:
            stems.append(word[2:])
    return stems


class KnownWords:
    """The Hebrew words the corpus's own verified model pages have used (a word list that needs no dictionary).

    `add(text)` records a page's words and returns what it added, so `unknown_share` can leave that page's own
    words out when it scores the page (a layer must not be vouched for by its own transcription).
    """

    def __init__(self) -> None:
        self.counts: Counter = Counter()

    def add(self, text: str) -> Counter:
        own = Counter(_hebrew_words(text))
        self.counts.update(own)
        return own

    def usable(self, own: Counter | None = None) -> bool:
        return len(self.counts) - len(own or ()) >= MIN_VOCABULARY

    def unknown_share(self, text: str, own: Counter | None = None) -> float | None:
        """The share of the Hebrew letters of ``text`` in words (or prefix stems) no other page has used; None without a usable list."""
        words = [word for word in _hebrew_words(text) if len(word) >= 3]
        if not self.usable(own) or len(words) < MIN_HEBREW_WORDS:
            return None
        own = own or Counter()

        def known(word: str) -> bool:
            return any(self.counts[stem] - own[stem] > 0 for stem in _stems(word))

        total = sum(len(word) for word in words)
        return sum(len(word) for word in words if not known(word)) / total


@dataclass
class LayerAssessment:
    """The reliability of one text layer: a score in [0, 1] (higher: more likely broken), the signal values and a reason."""

    score: float
    signals: dict[str, float] = field(default_factory=dict)  # the measured value of each signal that had enough text
    reason: str = ""

    def report(self) -> dict:
        return {"score": round(self.score, 3), "signals": {name: round(value, 3) for name, value in self.signals.items()}, "reason": self.reason}


def _bracket_share(text: str) -> float | None:
    """The share of brackets with no partner when each line is read in order (a mirrored `)x(` pairs nothing)."""
    total = unmatched = 0
    for line in text.splitlines():
        stack: list[str] = []
        for index, character in enumerate(line):
            if character in _BRACKETS:
                stack.append(character)
                total += 1
            elif character in _CLOSERS:
                if not stack and _ENUMERATOR.search(line[:index]):
                    continue  # a list marker ("1)", "א)") closes nothing it opened
                total += 1
                if stack and stack[-1] == _CLOSERS[character]:
                    stack.pop()
                else:
                    unmatched += 1
        unmatched += len(stack)
    return unmatched / total if total >= MIN_BRACKETS else None


def _agreeing_word_share(layer: str, model: str) -> float | None:
    """The share of the model's Hebrew letters that sit in words the layer has too; None when the model has too few."""
    wanted = Counter(_hebrew_words(model))
    have = Counter(_hebrew_words(layer))
    total = sum(len(word) * count for word, count in wanted.items())
    if total < 8 * 3:
        return None
    return sum(len(word) * min(count, have[word]) for word, count in wanted.items()) / total


def _script_mismatch(layer: str, model: str) -> float | None:
    def hebrew_share(text: str) -> float | None:
        hebrew, latin = len(_HEBREW_LETTER.findall(text)), len(_LATIN_LETTER.findall(text))
        return hebrew / (hebrew + latin) if hebrew + latin >= MIN_SCRIPT_LETTERS else None

    layer_share, model_share = hebrew_share(layer), hebrew_share(model)
    return None if layer_share is None or model_share is None else max(0.0, model_share - layer_share)


def _digit_signals(layer: str, model: str | None) -> dict[str, float]:
    tokens = [token for token in layer.split() if any(ch.isdigit() for ch in token)]
    signals: dict[str, float] = {}
    if len(tokens) >= MIN_DIGIT_TOKENS:
        bad = sum(bool(_LETTER_AND_DIGIT.search(token) or _NUMBER_BEFORE_PREFIX.search(token)) for token in tokens)
        signals["digit_mixing"] = bad / len(tokens)
    if model:
        produced = set(_DIGIT_RUN.findall(model))
        runs = [run for run in _DIGIT_RUN.findall(layer) if run != run[::-1]]
        if len(runs) >= MIN_DIGIT_TOKENS:
            signals["digit_reversal"] = sum(run not in produced and run[::-1] in produced for run in runs) / len(runs)
        all_layer, all_model = _DIGIT_RUN.findall(layer), _DIGIT_RUN.findall(model)
        if len(all_layer) >= MIN_DIGIT_RUNS and len(all_model) >= MIN_DIGIT_RUNS:
            agreement = _agreeing_word_share(layer, model)  # numbers only differ meaningfully where the words show it is the same page
            if agreement is not None and agreement >= MIN_AGREEING_WORDS:
                in_layer, in_model = set(all_layer), set(all_model)
                signals["digit_disagreement"] = min(
                    sum(run not in produced for run in all_layer) / len(all_layer),
                    sum(run not in in_layer for run in all_model) / len(all_model),
                )
    return signals


def assess_layer(layer: str, model: str | None = None, known: KnownWords | None = None, own: Counter | None = None) -> LayerAssessment:
    """Score the text layer ``layer`` of a page; ``model`` is the model's page, ``known`` the corpus's word list
    (``own``: the words of this page already in it, left out)."""
    text = NIQQUD.sub("", _MARKUP.sub(" ", layer))
    words = _hebrew_words(layer)
    signals: dict[str, float] = {}
    if len(words) >= MIN_HEBREW_WORDS:
        signals["reversed_finals"] = sum(bool(_MID_FINAL.search(word)) for word in words) / len(words)
        signals["long_tokens"] = sum(len(word) >= LONG_TOKEN_LETTERS for word in words) / len(words)
    signals.update(_digit_signals(text, model))
    if model:
        mismatch = _script_mismatch(text, NIQQUD.sub("", _MARKUP.sub(" ", model)))
        if mismatch is not None:
            signals["script_mismatch"] = mismatch
    brackets = _bracket_share(text)
    if brackets is not None:
        signals["brackets"] = brackets
    unknown = known.unknown_share(layer, own) if known is not None else None
    if unknown is not None:
        signals["unknown_words"] = unknown
    keep = 1.0
    for name, value in signals.items():
        keep *= 1.0 - _ramp(name, value)
    score = 1.0 - keep
    suspicious = sorted(((_ramp(name, value), name, value) for name, value in signals.items() if _ramp(name, value) >= 0.15), reverse=True)
    reason = (
        ", ".join(f"{_LABELS[name]} ({value:.0%})" for _, name, value in suspicious) if suspicious
        else ("no sign of a broken layer" if signals else "too little text to judge the layer")
    )
    return LayerAssessment(score, signals, reason)
