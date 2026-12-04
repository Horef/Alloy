"""Tests of hebrew_text: normalization, prefix stems, similarity, stems and number words."""
import ast
from pathlib import Path

import pytest

import chatbot_eval.hebrew_text as hebrew_text
from chatbot_eval.hebrew_text import (
    digit_groups,
    find_durations,
    find_numbers,
    long_words,
    normalize_entity,
    normalize_text,
    parse_number_word,
    plural_forms,
    prefix_forms,
    prefix_stems,
    quote_normalized,
    quote_words,
    rough_stem,
    same_stem,
    token_similarity,
    tokenize,
    word_set,
)


def test_hebrew_text_is_a_leaf_module():
    imports = [
        node for node in ast.walk(ast.parse(Path(hebrew_text.__file__).read_text(encoding="utf-8")))
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert not [node for node in imports if getattr(node, "level", 0) or "chatbot_eval" in ast.dump(node)]


def test_normalizations_differ_in_what_they_remove():
    assert normalize_entity('מע"מ  ר\u05b7ב') == "מעמ רב"
    assert normalize_text("  A\n b\tC ") == "a b c"
    assert quote_normalized("**שכר** \u200fיסוד\u05be\u201cבסיס\u201d") == 'שכר יסוד-"בסיס"'
    assert word_set("Ab, ab cd") == {"ab", "cd"}


def test_prefix_stems_are_candidates_longest_last():
    assert prefix_stems("ולעובד") == ["לעובד", "עובד"]
    assert prefix_stems("שכר") == []  # too short to strip
    assert prefix_stems("abcd") == []  # not Hebrew


def test_token_similarity_equates_a_prefixed_word_with_a_bare_one_only():
    assert token_similarity({"השכר", "גבוה"}, {"שכר", "גבוה"}) == 1.0
    assert token_similarity({"הורה"}, {"מורה"}) == 0.0
    assert token_similarity(set(), set()) == 0.0


def test_stem_helpers_compare_prefixes_and_endings():
    assert prefix_forms("ולילדים") == {"ולילדים", "לילדים", "ילדים"}
    assert same_stem("ילד", "לילדים") and same_stem("נשוי", "נשואים")
    assert not same_stem("חייל", "מורה")
    assert rough_stem("זכאים") == rough_stem("זכאות") and rough_stem("abc") == "abc"


def test_word_tokenizers():
    assert long_words("אב גדול 12 של_ו") == ["גדול"]
    assert quote_words("**גדול** וקטן") == ["גדול", "וקטן"]
    assert digit_groups("21 ו-3.5 ו2") == ["21", "3.5", "2"]


@pytest.mark.parametrize("word, value", [
    ("אחד", 1), ("אחת", 1),
    ("שניים", 2), ("שתיים", 2), ("שתים", 2), ("שני", 2), ("שתי", 2),
    ("שנתיים", 2), ("חודשיים", 2), ("שבועיים", 2), ("יומיים", 2), ("שעתיים", 2),
    ("שלוש", 3), ("שלושה", 3), ("ארבע", 4), ("ארבעה", 4), ("חמש", 5), ("חמישה", 5), ("שש", 6), ("שישה", 6),
    ("שבע", 7), ("שבעה", 7), ("שמונה", 8), ("תשע", 9), ("תשעה", 9), ("עשר", 10), ("עשרה", 10),
    ("עשרים", 20), ("שלושים", 30), ("ארבעים", 40), ("תשעים", 90), ("מאה", 100), ("מאתיים", 200), ("אפס", 0),
    ("לשלושה", 3), ("ושתי", 2), ("בשש", 6), ("לשנתיים", 2), ("וחודשיים", 2), ("מארבע", 4), ("כשבע", 7),
])
def test_number_words_and_their_prefixed_forms(word, value):
    assert parse_number_word(word) == value


@pytest.mark.parametrize("word", ["ילד", "שבת", "חיילת", "שנה", "שנים", "בשנים", "ששון", "אחדות", "", "123", "ו", "ל", "מאות"])
def test_other_words_are_not_numbers(word):
    assert parse_number_word(word) is None  # "שנים" is "years"; only "שנים עשר" is a number (below)


def values(text: str) -> list[float]:
    return [mention.value for mention in find_numbers(text)]


def test_digits_and_words_are_found_with_token_positions():
    text = "חייל בן 21 עם שלושה ילדים"
    mentions = find_numbers(text)
    assert [m.value for m in mentions] == [21, 3]
    tokens = tokenize(text)
    assert [tokens[m.start] for m in mentions] == ["21", "שלושה"] and all(m.end == m.start + 1 for m in mentions)
    assert values("ב-21 וגם ל3.5 שנים") == [21, 3.5]


@pytest.mark.parametrize("text, expected", [
    ("אחד עשר ילדים", [11]), ("אחת עשרה שנים", [11]), ("שנים עשר חודשים", [12]), ("שתים עשרה", [12]),
    ("שלושה עשר", [13]), ("עשרים ושלוש שנים", [23]), ("שלושים וחמש", [35]), ("ארבעים", [40]),
    ("מאה ועשרים יום", [120]), ("שלוש מאות", [300]), ("מאתיים וחמישים", [250]),
    ("שנתיים ושלושה חודשים", [2, 3]), ("אחד או שניים", [1, 2]), ("עשר", [10]), ("חמש שנים", [5]),
])
def test_compound_numbers_are_one_mention(text, expected):
    assert values(text) == expected


def test_a_compound_spans_all_its_tokens():
    (mention,) = find_numbers("בעל עשרים ושלוש שנות ותק")
    assert (mention.value, mention.end - mention.start) == (23, 2)


def test_a_plural_keeps_its_own_gender():
    assert plural_forms("חייל") == {"חייל", "חיילים"}
    assert plural_forms("חיילת") == {"חיילת", "חיילות"}
    assert plural_forms("ישראלית") == {"ישראלית", "ישראליות"}  # never the other gender's singular
    assert "חיילת" not in plural_forms("חייל") and "חיילים" not in plural_forms("חיילת")


@pytest.mark.parametrize("text, expected", [
    ("מי שנגמר לו 3 שנים", [(3, "year", "plain")]),
    ("שנתיים בשירות", [(2, "year", "plain")]),
    ("ששת החודשים הראשונים", [(6, "month", "plain")]),  # the construct form of six
    ("ותק של שנה בקבע", [(1, "year", "bare")]),
    ("5 פעמים בשנה", []),  # "per year" is not a length of time
    ("3 שנים ו-9 חודשים", [(45, "month", "sum")]),
    ("שנה וארבעה חודשים לפחות", [(16, "month", "sum")]),
    ("שבוע ושלושה ימים", [(10, "day", "sum")]),
    ("שנתיים ושלושה ימים", [(2, "year", "plain"), (3, "day", "plain")]),  # a year and days are not summed
    ("גיל 21 ומעלה", []),
])
def test_durations_are_numbers_with_their_unit_of_time(text, expected):
    assert [(item.value, item.unit, item.kind) for item in find_durations(text)] == expected
