"""Tests of the Hebrew number-word helper: single words, prefixes, dual forms and compound numbers."""
import pytest

from chatbot_eval.hebrew_numbers import find_numbers, parse_number_word, tokenize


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
