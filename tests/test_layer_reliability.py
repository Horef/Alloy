"""Tests for layer_reliability: signals of a broken Hebrew text layer, the score, and the corpus word list.

The pages are invented from a small word list (no corpus text): clean pages with numbers, dates, brackets and
English words, and the same pages broken the ways Hebrew extraction breaks them.
"""
import random

import pytest

from chatbot_eval.layer_reliability import KnownWords, assess_layer

WORDS = """עובד עובדים חייל חיילים קצין קצינים זכאי זכאים הטבה הטבות חופשה חופשות בקשה בקשות טופס טפסים אישור אישורים
תקופה תקופות שירות שירותים משפחה משפחות ילד ילדים הורה הורים מענק מענקים תשלום תשלומים חודש חודשים שנה שנים יום ימים
הוצאה הוצאות החזר החזרים נסיעה נסיעות לימודים קורס קורסים מדריך מדריכים נוהל נהלים סעיף סעיפים פרק פרקים הנחיה הנחיות
מפקד מפקדים יחידה יחידות מערכת מערכות פנייה פניות תשובה תשובות מסמך מסמכים תנאי תנאים זכות זכויות חובה חובות
מגיש מגישים מקבל מקבלים מאשר מאשרים בודק בודקים מעביר מעבירים נקבע נקבעו הוגשה הוגשו אושרה אושרו נדרש נדרשת
מותר אסור חייב רשאי יכול צריך עשוי לפי בהתאם לאחר לפני במהלך עד מאז בין על אל עם בלי ללא כל אחד אחת שני שתי
ראשון שנייה שלישי רביעי ארוך קצר חדש ישן גבוה נמוך מלא חלקי מיוחד רגיל דחוף שוטף קבוע זמני מלא שנתי חודשי""".split()
PREFIXES = ["", "", "", "ה", "ב", "ל", "מ", "ו", "של"]


def _sentence(rng):
    words = [rng.choice(PREFIXES) + rng.choice(WORDS) for _ in range(rng.randint(6, 12))]
    extras = [
        lambda: f"ב-{rng.randint(1000, 2999)}", lambda: f"{rng.randint(10, 99)}%", lambda: f"({rng.choice(WORDS)} {rng.randint(2, 40)})",
        lambda: f"{rng.randint(1, 28)}/{rng.randint(1, 12)}/20{rng.randint(20, 29)}", lambda: "SLA", lambda: f"סעיף {rng.randint(2, 99)}.{rng.randint(1, 9)}",
    ]
    for _ in range(rng.randint(0, 2)):
        words.insert(rng.randint(0, len(words)), rng.choice(extras)())
    return " ".join(words) + "."


def _page(seed, sentences=9):
    rng = random.Random(seed)
    return "\n".join(_sentence(rng) for _ in range(sentences))


def _reverse_words(text):
    return " ".join(word[::-1] if any("א" <= ch <= "ת" for ch in word) else word for word in text.split(" "))


def _glue(text):
    words = text.split(" ")
    return " ".join("".join(words[i:i + 6]) for i in range(0, len(words), 6))


def _mirror_brackets(text):
    return text.translate(str.maketrans("()[]", ")(]["))


def _reverse_numbers(text):
    return " ".join(word[::-1] if word.strip("()%.,ב-").replace("/", "").isdigit() or "/" in word else word for word in text.split(" "))


def _flip_prefixes(text):
    import re
    return re.sub(r"(?<![\wא-ת])([ה-ל])-(\d+)", lambda m: f"{m.group(2)}-{m.group(1)}", text)


CLEAN = [_page(seed) for seed in range(60)]


def test_clean_pages_score_low_on_every_signal():
    scores = [assess_layer(page).score for page in CLEAN]
    assert max(scores) < 0.2, sorted(scores)[-3:]
    assert all(assess_layer(page, page).signals.get("reversed_finals", 0) < 0.03 for page in CLEAN)  # the model's page equals the layer


@pytest.mark.parametrize("name,transform", [
    ("reversed words", _reverse_words),
    ("glued words", _glue),
    ("reversed words and mirrored brackets", lambda t: _mirror_brackets(_reverse_words(t))),
])
def test_each_kind_of_broken_layer_scores_above_the_bar(name, transform):
    scores = [assess_layer(transform(page), page).score for page in CLEAN]
    assert min(scores) >= 0.5, (name, sorted(scores)[:3])


def test_digit_and_bracket_breakage_adds_up_with_other_signals_but_one_alone_stays_under_the_bar():
    mirrored = [assess_layer(_mirror_brackets(page), page) for page in CLEAN]
    # Two mirrored pairs on one line can pair with each other (`)a( )b(`), so not every bracket is unmatched.
    assert all(a.signals["brackets"] >= 0.4 for a in mirrored if "brackets" in a.signals) and any("brackets" in a.signals for a in mirrored)
    assert max(a.score for a in mirrored) < 0.5  # mirrored brackets alone are not enough (weight 0.45)
    markers = assess_layer("\n".join(f"{n}) {_sentence(random.Random(n))}" for n in range(1, 8)) + "\nא) סעיף ב) סעיף ג) סעיף")
    assert "brackets" not in markers.signals or markers.signals["brackets"] < 0.2  # list markers are not broken brackets
    both = [assess_layer(_reverse_numbers(_mirror_brackets(page)), page) for page in CLEAN]
    assert sum(a.score >= 0.5 for a in both) >= 0.9 * len(both)
    reversed_numbers = [assess_layer(_reverse_numbers(page), page) for page in CLEAN]
    assert sum("digit_reversal" in a.signals and a.signals["digit_reversal"] > 0.5 for a in reversed_numbers) >= 0.8 * len(CLEAN)
    flipped = assess_layer("ב-2026 וגם ב-2027 והחל מ-15 לחודש ובתוך 30 יום. " * 3 + _page(1))
    assert flipped.signals["digit_mixing"] == 0
    broken = assess_layer(_flip_prefixes("ה-2026 וגם ה-2027 והחל ל-15 לחודש ובתוך ב-30 יום. ") * 3 + _page(1))
    assert broken.signals["digit_mixing"] > 0.3


def test_a_word_list_from_the_corpus_flags_letter_soup_and_leaves_a_pages_own_words_out():
    known = KnownWords()
    own = {}
    for index, page in enumerate(CLEAN[:40]):
        own[index] = known.add(page)
    assert known.usable()
    unseen = _page(999)
    assert assess_layer(unseen, unseen, known).signals["unknown_words"] < 0.25
    soup = " ".join("".join(random.Random(i).choice("אבגדהוזחטיכלמנסעפצקרשת") for _ in range(5)) for i in range(60))
    assessment = assess_layer(soup, None, known)
    assert assessment.signals["unknown_words"] > 0.8 and assessment.score >= 0.5
    # The page's own words do not vouch for it: with them left out, a page of words nobody else used is unknown.
    lone = KnownWords()
    for index, page in enumerate(CLEAN[:40]):
        lone.add(page)
    mine = lone.add(soup)
    assert assess_layer(soup, None, lone, own=mine).signals["unknown_words"] > 0.8
    assert assess_layer(soup, None, lone).signals["unknown_words"] < 0.2  # counting its own words, it looks known


def test_too_little_text_is_not_judged_and_the_report_explains_a_score():
    assert assess_layer("שלום עולם").score == 0 and assess_layer("שלום עולם").reason == "too little text to judge the layer"
    assert assess_layer("").signals == {}
    assert assess_layer(CLEAN[0]).reason == "no sign of a broken layer"
    report = assess_layer(_reverse_words(CLEAN[0]), CLEAN[0]).report()
    assert report["score"] >= 0.5 and "reversed_finals" in report["signals"] and "final letters inside words" in report["reason"]


LATIN_SOUP = "".join(random.Random(5).choice("abcdefghijklmnopqrstuvwxyz  ") for _ in range(400))


def test_a_layer_in_latin_letters_where_the_model_reads_hebrew_is_broken():
    """OCR run without the Hebrew language returns Latin letter soup; the model's page shows what the script should be."""
    page = _page(3)
    assessment = assess_layer(LATIN_SOUP, page)
    assert assessment.signals["script_mismatch"] > 0.9 and assessment.score >= 0.9
    assert "script_mismatch" not in assess_layer(LATIN_SOUP).signals  # without the model's page there is nothing to compare with
    assert all(assess_layer(clean, clean).signals["script_mismatch"] == 0 for clean in CLEAN[:10])
    assert "script_mismatch" not in assess_layer("12 34 56", page).signals  # a layer with (almost) no letters is not a script
    assert assess_layer(page, "x".join("abc" for _ in range(30))).signals.get("script_mismatch", 0) == 0  # the model's page in Latin: not a mismatch to blame the layer for


def test_numbers_that_differ_from_the_models_while_the_words_agree_break_the_layer():
    """A font that maps digits to other digits leaves every word right and every number wrong."""
    numbers = "\n".join(f"{n}. סעיף {n * 7 + 11} עד {n * 13 + 29} ובין {n * 3 + 101}" for n in range(1, 7))
    page = _page(4) + "\n" + numbers
    swapped = page.translate(str.maketrans("0123456789", "3948170562"))
    assessment = assess_layer(swapped, page)
    assert assessment.signals["digit_disagreement"] > 0.8 and assessment.score >= 0.5
    assert "numbers that differ" in assessment.reason
    assert assess_layer(page, page).signals["digit_disagreement"] == 0
    # The model dropping half of the page is not the layer's digits being wrong: the words do not agree, so the signal is absent.
    assert "digit_disagreement" not in assess_layer(swapped, "\n".join(page.splitlines()[:3]) + "\n" + _page(77)).signals
    assert "digit_disagreement" not in assess_layer(swapped.replace("סעיף", "xx"), "טקסט אחר לגמרי " * 5 + numbers).signals
