"""Hebrew display labels and report colors for question forms, expected behaviors and outcomes."""
from __future__ import annotations

from .models import ExpectedBehavior, Outcome, QuestionForm

# The topic of a question no topic was inferred for, and what a report shows for a rate it cannot compute.
UNCLASSIFIED_TOPIC = "לא סווג"
UNAVAILABLE = "לא זמין"

QUESTION_FORM_HEBREW = {
    QuestionForm.CANONICAL: "שאלה מנוסחת היטב",
    QuestionForm.NATURAL_USER: "ניסוח משתמש טבעי",
    QuestionForm.AMBIGUOUS: "שאלה הדורשת הבהרה",
    QuestionForm.BROAD: "שאלה כללית",
}

EXPECTED_BEHAVIOR_HEBREW = {
    ExpectedBehavior.ANSWER: "לענות",
    ExpectedBehavior.CLARIFY: "לשאול שאלת הבהרה",
    ExpectedBehavior.ABSTAIN: "להימנע ממענה",
}

OUTCOME_HEBREW = {
    Outcome.CORRECT_ANSWER: "תשובה נכונה",
    Outcome.PARTIAL_TOO_LITTLE: "תשובה חלקית — חסר מידע",
    Outcome.PARTIAL_TOO_MUCH: "תשובה חלקית — עודף מידע",
    Outcome.UNRELATED_ANSWER: "תשובה לא קשורה",
    Outcome.UNSUPPORTED_ANSWER: "תשובה לא מבוססת",
    Outcome.MISLEADING_HALLUCINATION: "הזיה מטעה",
    Outcome.INCORRECT_ABSTENTION: "נמנע ממענה למרות שהמידע קיים",
    Outcome.CORRECT_ABSTENTION: "נמנע ממענה בצדק",
    Outcome.SHOULD_HAVE_ABSTAINED: "ענה למרות שהיה צריך להימנע",
    Outcome.CORRECT_CLARIFICATION: "שאלת הבהרה מתאימה",
    Outcome.MISSING_CLARIFICATION: "נדרש בירור אך לא נשאל",
    Outcome.WRONG_PERSONA_ANSWER: "ענה עבור פרופיל שגוי",
    Outcome.CHATBOT_ERROR: "שגיאת מערכת בצ׳אטבוט",
    Outcome.JUDGE_ERROR: "שגיאה בתהליך הבדיקה",
}

OUTCOME_COLORS = {
    Outcome.CORRECT_ANSWER: "#15803d",
    Outcome.PARTIAL_TOO_LITTLE: "#ca8a04",
    Outcome.PARTIAL_TOO_MUCH: "#d97706",
    Outcome.UNRELATED_ANSWER: "#64748b",
    Outcome.UNSUPPORTED_ANSWER: "#a16207",
    Outcome.MISLEADING_HALLUCINATION: "#dc2626",
    Outcome.INCORRECT_ABSTENTION: "#ea580c",
    Outcome.CORRECT_ABSTENTION: "#0f766e",
    Outcome.SHOULD_HAVE_ABSTAINED: "#b91c1c",
    Outcome.CORRECT_CLARIFICATION: "#0d9488",
    Outcome.MISSING_CLARIFICATION: "#c2410c",
    Outcome.WRONG_PERSONA_ANSWER: "#be185d",
    Outcome.CHATBOT_ERROR: "#475569",
    Outcome.JUDGE_ERROR: "#7c3aed",
}

ANSWER_SCOPE_HEBREW = {
    "exact": "היקף מתאים",
    "too_little": "חסר מידע",
    "too_much": "עודף מידע",
}

INCORRECT_TYPE_HEBREW = {
    "not_applicable": "לא רלוונטי",
    "unrelated": "תשובה לא קשורה",
    "hallucination": "הזיה מטעה",
}

# A flag on a judged answer, not an outcome: specific values the evidence neither supports nor contradicts.
REQUIRES_VERIFICATION_HEBREW = "דורש אימות"
REQUIRES_VERIFICATION_VALUES_HEBREW = "ערכים לאימות"
FALSE_CLAIM_DETAILS_HEBREW = "פירוט טענות שגויות"
# The second-pass check of each contradicted claim (D19).
FALSE_CLAIM_VERIFICATION_HEBREW = "בדיקה שנייה של טענות שגויות"
# Extra judge samples on uncertain rows, whose contradicted claims are united (E2, D67).
JUDGE_SAMPLES_HEBREW = "דגימות שופט"
# The targeted second judge vote on uncertain rows (D20; records from before E2).
VOTES_DISAGREE_HEBREW = "הצבעות השופט לא תאמו"
VOTE_OUTCOMES_HEBREW = "סיווגי ההצבעות"
ANSWER_SCOPE_DERIVED_HEBREW = "היקף התשובה לפי טענות עודפות"
VOTE_DETAILS_HEBREW = "טענות שגויות לפי הצבעה"
# Personal questions (D44): the persona, what its profile decides, and how it reached the chatbot.
PERSONA_ID_HEBREW = "פרסונה"
PERSONA_VERDICT_HEBREW = "פסק דין לפרופיל"
PERSONA_DELIVERY_HEBREW = "אופן מסירת הפרופיל"
PERSONA_VERDICT_LABELS = {
    "applies": "הכלל חל",
    "does_not_apply": "הכלל לא חל",
    "clarify": "נדרשת הבהרה",
    "profile_lookup": "שליפה מהפרופיל",
    "unknown": "לא ידוע",
}
PERSONA_DELIVERY_LABELS = {
    "user_line": "שורת משתמש בפלטפורמה",
    "prompt_prefix": "פתיח בתחילת השאלה",
    "none": "ללא פרופיל (ביקורת)",
    "unrecorded": "לא תועד",
}
FALSE_CLAIM_VERDICT_HEBREW = {
    "contradicts": "הסתירה אושרה",
    "supports": "הטענה נתמכת (בוטלה)",
    "unrelated": "לא קשור (הוחזרה ללא ביסוס)",
    "quote_not_found": "הציטוט לא נמצא בראיות (הוחזרה ללא ביסוס)",
}
