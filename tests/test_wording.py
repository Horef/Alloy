"""Tests for wording: the domain words of prompts and checks come from config, and the defaults change nothing."""
import json
import sys
from pathlib import Path

import pytest

from chatbot_eval import cli
from chatbot_eval.commands import generate as generate_cmd
from chatbot_eval.stages import common as stages_common
from chatbot_eval.config import load_settings
from chatbot_eval.documents import Chunk
from chatbot_eval.generator import SilverSetGenerator
from chatbot_eval.graph import GraphBundle, GraphTopic, KnowledgeGraph
from chatbot_eval.graph_build import GraphBuilder, signals_fingerprint
from chatbot_eval.models import (
    BroadQuestionBatch, ChatbotResult, NodeSignalsBatch, Outcome, QuestionForm, SilverQuestion, VariationBatch,
)
from chatbot_eval.wording import DEFAULT_WORDING, Wording

sys.path.insert(0, str(Path(__file__).parent))
from test_evaluator import question as evaluator_question  # noqa: E402
from test_generator import _broad_corpus, _user_facing_set  # noqa: E402
from test_prompt_generator import FakeLLM as PromptLLM  # noqa: E402

CUSTOM = Wording(
    user_noun="clerk", broad_example_questions=("מה מגיע לי?",), population_examples="night staff, new hires",
    entity_hint="departments, forms", placeholder_answers=("אין תשובה כרגע",),
    persona_prefix="משתמש: {user_info} | {question}", assistant_name="בוט", audience="פקידים",
)


class Recorder:
    def __init__(self):
        self.prompts: list[str] = []

    def generate(self, prompt, schema, model, **kwargs):
        self.prompts.append(prompt)
        empty = {VariationBatch: VariationBatch(variations=[]), BroadQuestionBatch: BroadQuestionBatch(questions=[]),
                 NodeSignalsBatch: NodeSignalsBatch(signals=[])}
        return empty[schema]


def _settings(tmp_path, text=""):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return load_settings(path, require_api_key=False)


def test_an_empty_config_gives_the_default_wording_and_the_default_signals_fingerprint(tmp_path):
    settings = _settings(tmp_path)
    assert settings.wording == DEFAULT_WORDING
    # Pinned: the node-signal cache of every corpus extracted before the wording moved to config stays valid.
    # Update it only with an intended change of the extraction prompt (and say so in the commit).
    assert signals_fingerprint(DEFAULT_WORDING.entity_hint) == (
        "66ed95bdc4c1a3640096018e64d26bf5623f8b99895e6ad5cf63440cb2db995c"
    )
    assert signals_fingerprint(CUSTOM.entity_hint) != signals_fingerprint(DEFAULT_WORDING.entity_hint)


def test_wording_keys_are_read_typed_and_unknown_or_malformed_ones_fail(tmp_path):
    settings = _settings(tmp_path, '[wording]\nuser_noun = "clerk"\nplaceholder_answers = ["a", "b"]\n')
    assert settings.wording.user_noun == "clerk" and settings.wording.placeholder_answers == ("a", "b")
    assert settings.wording.entity_hint == DEFAULT_WORDING.entity_hint
    with pytest.raises(ValueError, match="wording.user_nonn"):
        _settings(tmp_path, '[wording]\nuser_nonn = "x"\n')
    with pytest.raises(ValueError, match="wording.placeholder_answers must be a list"):
        _settings(tmp_path, '[wording]\nplaceholder_answers = "a"\n')
    with pytest.raises(ValueError, match="wording.user_noun must not be empty"):
        _settings(tmp_path, '[wording]\nuser_noun = " "\n')
    with pytest.raises(ValueError, match="needs at least one question"):
        _settings(tmp_path, "[wording]\nbroad_example_questions = []\n")
    with pytest.raises(ValueError, match="must contain"):
        _settings(tmp_path, '[wording]\npersona_prefix = "only {question}"\n')
    with pytest.raises(ValueError, match="may use only"):
        _settings(tmp_path, '[wording]\npersona_prefix = "{user_info} {question} {other}"\n')


def test_the_variation_broad_and_extraction_prompts_use_the_configured_words():
    answerable, boundary = _user_facing_set()
    variations, broad, signals = Recorder(), Recorder(), Recorder()
    SilverSetGenerator(variations, "m").regenerate_variations(
        [answerable, boundary], variation_budget=2, ambiguous_variation_share=0.5, max_candidate_rounds=1,
        wording=CUSTOM,
    )
    chunks, bundle = _broad_corpus()
    SilverSetGenerator(broad, "m").generate_broad(chunks, bundle, corpus_questions=1, population_limit=2, wording=CUSTOM)
    GraphBuilder(signals, "m", wording=CUSTOM).extract_document_signals("a.md", [Chunk("a#1", "a.md", "d", "x")], 8)

    assert "a REAL clerk would type" in variations.prompts[0] and "soldier" not in variations.prompts[0]
    corpus_prompt = broad.prompts[0]
    assert '"מה מגיע לי?". Write such' in corpus_prompt and "a real clerk types" in corpus_prompt
    assert "(for example night staff, new hires)" in corpus_prompt and "soldier" not in corpus_prompt
    assert "— departments, forms — written" in signals.prompts[0] and "military" not in signals.prompts[0]


def test_the_default_wording_keeps_the_original_prompt_text():
    variations, broad, signals = Recorder(), Recorder(), Recorder()
    answerable, boundary = _user_facing_set()
    SilverSetGenerator(variations, "m").regenerate_variations(
        [answerable, boundary], variation_budget=2, ambiguous_variation_share=0.5, max_candidate_rounds=1,
    )
    chunks, bundle = _broad_corpus()
    SilverSetGenerator(broad, "m").generate_broad(chunks, bundle, corpus_questions=1, population_limit=2)
    GraphBuilder(signals, "m").extract_document_signals("a.md", [Chunk("a#1", "a.md", "d", "x")], 8)
    assert "Write what a REAL soldier would type into a chat box" in variations.prompts[0]
    assert 'e.g.\n"מה הזכויות שלי?" or "אני חייל בודד, מה מגיע לי?". Write such BROAD' in broad.prompts[0]
    assert "(for example lone soldiers, married soldiers, parents, combat soldiers, new immigrants,\nvolunteers, soldiers with dietary needs), up to 2," in broad.prompts[0]
    assert "— organizations, military units, roles,\n  ranks, forms, benefits, programs, allowances, places, systems, or named procedures — written" in signals.prompts[0]


def test_configured_placeholder_answers_are_a_chatbot_error_and_the_default_stays_the_default():
    from chatbot_eval.evaluator import Evaluator

    item = evaluator_question()
    custom = Evaluator(object(), object(), "judge", placeholder_answers=CUSTOM.placeholder_answers)
    assert custom.judge_results([(item, ChatbotResult(question_id=item.id, answer=" אין  תשובה כרגע "))])[0].outcome == Outcome.CHATBOT_ERROR
    default = Evaluator(object(), object(), "judge")
    assert default.judge_results([(item, ChatbotResult(question_id=item.id, answer=DEFAULT_WORDING.placeholder_answers[0]))])[0].outcome == Outcome.CHATBOT_ERROR


def test_the_persona_prefix_of_the_adapter_is_configured():
    from chatbot_eval.adapters import HttpChatbotAdapter

    persona = SilverQuestion(id="Q1", topic="t", question="שאלה?", expected_answer="a", persona_id="P1", user_info="גיל 30")
    adapter = HttpChatbotAdapter("https://chatbot.example/ask", persona_delivery="prompt_prefix", persona_prefix=CUSTOM.persona_prefix)
    assert adapter._request_body(persona) == {"question": "משתמש: גיל 30 | שאלה?"}
    default = HttpChatbotAdapter("https://chatbot.example/ask", persona_delivery="prompt_prefix")
    assert default._request_body(persona) == {"question": "פרטי המשתמש ששואל: גיל 30\n\nהשאלה: שאלה?"}


def test_generate_prompt_takes_name_and_audience_from_config_unless_given(tmp_path, monkeypatch):
    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "a.md").write_text("מידע על תנאי שירות והגשת בקשה", encoding="utf-8")
    seen = []

    class FakeGenerator:
        def __init__(self, *args, **kwargs):
            pass

        def generate(self, chunks, topics, *, assistant_name, audience, **kwargs):
            seen.append((assistant_name, audience))
            return __import__("chatbot_eval.prompt_generator", fromlist=["x"]).SystemPromptGenerator(
                PromptLLM(), "m",
            ).generate(chunks, topics, assistant_name="תומי", audience=audience)

    bundle = GraphBundle(KnowledgeGraph([], []), [GraphTopic("תנאי שירות", "d", 3, ["a.md#chunk-1"])])
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: object())
    monkeypatch.setattr(generate_cmd, "build_graph_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(generate_cmd, "SystemPromptGenerator", FakeGenerator)
    config = tmp_path / "config.toml"
    config.write_text('[wording]\nassistant_name = "בוט"\naudience = "פקידים"\n', encoding="utf-8")
    base = ["--config", str(config), "generate-prompt", "--documents", str(documents)]

    assert cli.main([*base, "--output", str(tmp_path / "one")]) == 0
    assert cli.main([*base, "--output", str(tmp_path / "two"), "--assistant-name", "תומי", "--audience", "עובדים"]) == 0
    assert seen == [("בוט", "פקידים"), ("תומי", "עובדים")]
    manifest = json.loads((tmp_path / "one" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["parameters"]["assistant_name"] == "בוט"



def test_generate_prompt_calls_the_prompt_model_and_records_it(tmp_path, monkeypatch):
    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "a.md").write_text("מידע על תנאי שירות והגשת בקשה", encoding="utf-8")
    models = []

    class FakeGenerator:
        def __init__(self, llm, model, **kwargs):
            models.append(model)

        def generate(self, chunks, topics, *, assistant_name, audience, **kwargs):
            return __import__("chatbot_eval.prompt_generator", fromlist=["x"]).SystemPromptGenerator(
                PromptLLM(), "m",
            ).generate(chunks, topics, assistant_name="תומי", audience=audience)

    bundle = GraphBundle(KnowledgeGraph([], []), [GraphTopic("תנאי שירות", "d", 3, ["a.md#chunk-1"])])
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: object())
    monkeypatch.setattr(generate_cmd, "build_graph_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(generate_cmd, "SystemPromptGenerator", FakeGenerator)
    config = tmp_path / "config.toml"
    config.write_text('[wording]\nassistant_name = "תומי"\n[gemini]\nprompt_model = "m-strong"\nprompt_thinking_level = "high"\n',
                      encoding="utf-8")
    assert cli.main(["--config", str(config), "generate-prompt", "--documents", str(documents), "--output", str(tmp_path / "p")]) == 0
    assert models == ["m-strong#thinking=high"]
    manifest = json.loads((tmp_path / "p" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["prompt_model"] == "m-strong#thinking=high"

def test_only_a_non_default_placeholder_list_enters_the_evaluation_contract(tmp_path):
    from chatbot_eval.stages.evaluate import persona_contract as _persona_contract, wording_contract as _wording_contract

    assert _wording_contract(_settings(tmp_path)) == {}
    changed = _settings(tmp_path, '[wording]\nplaceholder_answers = ["אין תשובה"]\n')
    assert set(_wording_contract(changed)) == {"placeholder_answers_sha256"}
    persona = SilverQuestion(id="Q1", topic="t", question="q", expected_answer="a", persona_id="P1", user_info="x")
    assert _persona_contract([persona], "prompt_prefix", None, "{user_info} {question}") != _persona_contract(
        [persona], "prompt_prefix", None, DEFAULT_WORDING.persona_prefix,
    )


def test_condition_templates_take_only_their_placeholders_and_can_be_replaced(tmp_path):
    """D104: the words of a "does not apply" reason are config; a misspelt placeholder fails at load, not mid-run."""
    with pytest.raises(ValueError, match=r"wording.cond_lt may use only"):
        _settings(tmp_path, '[wording]\ncond_lt = "{label} below {amount}"\n')
    with pytest.raises(ValueError, match=r"wording.flag_yes may use only"):
        _settings(tmp_path, '[wording]\nflag_yes = "yes, {value}"\n')
    with pytest.raises(ValueError, match=r"wording.own_value_reason must not be empty"):
        _settings(tmp_path, '[wording]\nown_value_reason = " "\n')
    settings = _settings(tmp_path, '[wording]\ncond_lt = "{label} below {value}"\nlist_joiner = "or"\n')
    assert settings.wording.condition("lt", "age", ["12"]) == "age below 12"
    assert settings.wording.condition("in", "kind", ["a", "b", "c"]) == "kind: a, b or c"
    assert settings.wording.condition("lt", "joined", ["2004-01-01"], date=True) == "joined לפני 2004-01-01"  # the date template is separate
    assert settings.wording.condition("not_in", "kind", ["a", "b"]) == "kind: כל ערך מלבד a or b"  # one colon, never "kind: ...: ..." (D111)
    with pytest.raises(ValueError, match=r"wording.date_format must be a strftime format"):
        _settings(tmp_path, '[wording]\ndate_format = "DD.MM.YYYY"\n')


def test_a_hebrew_prefix_is_joined_to_the_hebrew_word_after_it_and_keeps_its_hyphen_before_a_number():
    """D114. Round 10: "מ-התאריך שבו נשאלת השאלה ואילך" in 4 answers; a number or a Latin word keeps the hyphen."""
    from chatbot_eval.wording import join_prefixes
    assert DEFAULT_WORDING.condition("gte", "תוקף התעודה", [DEFAULT_WORDING.as_of_text], date=True) == "תוקף התעודה מהתאריך שבו נשאלת השאלה ואילך"
    assert DEFAULT_WORDING.condition("lt", "ותק", ["12 חודשים"]) == "ותק פחות מ-12 חודשים"
    assert DEFAULT_WORDING.condition("gte", "תאריך", ["01.01.2004"], date=True) == "תאריך מ-01.01.2004 ואילך"
    assert join_prefixes("ל-קבע, מ-קבע, ב-A1, ו-12, כל-אחד") == "לקבע, מקבע, ב-A1, ו-12, כל-אחד"
    assert join_prefixes("ב-התאריך") == "ב-התאריך", "an article after ב, כ, ל merges with it; a root ה looks the same, so the hyphen stays"
    assert join_prefixes("אי-ודאות, סמי-נגד") == "אי-ודאות, סמי-נגד", "a hyphen inside a compound is not a prefix"
