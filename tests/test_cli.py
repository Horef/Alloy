"""End-to-end tests of cli commands with fake models: options, manifests, resume, merge and plans."""
import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

from chatbot_eval import cli
from chatbot_eval.commands import common, evaluate as evaluate_cmd, generate as generate_cmd
from chatbot_eval.stages import common as stages_common, evaluate as evaluate_stage, generate as generate_stage
from chatbot_eval.artifacts import RunManifest
from chatbot_eval.config import load_settings
from chatbot_eval.documents import Chunk
from chatbot_eval.models import ChatbotResult, EvaluationInsights, EvaluationRecord, Outcome, SilverQuestion


def test_theme_graph_build_tags_themes_without_reextracting_and_reuses_cache(tmp_path):
    import re

    from chatbot_eval.cache import CorpusAnalysisCache
    from chatbot_eval.documents import Chunk
    from chatbot_eval.models import (
        GraphTopicLabel, GraphTopicLabelBatch, NodeSignals, NodeSignalsBatch,
        ThemeAssignment, ThemeAssignmentBatch, ThemeVocabulary,
    )

    calls: list[str] = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            calls.append(schema.__name__)
            ids = re.findall(r"\[chunk_id: (.*?)\]", prompt)
            if schema is NodeSignalsBatch:
                return NodeSignalsBatch(signals=[NodeSignals(chunk_id=i, entities=["e"], summary=f"s {i}") for i in ids])
            if schema is ThemeVocabulary:
                return ThemeVocabulary(themes=[GraphTopicLabel(name="שכר", description="d")])
            if schema is ThemeAssignmentBatch:
                return ThemeAssignmentBatch(assignments=[ThemeAssignment(chunk_id=i, theme="שכר") for i in ids])
            if schema is GraphTopicLabelBatch:
                return GraphTopicLabelBatch(labels=[GraphTopicLabel(name="שכר", description="d")])
            raise AssertionError(schema)

    config = tmp_path / "config.toml"
    config.write_text('[generation]\ntopic_mode = "theme"\n', encoding="utf-8")
    settings = load_settings(config, require_api_key=False)
    chunks = [Chunk("a#1", "a.md", "d", "alpha"), Chunk("b#1", "b.md", "d", "beta")]

    bundle = stages_common.build_graph_bundle(chunks, CorpusAnalysisCache(tmp_path / "cache"), settings, FakeLLM(), False)
    assert {node.theme for node in bundle.graph.nodes} == {"שכר"}
    assert calls.count("NodeSignalsBatch") == 2 and calls.count("ThemeAssignmentBatch") == 2

    calls.clear()
    stages_common.build_graph_bundle(chunks, CorpusAnalysisCache(tmp_path / "cache"), settings, FakeLLM(), False)
    assert calls == []
    assert bundle.theme_vocabulary == [{"name": "שכר", "description": "d"}]

    # With the vocabulary pinned (as a plan does), editing one document re-extracts and re-tags only
    # that document, and no new vocabulary is derived.
    calls.clear()
    edited = [chunks[0], Chunk("b#1", "b.md", "d", "beta, edited")]
    pinned = ThemeVocabulary.model_validate({"themes": bundle.theme_vocabulary})
    rebuilt = stages_common.build_graph_bundle(
        edited, CorpusAnalysisCache(tmp_path / "cache"), settings, FakeLLM(), False, theme_vocabulary=pinned,
    )
    assert "ThemeVocabulary" not in calls
    assert calls.count("NodeSignalsBatch") == 1 and calls.count("ThemeAssignmentBatch") == 1
    assert rebuilt.theme_vocabulary == bundle.theme_vocabulary


def test_optional_insights_returns_written_artifact(tmp_path, monkeypatch):
    expected = EvaluationInsights(
        executive_summary="סיכום", strengths=[], issues=[], methodology_note="שיטה",
    )
    monkeypatch.setattr(evaluate_stage, "generate_insights", lambda records, llm, model, **kwargs: expected)

    class Cache:
        def load_insights(self, records, **kwargs):
            return kwargs["discover"]()

    settings = SimpleNamespace(gemini_transport="direct", insights_max_prompt_chars=80_000)
    insights, path, status = evaluate_stage.optional_insights(
        tmp_path, True, [], object(), "model", cache=Cache(), settings=settings,
    )
    assert status["status"] == "generated"

    assert insights == expected
    assert path == tmp_path / "evaluation_insights.json"
    assert path.exists()


def test_every_subcommand_has_exactly_one_registered_command():
    from chatbot_eval.commands import COMMANDS

    subparsers = next(action for action in cli.build_parser()._actions if action.dest == "command")
    assert set(COMMANDS) == set(subparsers.choices)
    assert {name for name, command in COMMANDS.items() if not command.needs_settings} == {"profile-check", "personas"}
    # convert-pdf decides from its --backend and the config, so it is checked by its own tests
    offline = {name for name in COMMANDS if name != "convert-pdf" and not COMMANDS[name].requires_api_key(None)}
    assert offline == {"report", "review-export", "review-merge", "calibration-export", "calibration-merge"}


def test_graph_topics_are_projected_to_topic_candidates_for_prompt_generation():
    from chatbot_eval.graph import GraphBundle, GraphTopic, KnowledgeGraph

    bundle = GraphBundle(KnowledgeGraph([], []), [GraphTopic("שכר", "d", 3, ["a#1", "a#2"])])
    [candidate] = generate_stage.graph_topics_as_candidates(bundle)
    assert (candidate.name, candidate.importance, candidate.source_ids) == ("שכר", 3, ["a#1", "a#2"])


def test_generation_cache_flags_are_explicit_and_mutually_exclusive():
    parser = cli.build_parser()
    args = parser.parse_args(["generate", "--documents", "docs", "--refresh-cache"])

    assert args.refresh_cache is True
    assert args.no_cache is False

    try:
        parser.parse_args(["generate", "--documents", "docs", "--refresh-cache", "--no-cache"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("mutually exclusive cache flags should be rejected")


def test_report_manifest_uses_report_specific_filename(tmp_path):
    settings_path = tmp_path / "config.toml"
    settings_path.write_text("", encoding="utf-8")
    settings = load_settings(settings_path, require_api_key=False)

    with RunManifest(tmp_path / "report", command="report", settings=settings, inputs=[], parameters={}):
        pass

    assert (tmp_path / "report" / "report_manifest.json").exists()
    assert not (tmp_path / "report" / "run_manifest.json").exists()


def test_live_parser_exposes_deployment_identity():
    args = cli.build_parser().parse_args([
        "evaluate", "--questions", "questions.json", "--chatbot-url", "https://chatbot.test",
        "--deployment-id", "blue-2026-09",
    ])

    assert args.deployment_id == "blue-2026-09"


def test_evaluate_file_maps_columns_with_one_repeatable_option():
    from chatbot_eval.results_io import ResultColumns

    args = cli.build_parser().parse_args([
        "evaluate-file", "--results", "results.jsonl",
        "--column", "expected_behavior=mode", "--column", "question-form=shape",
        "--column", "parent_question_id=parent", "--column", "reference_sources=gold_docs",
    ])
    columns = ResultColumns.from_mappings(args.column)

    assert columns.expected_behavior == "mode" and columns.question_form == "shape"
    assert columns.parent_question_id == "parent" and columns.reference_sources == "gold_docs"
    assert columns.question is None
    assert ResultColumns.from_mappings([]) == ResultColumns()


def test_column_mappings_name_every_problem():
    from chatbot_eval.results_io import ResultColumns

    with pytest.raises(ValueError) as caught:
        ResultColumns.from_mappings(["nonsense=x", "question", "answer=a", "answer=b", "topic= "])
    message = str(caught.value)
    for part in ("unknown field 'nonsense'", "'question' is not FIELD=HEADER", "answer is given twice", "'topic= ' is not FIELD=HEADER"):
        assert part in message


def test_the_old_column_options_fail_with_the_replacement(capsys):
    for old in (["--question-column", "q"], ["--expected-behavior-column=mode"]):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["evaluate-file", "--results", "r.jsonl", *old])
        error = capsys.readouterr().err
        field = old[0].split("=")[0][2:-len("-column")].replace("-", "_")
        assert f"was replaced by --column {field}=HEADER" in error
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["evaluate-file", "--results", "r.jsonl", "--nonsense", "x"])
    assert "unrecognized arguments: --nonsense x" in capsys.readouterr().err


def test_shared_option_groups_are_the_same_on_every_command_that_has_them():
    import argparse

    commands = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction)).choices
    groups = {
        "cache": ["--cache-dir", "--refresh-cache", "--no-cache", "--keep-stale-cache"],
        "concurrency": ["--max-concurrency"],
        "resume": ["--resume", "--checkpoint"],
        "comparison": ["--compare-with", "--soft-compare", "--hide-correct-answer-metrics"],
    }
    having = {name: [] for name in groups}
    for command, parser in commands.items():
        flags = {option for action in parser._actions for option in action.option_strings}
        for name, options in groups.items():
            if flags & set(options):
                assert set(options) <= flags, f"{command} has only part of the {name} options"
                having[name].append(command)
    assert len(having["cache"]) == 11 and set(having["resume"]) == {"generate", "evaluate", "evaluate-file"}
    assert set(having["comparison"]) == {"evaluate", "evaluate-file", "report"}
    for action in commands["evaluate"]._actions:
        if "--max-concurrency" in action.option_strings:
            assert "evaluation.max_concurrency" in action.help  # not the stale "default is config value 1"


def test_evaluate_commands_accept_judge_samples_override():
    parser = cli.build_parser()
    assert parser.parse_args(["evaluate-file", "--results", "r.jsonl"]).judge_samples is None
    assert parser.parse_args(["evaluate-file", "--results", "r.jsonl", "--judge-samples", "3"]).judge_samples == 3
    assert parser.parse_args(["evaluate", "--questions", "q.jsonl", "--chatbot-url", "http://x", "--judge-samples", "1"]).judge_samples == 1
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate-file", "--results", "r.jsonl", "--second-vote", "harsher"])
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate-file", "--results", "r.jsonl", "--judge-samples", "many"])


def test_persona_delivery_options_have_no_default_and_a_personal_set_needs_one():
    from chatbot_eval.models import SilverQuestion

    parser = cli.build_parser()
    live = parser.parse_args(["evaluate", "--questions", "q.jsonl", "--chatbot-url", "http://x"])
    assert live.persona_delivery is None and live.user_line_field is None
    live = parser.parse_args([
        "evaluate", "--questions", "q.jsonl", "--chatbot-url", "http://x",
        "--persona-delivery", "user_line", "--user-line-field", "userInfo",
    ])
    assert (live.persona_delivery, live.user_line_field) == ("user_line", "userInfo")
    saved = parser.parse_args(["evaluate-file", "--results", "r.jsonl", "--persona-delivery", "none"])
    assert saved.persona_delivery == "none"
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate-file", "--results", "r.jsonl", "--persona-delivery", "telepathy"])

    plain = SilverQuestion(id="Q1", topic="t", question="ש", expected_answer="א")
    personal = plain.model_copy(update={"id": "Q2", "persona_id": "P1"})
    evaluate_stage.check_persona_delivery([plain], None, None)
    evaluate_stage.check_persona_delivery([plain, personal], "none", None)
    evaluate_stage.check_persona_delivery([plain, personal], "user_line", "userInfo")
    with pytest.raises(ValueError, match="--persona-delivery"):
        evaluate_stage.check_persona_delivery([plain, personal], None, None)
    with pytest.raises(ValueError, match="--user-line-field"):
        evaluate_stage.check_persona_delivery([plain, personal], "user_line", None)
    with pytest.raises(ValueError, match="--user-line-field"):
        evaluate_stage.check_persona_delivery([plain], "prompt_prefix", "userInfo")


def test_report_passes_evaluation_contracts_to_comparison(tmp_path, monkeypatch):
    settings_path = tmp_path / "config.toml"
    settings_path.write_text("", encoding="utf-8")
    record = EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="Q1", answer="a"), outcome=Outcome.CORRECT_ANSWER,
    )
    current = tmp_path / "current"
    previous = tmp_path / "previous"
    for directory, contract in ((current, {"judge": "new"}), (previous, {"judge": "old"})):
        directory.mkdir()
        (directory / "evaluation_details.jsonl").write_text(record.model_dump_json() + "\n", encoding="utf-8")
        (directory / "run_manifest.json").write_text(
            json.dumps({"evaluation_contract": contract}), encoding="utf-8",
        )
    captured = {}

    def fake_write_report(records, output, insights, **kwargs):
        captured.update(kwargs)
        output.mkdir(parents=True, exist_ok=True)
        summary, report = output / "evaluation_summary.json", output / "evaluation_report.html"
        summary.write_text("{}", encoding="utf-8")
        report.write_text("report", encoding="utf-8")
        return summary, report

    monkeypatch.setattr(evaluate_cmd, "write_report", fake_write_report)
    assert cli.main([
        "--config", str(settings_path), "report", "--results", str(current),
        "--compare-with", str(previous), "--output", str(tmp_path / "report"),
    ]) == 0

    assert captured["current_contract"] == {"judge": "new"}
    assert captured["previous_contract"] == {"judge": "old"}


def test_cache_directory_cannot_be_inside_documents(tmp_path):
    documents = tmp_path / "docs"
    documents.mkdir()
    args = Namespace(
        cache_dir=documents / "cache", config=tmp_path / "config.toml", documents=documents,
        no_cache=False, refresh_cache=False,
    )
    settings = SimpleNamespace(cache_directory="unused", cache_enabled=True)

    with pytest.raises(ValueError, match="outside --documents"):
        stages_common.make_analysis_cache(args, settings)


def test_resume_can_retry_only_checkpointed_errors(tmp_path):
    question = SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a")
    items = [(question, ChatbotResult(question_id="Q1", answer=""))]

    class Evaluator:
        def __init__(self, outcome, answer=""):
            self.outcome = outcome
            self.answer = answer
            self.evaluate_calls = 0
            self.judge_calls = 0

        def evaluate(self, questions, on_record):
            self.evaluate_calls += 1
            record = EvaluationRecord(
                question=questions[0], result=ChatbotResult(question_id="Q1", answer=self.answer),
                outcome=self.outcome,
            )
            on_record(record)
            return [record]

        def judge_results(self, pairs, on_record):
            self.judge_calls += 1
            question, result = pairs[0]
            assert result.answer == "captured chatbot answer"
            record = EvaluationRecord(
                question=question, result=result, outcome=self.outcome,
            )
            on_record(record)
            return [record]

    args = Namespace(
        checkpoint=None, output=tmp_path, resume=False, retry_errors=False,
    )
    evaluate_stage.checkpointed_evaluation(
        args, items, Evaluator(Outcome.JUDGE_ERROR, "captured chatbot answer"),
        premade=False, contract={"judge": "v1"},
    )
    args.resume = True
    args.retry_errors = True
    retry = Evaluator(Outcome.CORRECT_ANSWER)
    records, resumed, _ = evaluate_stage.checkpointed_evaluation(
        args, items, retry, premade=False, contract={"judge": "v1"},
    )

    assert records[0].outcome == Outcome.CORRECT_ANSWER
    assert records[0].result.answer == "captured chatbot answer"
    assert retry.evaluate_calls == 0
    assert retry.judge_calls == 1
    assert resumed == 0


def test_retry_errors_requires_resume():
    with pytest.raises(ValueError, match="requires --resume"):
        cli.main(["evaluate-file", "--results", "missing.csv", "--retry-errors"])


def test_generation_resume_rejects_cache_refresh():
    with pytest.raises(ValueError, match="cannot be combined"):
        cli.main([
            "generate", "--documents", "docs", "--resume", "--refresh-cache",
        ])


def test_generate_persists_diagnostics_and_inventories_them_in_manifest(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "source.txt").write_text("source", encoding="utf-8")
    output = tmp_path / "output"
    expected = {
        "planned_total": 1,
        "accepted_total": 0,
        "rejected": {"quote_not_verbatim": 1},
        "unallocated": 1,
        "boundary_evidence_scope": "cluster_excerpts",
    }

    from chatbot_eval.graph import GraphBundle, KnowledgeGraph

    class Cache:
        enabled = True
        refresh = False

        def load_chunks(self, *args, **kwargs):
            return [], "chunk-key"

        def summary(self):
            return {"hits": 0, "misses": 0}

    class Generator:
        def __init__(self, *args, **kwargs):
            self.last_generation_diagnostics = {}

        def generate(self, chunks, options, *, bundle):
            self.last_generation_diagnostics = expected
            return [], bundle.topics

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: object())
    monkeypatch.setattr(generate_stage, "make_analysis_cache", lambda *args, **kwargs: Cache())
    monkeypatch.setattr(generate_stage, "build_graph_bundle", lambda *args, **kwargs: GraphBundle(KnowledgeGraph([], []), []))
    monkeypatch.setattr(generate_stage, "SilverSetGenerator", Generator)

    assert cli.main([
        "--config", str(config), "generate", "--documents", str(documents),
        "--output", str(output), "--max-questions", "1",
    ]) == 0

    diagnostics_path = output / "generation_diagnostics.json"
    assert json.loads(diagnostics_path.read_text(encoding="utf-8")) == expected
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["generation_diagnostics"] == expected
    assert str(diagnostics_path.resolve()) in {
        item["path"] for item in manifest["results"]["outputs"]
    }


def test_revary_regenerates_only_variations(tmp_path, monkeypatch):
    import json
    from chatbot_eval.io import write_questions
    from chatbot_eval.models import GeneratedVariation, QuestionForm, VariationBatch

    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")

    canonical = SilverQuestion(id="Q1", topic="t", question="שאלה קנונית", expected_answer="תשובה",
                               reference_claims=["תשובה"])
    old_variant = SilverQuestion(id="V1", topic="t", question="ניסוח ישן", expected_answer="תשובה",
                                 question_form=QuestionForm.NATURAL_USER, parent_question_id="Q1")
    questions_dir = tmp_path / "in"
    csv_path, jsonl_path = write_questions([canonical, old_variant], questions_dir)
    output = tmp_path / "out"

    class VarLLM:
        def generate(self, prompt, schema, model, **kwargs):
            return VariationBatch(variations=[
                GeneratedVariation(source_question_id="Q1", question="ניסוח חדש",
                                   question_form="natural_user", rationale="r", kept_claim_ids=[1]),
            ])

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: VarLLM())

    assert cli.main([
        "--config", str(config), "revary", "--questions", str(jsonl_path),
        "--output", str(output), "--variation-count", "1",
    ]) == 0

    merged = [json.loads(line) for line in (output / "silver_questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    questions_text = {q["question"] for q in merged}
    assert "שאלה קנונית" in questions_text       # canonical kept
    assert "ניסוח ישן" not in questions_text       # old variant dropped
    assert "ניסוח חדש" in questions_text           # fresh variant added
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["revary_diagnostics"]["new_variants"] == 1


def test_generate_merge_into_appends_to_existing_set(tmp_path, monkeypatch):
    import json
    from chatbot_eval.graph import GraphBundle, KnowledgeGraph
    from chatbot_eval.io import write_questions

    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "source.txt").write_text("source", encoding="utf-8")
    output = tmp_path / "output"

    # Existing reviewed set to merge into.
    existing = [
        SilverQuestion(id="Q-old1", topic="t", question="שאלה קיימת אחת", expected_answer="א",
                       reference_claims=["א"]),
        SilverQuestion(id="Q-old2", topic="t", question="שאלה קיימת שתיים", expected_answer="ב",
                       reference_claims=["ב"]),
    ]
    _, merge_target = write_questions(existing, tmp_path / "existing")

    generated = [
        SilverQuestion(id="Q-new", topic="שכר", question="שאלה חדשה על שכר", expected_answer="ג",
                       reference_claims=["ג"]),
    ]

    class Cache:
        enabled = True
        refresh = False
        def load_chunks(self, *a, **k):
            return [], "chunk-key"
        def summary(self):
            return {}

    class Generator:
        def __init__(self, *a, **k):
            self.last_generation_diagnostics = {}
        def generate(self, chunks, options, *, bundle):
            self.last_generation_diagnostics = {"accepted_total": 1}
            return list(generated), bundle.topics

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *a, **k: object())
    monkeypatch.setattr(generate_stage, "make_analysis_cache", lambda *a, **k: Cache())
    monkeypatch.setattr(generate_stage, "build_graph_bundle", lambda *a, **k: GraphBundle(KnowledgeGraph([], []), []))
    monkeypatch.setattr(generate_stage, "SilverSetGenerator", Generator)

    assert cli.main([
        "--config", str(config), "generate", "--documents", str(documents),
        "--output", str(output), "--max-questions", "1", "--merge-into", str(merge_target),
    ]) == 0

    merged = [json.loads(l) for l in (output / "silver_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    questions_text = {q["question"] for q in merged}
    assert "שאלה קיימת אחת" in questions_text and "שאלה קיימת שתיים" in questions_text  # existing kept
    assert "שאלה חדשה על שכר" in questions_text                                          # new appended
    assert len(merged) == 3
    diag = json.loads((output / "generation_diagnostics.json").read_text(encoding="utf-8"))
    assert diag["merge"]["new_added"] == 1 and diag["merge"]["existing_kept"] == 2


def _incremental_setup(tmp_path, monkeypatch, old_chunks, new_chunks):
    """A reviewed set built from ``old_chunks``, then a corpus that now holds ``new_chunks``."""
    from chatbot_eval.graph import GraphBundle, KnowledgeGraph
    from chatbot_eval.incremental import write_chunk_fingerprints
    from chatbot_eval.io import write_questions
    from chatbot_eval.models import EvidenceQuote, SourceRef

    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    documents = tmp_path / "documents"
    documents.mkdir()
    existing = [
        SilverQuestion(
            id="Q-edited", topic="t", question="שאלה על כלל שנערך", expected_answer="א", reference_claims=["א"],
            review_status="approved", sources=[SourceRef(source_id="a#chunk-1", file="a.md", location="d", excerpt="x")],
            supporting_quotes=[EvidenceQuote(source_id="a#chunk-1", quote="הכלל הישן חל על כולם")],
        ),
        SilverQuestion(
            id="Q-same", topic="t", question="שאלה על כלל שלא השתנה", expected_answer="ב", reference_claims=["ב"],
            review_status="approved", sources=[SourceRef(source_id="a#chunk-2", file="a.md", location="d", excerpt="x")],
            supporting_quotes=[EvidenceQuote(source_id="a#chunk-2", quote="המדיניות חלה מחר")],
        ),
    ]
    _, merge_target = write_questions(existing, tmp_path / "existing")
    write_chunk_fingerprints(old_chunks, tmp_path / "existing")
    seen = {}

    class Cache:
        enabled, refresh = True, False
        def load_chunks(self, *a, **k):
            return new_chunks, "chunk-key"
        def summary(self):
            return {}

    class Generator:
        def __init__(self, *a, **k):
            self.last_generation_diagnostics = {}
        def generate(self, chunks, options, *, bundle):
            seen["focus"] = options.focus_chunk_ids
            return [], bundle.topics

    def must_not_build(*a, **k):
        raise AssertionError("no new chunks, so no graph and no generation")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *a, **k: object())
    monkeypatch.setattr(generate_stage, "make_analysis_cache", lambda *a, **k: Cache())
    monkeypatch.setattr(generate_stage, "build_graph_bundle", lambda *a, **k: GraphBundle(KnowledgeGraph([], []), []))
    monkeypatch.setattr(generate_stage, "SilverSetGenerator", Generator)
    argv = [
        "--config", str(config), "generate", "--documents", str(documents), "--output", str(tmp_path / "out"),
        "--max-questions", "2", "--merge-into", str(merge_target), "--incremental",
    ]
    return argv, seen, must_not_build


def _read_out(tmp_path):
    import json
    lines = (tmp_path / "out" / "silver_questions.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, filter(None, lines))}


def test_generate_incremental_marks_stale_questions_and_focuses_on_new_chunks(tmp_path, monkeypatch):
    old = [Chunk("a#chunk-1", "a.md", "d", "הכלל הישן חל על כולם"), Chunk("a#chunk-2", "a.md", "d", "המדיניות חלה מחר על כולם")]
    new = [Chunk("a#chunk-1", "a.md", "d", "הכלל החדש חל על חלק מהעובדים"), old[1]]
    argv, seen, _ = _incremental_setup(tmp_path, monkeypatch, old, new)

    assert cli.main(argv) == 0

    assert seen["focus"] == ("a#chunk-1",)
    rows = _read_out(tmp_path)
    assert rows["Q-edited"]["review_status"] == "needs_reground" and "incremental:" in rows["Q-edited"]["reviewer_notes"]
    assert rows["Q-same"]["review_status"] == "approved"
    assert (tmp_path / "out" / "chunk_fingerprints.json").is_file()


def test_generate_incremental_without_new_chunks_only_marks_and_skips_generation(tmp_path, monkeypatch):
    old = [Chunk("a#chunk-1", "a.md", "d", "הכלל הישן חל על כולם"), Chunk("a#chunk-2", "a.md", "d", "המדיניות חלה מחר על כולם")]
    # The only change is that the first paragraph disappeared: nothing is new, one question is stale.
    new = [Chunk("a#chunk-1", "a.md", "d", "המדיניות חלה מחר על כולם")]
    argv, seen, must_not_build = _incremental_setup(tmp_path, monkeypatch, old, new)
    monkeypatch.setattr(generate_stage, "build_graph_bundle", must_not_build)

    assert cli.main(argv) == 0

    assert seen == {}
    rows = _read_out(tmp_path)
    assert rows["Q-edited"]["review_status"] == "needs_reground" and rows["Q-same"]["review_status"] == "approved"


def test_generate_incremental_needs_merge_into_and_fingerprints(tmp_path, monkeypatch):
    import pytest

    argv, _, _ = _incremental_setup(tmp_path, monkeypatch, [], [])
    with pytest.raises(ValueError, match="needs --merge-into"):
        cli.main([a for a in argv if a not in {"--merge-into", argv[argv.index("--merge-into") + 1]}])
    (tmp_path / "existing" / "chunk_fingerprints.json").unlink()
    with pytest.raises(ValueError, match="Regenerate once without --incremental"):
        cli.main(argv)


def test_generate_rejects_plan_with_topic_before_building_the_graph(tmp_path, monkeypatch):
    import pytest

    config = tmp_path / "config.toml"
    config.write_text("[gemini]\n", encoding="utf-8")
    documents = tmp_path / "docs"
    documents.mkdir()

    def must_not_build(*args, **kwargs):
        raise AssertionError("the graph must not be built for an invalid argument combination")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: object())
    monkeypatch.setattr(generate_stage, "build_graph_bundle", must_not_build)
    with pytest.raises(ValueError, match="do not combine them with --topic"):
        cli.main([
            "--config", str(config), "generate", "--documents", str(documents),
            "--output", str(tmp_path / "out"), "--auto-plan", "--topic", "שכר",
        ])


def test_generate_with_plan_reuses_the_plans_theme_vocabulary(tmp_path, monkeypatch):
    from chatbot_eval.graph import GraphBundle, KnowledgeGraph
    from chatbot_eval.planning import PlanningParameters, build_plan

    config = tmp_path / "config.toml"
    config.write_text("[gemini]\n", encoding="utf-8")
    documents = tmp_path / "docs"
    documents.mkdir()
    vocabulary = [{"name": "שכר", "description": "תשלומים"}]
    plan = build_plan(
        [], [], PlanningParameters(),
        graph={"used": {"max_cluster_size": 40, "max_graph_topics": 40, "max_cluster_nodes": 12}},
        theme_vocabulary=vocabulary,
    )
    plan_path = tmp_path / "generation_plan.json"
    plan_path.write_text(plan.model_dump_json(), encoding="utf-8")
    received = {}

    class Cache:
        enabled, refresh = True, False

        def load_chunks(self, *args, **kwargs):
            return [], "chunk-key"

        def summary(self):
            return {}

    class Generator:
        def __init__(self, *args, **kwargs):
            self.last_generation_diagnostics = {}

        def generate(self, chunks, options, *, bundle):
            return [], bundle.topics

    def build(*args, theme_vocabulary=None, **kwargs):
        received["themes"] = theme_vocabulary
        return GraphBundle(KnowledgeGraph([], []), [])

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: object())
    monkeypatch.setattr(generate_stage, "make_analysis_cache", lambda *args, **kwargs: Cache())
    monkeypatch.setattr(generate_stage, "build_graph_bundle", build)
    monkeypatch.setattr(generate_stage, "SilverSetGenerator", Generator)
    assert cli.main([
        "--config", str(config), "generate", "--documents", str(documents),
        "--output", str(tmp_path / "out"), "--plan", str(plan_path),
    ]) == 0
    assert [theme.model_dump() for theme in received["themes"].themes] == vocabulary


def test_evaluation_contract_and_manifest_carry_the_verify_model(tmp_path):
    from chatbot_eval.models import JudgeScores

    config = tmp_path / "config.toml"
    config.write_text('[gemini]\nverify_model = "m-strong"\nverify_thinking_level = "high"\n', encoding="utf-8")
    settings = load_settings(config, require_api_key=False)
    assert evaluate_stage.judge_evidence_contract(settings, None)["verify_model"] == "m-strong#thinking=high"
    # The levels of the other roles are part of what the Evaluator and generators are called with.
    assert settings.judge_target == "gemini-4-hydrogen#thinking=low"

    from dataclasses import replace

    unused = replace(settings, judge_verify_false_claims=False, judge_samples=1)
    assert evaluate_stage.judge_evidence_contract(unused, None)["verify_model"] == ""

    base = dict(
        claim_assessments=[], required_points_total=0, answer_points_addressed=0, answer_points_correct=0,
        answer_false_claims=0, answer_unsupported_claims=0, answer_extraneous_claims=0, retrieval_points_found=0,
        retrieved_chunks_total=0, retrieved_chunks_relevant=0, retrieved_chunks_contradictory=0, answer_scope="exact",
        incorrect_type="not_applicable", response_is_abstention=False, explanation="", missing_or_wrong="",
        retrieval_explanation="",
    )
    records = [
        EvaluationRecord(
            question=SilverQuestion(id=f"Q{i}", topic="t", question="q", expected_answer="a"),
            result=ChatbotResult(question_id=f"Q{i}", answer="x"), outcome=Outcome.CORRECT_ANSWER,
            scores=JudgeScores(**base, verification_model=v, judge_samples=samples, sample_calls=samples - 1, sample_errors=errors),
        )
        for i, (v, samples, errors) in enumerate([("m-strong#thinking=high", 2, []), ("", 1, []), ("m-strong#thinking=high", 3, ["504"])])
    ]
    totals = evaluate_stage.judge_sample_totals(records)
    assert totals["verification_models"] == ["m-strong#thinking=high"]
    assert totals["judge_mode"] == ["claim_union"]
    assert (totals["judge_sample_rows"], totals["judge_sample_calls"], totals["judge_sample_errors"]) == (2, 3, 1)
    # A record from before E2 (no judge_samples) is the old mode; the contract names the sample setting.
    old = EvaluationRecord(
        question=SilverQuestion(id="Q9", topic="t", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="Q9", answer="x"), outcome=Outcome.CORRECT_ANSWER, scores=JudgeScores(**base),
    )
    assert evaluate_stage.judge_sample_totals([old])["judge_mode"] == ["second_vote"]
    assert evaluate_stage.judge_sample_totals(records + [old])["judge_mode"] == ["claim_union", "second_vote"]
    contract = evaluate_stage.judge_evidence_contract(settings, None)
    assert contract["judge_samples"] == 2 and contract["judge_samples_numbers"] is True and "second_vote" not in contract
    assert evaluate_stage.judge_evidence_contract(replace(settings, judge_samples=1), None)["judge_samples_numbers"] is False
