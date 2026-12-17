"""Tests of the service layer: every stage run as a function (no argparse), its result, progress events and the registry."""
import json
import re
import sys
from pathlib import Path

import pytest

from chatbot_eval import cli
from chatbot_eval.config import load_settings
from chatbot_eval.io import read_questions, write_questions
from chatbot_eval.models import (
    ClaimAssessment, ClusterLabel, GraphTopicLabel, GraphTopicLabelBatch, JudgeResponse, NodeSignals, NodeSignalsBatch,
    QuestionForm, SilverQuestion, ThemeAssignment, ThemeAssignmentBatch, ThemeVocabulary,
)
from chatbot_eval.progress import ProgressEvent, TqdmProgress, note, reporting, track
from chatbot_eval.rules import RuleBatch
from chatbot_eval.stages import STAGES, common as stages_common, describe_stages, generate as generate_stage
from chatbot_eval.stages.base import Stage, StageRequest, StageResult
from chatbot_eval.stages.convert import ConvertPdfRequest, run_convert_pdf
from chatbot_eval.stages.documents import AddDocumentsRequest, run_add_documents
from chatbot_eval.stages.evaluate import EvaluateFileRequest, run_evaluate_file
from chatbot_eval.stages.generate import GenerateRequest, PlanRequest, run_generate, run_plan
from chatbot_eval.stages.personal import (
    GeneratePersonalRequest, PersonasRequest, ProfileCheckRequest, run_generate_personal, run_personas, run_profile_check,
)
from chatbot_eval.stages.review import ReviewExportRequest, run_review_export

sys.path.insert(0, str(Path(__file__).parent))
from test_conditions import TEXT, _candidate, _schema  # noqa: E402
from test_evaluator import scores  # noqa: E402
from test_personal_questions import DRAFT  # noqa: E402


class Router:
    """A fake model that answers every call the stages make, by the schema asked for."""

    def __init__(self):
        self.schemas: list[str] = []

    def generate(self, prompt, schema, model, **kwargs):
        self.schemas.append(schema.__name__)
        ids = re.findall(r"\[chunk_id: (.*?)\]", prompt)
        if schema is NodeSignalsBatch:
            return NodeSignalsBatch(signals=[NodeSignals(chunk_id=i, entities=["e"], keyphrases=["k"], summary=f"s {i}") for i in ids])
        if schema is ThemeVocabulary:
            return ThemeVocabulary(themes=[GraphTopicLabel(name="שכר", description="d")])
        if schema is ThemeAssignmentBatch:
            return ThemeAssignmentBatch(assignments=[ThemeAssignment(chunk_id=i, theme="שכר") for i in ids])
        if schema is GraphTopicLabelBatch:
            numbers = [int(n) for n in re.findall(r"CLUSTER (\d+)", prompt)]
            return GraphTopicLabelBatch(labels=[ClusterLabel(cluster=n, name=f"נושא {n}", description="d") for n in numbers])
        if schema is RuleBatch:
            return RuleBatch(rules=[_candidate()])
        if schema is JudgeResponse:
            return JudgeResponse.model_validate(scores(required=1, addressed=1, correct=1).model_copy(update={
                "claim_assessments": [ClaimAssessment(claim_id="C001", addressed=True, correct=True)],
            }).model_dump())
        return DRAFT  # the personal-question draft


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Documents, a config and a profile schema in a folder, and the model faked everywhere."""
    router = Router()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: router)
    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "a.md").write_text(TEXT + "\n\nמידע על תנאי שירות והטבות.", encoding="utf-8")
    (documents / "b.md").write_text("חייל בקבע זכאי לדיור. מידע על שכר וחופשות.", encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text('[runtime]\nprogress_enabled = false\n[personalization]\nas_of = "2026-10-27"\n', encoding="utf-8")
    schema = tmp_path / "schema.json"
    schema.write_text(_schema().model_dump_json(), encoding="utf-8")
    events: list[ProgressEvent] = []
    return type("World", (), {
        "tmp": tmp_path, "docs": documents, "config": config, "schema": schema, "router": router, "events": events,
        "settings": load_settings(config, require_api_key=False),
    })


def _json_ready(result) -> dict:
    """A result survives a JSON round trip: that is what a website stores and returns."""
    return json.loads(result.model_dump_json())


def _stage_events(events: list[ProgressEvent], stage: str) -> list[ProgressEvent]:
    return [event for event in events if event.stage == stage and event.step == "stage"]


def test_profile_check_summarises_the_schema_and_flags_a_bad_profile(world):
    clean = run_profile_check(ProfileCheckRequest(schema_path=world.schema), None, world.events.append)
    assert clean.ok and clean.field_count == len(_schema().fields) and clean.profile_path is None
    assert "-" in clean.groups or clean.groups  # fields are listed by group
    assert [event.message for event in _stage_events(world.events, "profile-check")] == ["started", "finished"]
    profile = world.tmp / "profile.json"
    profile.write_text(json.dumps({"kind": "לא ברשימה", "bogus": 1}), encoding="utf-8")
    checked = run_profile_check(ProfileCheckRequest(schema_path=world.schema, profile=profile, as_of="2026-10-27"))
    assert not checked.ok and checked.errors and "bogus" in checked.unknown_fields and checked.as_of == "2026-10-27"
    assert _json_ready(checked)["ok"] is False
    with pytest.raises(ValueError, match="must be a JSON object"):
        profile.write_text("[1]", encoding="utf-8")
        run_profile_check(ProfileCheckRequest(schema_path=world.schema, profile=profile))


def test_personas_writes_the_files_and_reports_coverage(world):
    result = run_personas(PersonasRequest(schema_path=world.schema, output=world.tmp / "p", as_of="2026-10-27"))
    assert result.persona_count > 0 and result.pairs_covered <= result.pairs_total
    assert result.personas_path.exists() and result.summary_path.exists()
    assert json.loads(result.summary_path.read_text(encoding="utf-8"))["value_pairs_covered"]["total"] == result.pairs_total
    assert _json_ready(result)["persona_count"] == result.persona_count
    with pytest.raises(ValueError, match="--max-personas must be positive"):
        run_personas(PersonasRequest(schema_path=world.schema, output=world.tmp / "p", max_personas=0))


def test_generate_personal_returns_counts_paths_and_diagnostics(world):
    request = GeneratePersonalRequest(
        documents=world.docs, output=world.tmp / "gp", profile_schema=world.schema, config_dir=world.config.parent,
    )
    result = run_generate_personal(request, world.settings, world.events.append)
    assert result.rule_count == 1 and result.question_count > 0 and result.model_calls == result.diagnostics["rules"]["llm_calls"] == 2
    assert result.questions_jsonl.exists() and result.rules_path.exists()
    # every skip and rejection is in the diagnostics; the fake model gives every persona the same reply, so a persona that reads
    # the same values as an earlier one is the only skip (D115)
    assert set(result.diagnostics["questions"]["rejected"]) <= {"identical_question_and_answer"}
    assert len(read_questions(result.questions_jsonl)) == result.question_count
    assert json.loads((world.tmp / "gp" / "run_manifest.json").read_text(encoding="utf-8"))["command"] == "generate-personal"
    notes = [event.step for event in world.events if event.message not in ("", "started", "finished") and event.step != "stage"]
    assert "Extracting rules" in notes
    assert _json_ready(result)["rule_count"] == 1
    with pytest.raises(ValueError, match="needs --profile-schema"):
        run_generate_personal(GeneratePersonalRequest(documents=world.docs, output=world.tmp / "x"), world.settings)


def test_plan_returns_the_plan_and_writes_it(world):
    result = run_plan(PlanRequest(documents=world.docs, output=world.tmp / "plan", config_dir=world.tmp), world.settings, world.events.append)
    assert result.plan_path.exists() and result.plan.totals["total"] > 0 and result.plan.topics
    assert json.loads(result.plan_path.read_text(encoding="utf-8"))["totals"] == result.plan.totals
    # The graph-building loops reported progress through the callback: the bars of the CLI are one consumer of these.
    steps = {event.step for event in world.events if event.stage == "plan"}
    assert "Reading documents" in steps and "stage" in steps
    assert any(event.done and event.total for event in world.events if event.step == "Reading documents")
    assert _json_ready(result)["plan"]["totals"] == result.plan.totals


def _stub_generator(monkeypatch):
    class Generator:
        def __init__(self, *args, **kwargs):
            self.last_generation_diagnostics = {}

        def generate(self, chunks, options, *, bundle):
            self.last_generation_diagnostics = {"planned_total": options.max_questions, "accepted_total": 1, "rejected": {}}
            return [SilverQuestion(id="Q1", topic="t", question="שאלה?", expected_answer="ת", reference_claims=["ת"])], bundle.topics

    monkeypatch.setattr(generate_stage, "SilverSetGenerator", Generator)


def test_generate_returns_the_set_the_plan_and_the_merge_report(world, monkeypatch):
    _stub_generator(monkeypatch)
    plain = run_generate(GenerateRequest(documents=world.docs, output=world.tmp / "g", max_questions=3, config_dir=world.tmp), world.settings)
    assert plain.generated and plain.question_count == 1 and plain.generated_count == 1 and plain.requested_total == 3
    assert plain.merge is None and plain.plan is None and plain.questions_jsonl.exists()
    planned = run_generate(
        GenerateRequest(documents=world.docs, output=world.tmp / "g2", auto_plan=True, config_dir=world.tmp), world.settings,
    )
    assert planned.plan is not None and planned.plan_path.exists()
    merged = run_generate(GenerateRequest(
        documents=world.docs, output=world.tmp / "g3", max_questions=3, merge_into=plain.questions_jsonl, config_dir=world.tmp,
    ), world.settings)
    assert merged.merge["existing_kept"] == 1 and merged.question_count == merged.merge["merged_total"]
    assert _json_ready(merged)["merge"]["existing_kept"] == 1
    # `incremental` with nothing new: the stage stops early and says so in the result, not by printing.
    again = run_generate(GenerateRequest(
        documents=world.docs, output=world.tmp / "g4", merge_into=plain.questions_jsonl, incremental=True, config_dir=world.tmp,
    ), world.settings)
    assert not again.generated and again.incremental_report["new_chunks"] == 0 and again.question_count == 1


def test_an_incremental_generate_names_new_topics_after_the_old_ones_and_reports_it(world, monkeypatch):
    from chatbot_eval.models import SourceRef

    def question(question_id, topic, file):
        return SilverQuestion(
            id=question_id, topic=topic, question=f"שאלה {question_id}?", expected_answer="ת", reference_claims=["ת"],
            sources=[SourceRef(source_id=f"{file}#chunk-1", file=file, location="d", excerpt="x")],
        )

    batches = []

    class Generator:
        def __init__(self, *args, **kwargs):
            self.last_generation_diagnostics = {}

        def generate(self, chunks, options, *, bundle):
            self.last_generation_diagnostics = {"planned_total": 1, "broad_refresh": {"enabled": options.incremental_refresh, "topics": [], "added": 0}}
            batches.append(options.incremental_refresh)
            return batches_questions.pop(0), bundle.topics

    batches_questions = [[question("O1", "שכר", "a.md")]]
    monkeypatch.setattr(generate_stage, "SilverSetGenerator", Generator)
    first = run_generate(GenerateRequest(documents=world.docs, output=world.tmp / "g1", max_questions=3, config_dir=world.tmp), world.settings)
    (world.docs / "c.md").write_text("מסמך חדש על הטבות לחיילים בקבע.", encoding="utf-8")

    def again(output, **fields):
        batches_questions.append([question("N1", "משכורות", "a.md"), question("N2", "הטבות חדשות", "c.md")])
        return run_generate(GenerateRequest(
            documents=world.docs, output=world.tmp / output, max_questions=3, merge_into=first.questions_jsonl, incremental=True,
            config_dir=world.tmp, **fields,
        ), world.settings)

    refreshed = again("g2")
    topics = {q.id: q.topic for q in read_questions(refreshed.questions_jsonl)}
    assert topics["O1"] == "שכר"
    assert sorted(topics.values()) == ["הטבות חדשות", "שכר", "שכר"]  # the new "משכורות" took the set's name for a.md
    report = refreshed.incremental_report["topic_refresh"]
    assert report["enabled"] and report["relabelled"] == {"משכורות": "שכר"} and report["new_topics"] == ["הטבות חדשות"]
    assert report["broad"]["enabled"] is True and batches[-1] is True  # the setting's default
    assert refreshed.diagnostics["incremental"]["topic_refresh"] == report  # also in generation_diagnostics.json
    kept = again("g3", incremental_refresh=False)
    assert sorted(q.topic for q in read_questions(kept.questions_jsonl)) == ["הטבות חדשות", "משכורות", "שכר"]
    assert kept.incremental_report["topic_refresh"]["enabled"] is False and batches[-1] is False


def test_generate_rejects_bad_requests_with_the_cli_messages(world):
    cases = [
        (dict(max_questions=0), "--max-questions must be positive"),
        (dict(topic="t", auto_plan=True), "do not combine them with --topic"),
        (dict(unanswerable_ratio=0.6, user_variation_ratio=0.6), "must be below 1"),
        (dict(incremental=True), "needs --merge-into"),
    ]
    for fields, message in cases:
        with pytest.raises(ValueError, match=message):
            run_generate(GenerateRequest(documents=world.docs, output=world.tmp / "bad", config_dir=world.tmp, **fields), world.settings)
    with pytest.raises(Exception):  # a misspelt field is an error, never silently ignored
        GenerateRequest(documents=world.docs, max_questionz=3)


def test_evaluate_file_judges_the_rows_and_reports_what_the_import_skipped(world):
    results = world.tmp / "results.csv"
    results.write_text("question,expected_answer,answer,topic\nמה המענק?,מענק חודשי,המענק חודשי,כספים\n,missing,row,x\n", encoding="utf-8")
    request = EvaluateFileRequest(
        results=results, output=world.tmp / "ef", columns={"question": "question"}, config_dir=world.tmp,
    )
    result = run_evaluate_file(request, world.settings, world.events.append)
    assert result.record_count == 1 and result.skipped_rows == 1 and result.imported["accepted"] == 1
    assert result.imported["errors"]  # the skipped row says why
    assert result.report_html.exists() and result.summary_json.exists() and result.insights_status["status"] == "disabled"
    assert json.loads(result.summary_json.read_text(encoding="utf-8"))["total"] == 1
    assert "Reading premade results" in {event.step for event in world.events}
    assert _json_ready(result)["record_count"] == 1
    with pytest.raises(ValueError, match="--column: unknown field"):
        run_evaluate_file(EvaluateFileRequest(results=results, output=world.tmp / "ef2", columns={"nonsense": "x"}), world.settings)


def test_review_export_needs_no_model_and_counts_anchors(world):
    questions = [
        SilverQuestion(id="Q1", topic="t", question="שאלה?", expected_answer="ת", anchor=True),
        SilverQuestion(id="V1", topic="t", question="ניסוח?", expected_answer="ת", question_form=QuestionForm.NATURAL_USER, parent_question_id="Q1"),
    ]
    source_dir = world.tmp / "set"
    _, jsonl = write_questions(questions, source_dir)
    result = run_review_export(ReviewExportRequest(questions=jsonl, output=world.tmp / "re"), world.settings)
    assert (result.question_count, result.exported_count, result.anchors_hidden) == (2, 1, 1)
    assert result.review_csv.exists() and result.review_md.exists()
    assert not world.router.schemas  # no model call
    assert run_review_export(ReviewExportRequest(questions=jsonl, output=world.tmp / "re2", include_anchors=True), world.settings).exported_count == 2


def test_convert_pdf_reports_methods_and_failures(world, tmp_path):
    import test_pdf_markdown as pdfs

    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "ok.pdf").write_bytes(pdfs._pdf([[pdfs._text(72, 80, 18, "Leave Policy", bold=True), pdfs._text(72, 120, 11, "Reservists receive two extra days.")]]))
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    result = run_convert_pdf(
        ConvertPdfRequest(input=folder, output=tmp_path / "md", ocr="off", config_dir=tmp_path), world.settings, world.events.append,
    )
    assert result.backend == "local" and result.total == 2 and result.converted == 1 and result.failed == 1
    assert result.failures[0].source.endswith("broken.pdf") and result.failures[0].error
    assert result.methods and result.report_path.exists()
    assert "Converting PDFs" in {event.step for event in world.events}
    assert not world.router.schemas  # the local backend calls no model
    with pytest.raises(ValueError, match="Input not found"):
        run_convert_pdf(ConvertPdfRequest(input=tmp_path / "nope", output=tmp_path / "md2"), world.settings)


def test_convert_pdf_into_an_existing_folder_merges_the_report(world, tmp_path):
    import test_pdf_markdown as pdfs

    corpus = tmp_path / "corpus"
    (corpus / "sub").mkdir(parents=True)
    page = [[pdfs._text(72, 80, 18, "Leave Policy", bold=True), pdfs._text(72, 120, 11, "Reservists receive two extra days.")]]
    for name in ("a.pdf", "sub/b.pdf", "c.pdf"):
        (corpus / name).write_bytes(pdfs._pdf(page))
    output = tmp_path / "md"
    run_convert_pdf(ConvertPdfRequest(input=corpus, output=output, ocr="off"), world.settings)
    (corpus / "c.pdf").unlink()  # an original that disappears after its conversion
    # One file of the corpus converted again, into the corpus layout (root), then a new one.
    result = run_convert_pdf(ConvertPdfRequest(input=corpus / "sub" / "b.pdf", output=output, ocr="off", root=corpus), world.settings)
    assert result.total == 1 and result.report_entries == 3 and result.missing_sources == ["c.pdf"]
    report = {entry["source"]: entry for entry in json.loads(result.report_path.read_text(encoding="utf-8"))}
    assert set(report) == {"a.pdf", "sub/b.pdf", "c.pdf"}
    assert report["c.pdf"]["source_missing"] is True and "source_missing" not in report["a.pdf"]
    assert (output / "sub" / "b.md").exists() and not (output / "b.md").exists()
    with pytest.raises(ValueError, match="not inside the root"):
        run_convert_pdf(ConvertPdfRequest(input=corpus / "a.pdf", output=output, root=tmp_path / "elsewhere"), world.settings)


def _corpus_with_a_reviewed_set(world, monkeypatch):
    """An originals folder with one PDF, its Markdown, and a question set generated from it (chunk fingerprints beside it)."""
    import test_pdf_markdown as pdfs

    seen = {"focus": []}

    class Generator:
        def __init__(self, *args, **kwargs):
            self.last_generation_diagnostics = {}

        def generate(self, chunks, options, *, bundle):
            seen["focus"].append(options.focus_chunk_ids)
            files = sorted({chunk.file for chunk in chunks if not options.focus_chunk_ids or chunk.id in options.focus_chunk_ids})
            self.last_generation_diagnostics = {"planned_total": options.max_questions}
            return [SilverQuestion(id="X", topic="t", question=f"שאלה על {file}?", expected_answer="ת", reference_claims=["ת"]) for file in files], bundle.topics

    monkeypatch.setattr(generate_stage, "SilverSetGenerator", Generator)
    originals, markdown = world.tmp / "originals", world.tmp / "markdown"
    originals.mkdir()
    page = lambda text: pdfs._pdf([[pdfs._text(72, 80, 18, "Leave Policy", bold=True), pdfs._text(72, 120, 11, text)]])  # noqa: E731
    (originals / "a.pdf").write_bytes(page("Reservists receive two extra days."))
    run_convert_pdf(ConvertPdfRequest(input=originals, output=markdown, ocr="off"), world.settings)
    first = run_generate(
        GenerateRequest(documents=markdown, output=world.tmp / "current", max_questions=5, config_dir=world.tmp), world.settings,
    )
    seen["focus"].clear()
    return originals, markdown, first, seen, page


def test_add_documents_copies_converts_generates_for_the_new_chunks_and_exports_them(world, monkeypatch):
    originals, markdown, first, seen, page = _corpus_with_a_reviewed_set(world, monkeypatch)
    incoming = world.tmp / "incoming"
    incoming.mkdir()
    (incoming / "new.pdf").write_bytes(page("Parents receive a day off."))
    (incoming / "extra.md").write_text("# תוספת\n\nמידע חדש על הטבות.", encoding="utf-8")
    before = first.questions_jsonl.read_bytes()
    request = AddDocumentsRequest(
        files=[incoming / "new.pdf", incoming / "extra.md"], originals=originals, markdown=markdown, questions=first.questions_jsonl,
        output=world.tmp / "added", max_questions=4, ocr="off", config_dir=world.tmp,
    )
    result = run_add_documents(request, world.settings, world.events.append)

    assert {copy.name: copy.status for copy in result.files} == {"new.pdf": "copied", "extra.md": "copied"}
    assert (originals / "new.pdf").read_bytes() == (incoming / "new.pdf").read_bytes() and (originals / "extra.md").exists()
    assert (markdown / "new.md").exists() and (markdown / "extra.md").exists() and (markdown / "a.md").exists()
    assert result.convert.converted == 1 and result.convert.total == 1 and result.convert.report_entries == 2  # a.pdf kept
    # Generation saw only the new chunks, and the budget is the request's.
    assert seen["focus"] and all(ids and all(i.startswith(("new", "extra")) for i in ids) for ids in seen["focus"])
    assert result.generate.generated and result.generate.requested_total == 4
    assert result.new_question_ids and "Q1" not in result.new_question_ids
    new_rows = read_questions(result.new_questions_jsonl)
    assert [q.id for q in new_rows] == result.new_question_ids and not any(q.question == "שאלה על a.md?" for q in new_rows)
    assert result.review is not None and result.review.exported_count == len(new_rows) and result.review.review_csv.exists()
    assert len(read_questions(result.questions_jsonl)) == len(read_questions(first.questions_jsonl)) + len(new_rows)
    assert first.questions_jsonl.read_bytes() == before  # the earlier set is never touched
    steps = [event.step for event in world.events]
    assert {"Copying originals", "Converting PDFs", "Generating questions", "Exporting for review"} <= set(steps)
    assert [e.stage for e in world.events if e.step == "stage" and e.message == "finished"][-1] == "add-documents"
    assert json.loads(result.model_dump_json())["new_question_ids"] == result.new_question_ids
    assert json.loads((world.tmp / "added" / "run_manifest.json").read_text(encoding="utf-8"))["command"] == "add-documents"

    # Added again from the merged set: the files are identical, nothing is new, no question is generated or exported.
    again = run_add_documents(
        request.model_copy(update={"questions": result.questions_jsonl, "output": world.tmp / "again"}), world.settings,
    )
    assert {copy.status for copy in again.files} == {"unchanged"} and not again.generate.generated
    assert again.new_question_ids == [] and again.review is None


def test_add_documents_command_prints_what_the_stage_returned(world, monkeypatch, capsys):
    originals, markdown, first, _, page = _corpus_with_a_reviewed_set(world, monkeypatch)
    (world.tmp / "n.pdf").write_bytes(page("New rule text."))
    assert cli.main([
        "--config", str(world.config), "add-documents", "--files", str(world.tmp / "n.pdf"), "--originals", str(originals),
        "--markdown", str(markdown), "--questions", str(first.questions_jsonl), "--output", str(world.tmp / "added"),
        "--max-questions", "3", "--ocr", "off",
    ]) == 0
    out = capsys.readouterr().out
    assert "n.pdf: copied" in out and "1 new question(s)" in out and "Review file for the new questions" in out
    assert (world.tmp / "added" / "review" / "questions_for_review.csv").exists()


def test_add_documents_refuses_conflicts_and_bad_requests_before_writing_anything(world, monkeypatch):
    originals, markdown, first, _, page = _corpus_with_a_reviewed_set(world, monkeypatch)
    incoming = world.tmp / "incoming"
    incoming.mkdir()
    other = incoming / "a.pdf"  # the same name as an original, other content
    other.write_bytes(page("Different text."))
    fine = incoming / "fine.pdf"
    fine.write_bytes(page("Fine."))
    kept = (originals / "a.pdf").read_bytes()

    def request(**fields):
        values = dict(
            files=[fine, other], originals=originals, markdown=markdown, questions=first.questions_jsonl,
            output=world.tmp / "added", max_questions=2, ocr="off", config_dir=world.tmp,
        )
        return AddDocumentsRequest(**{**values, **fields})

    with pytest.raises(ValueError, match="already exists and differs.*overwrite"):
        run_add_documents(request(), world.settings)
    assert not (originals / "fine.pdf").exists() and (originals / "a.pdf").read_bytes() == kept  # nothing was copied
    for fields, message in [
        (dict(files=[incoming / "none.pdf"]), "File not found"),
        (dict(files=[]), "No files to add"),
        (dict(files=[fine], max_questions=0), "must be positive"),
        (dict(files=[fine], subfolder="../x"), "plain relative folder"),
        (dict(files=[fine], markdown=originals), "separate folders"),
        (dict(files=[fine], questions=world.tmp / "nope.jsonl"), "Question set not found"),
    ]:
        with pytest.raises(ValueError, match=message):
            run_add_documents(request(**fields), world.settings)
    (incoming / "notes.docx").write_bytes(b"x")
    with pytest.raises(ValueError, match="only PDF and Markdown"):
        run_add_documents(request(files=[incoming / "notes.docx"]), world.settings)
    (first.questions_jsonl.parent / "chunk_fingerprints.json").unlink()
    with pytest.raises(ValueError, match="Regenerate once without --incremental"):
        run_add_documents(request(files=[fine]), world.settings)
    assert not (originals / "fine.pdf").exists()  # a missing fingerprint file stops the run before any copy
    (first.questions_jsonl.parent / "chunk_fingerprints.json").write_text(json.dumps({"version": 1, "chunks": {}}), encoding="utf-8")
    replaced = run_add_documents(request(files=[other], overwrite=True), world.settings)
    assert replaced.files[0].status == "replaced" and (originals / "a.pdf").read_bytes() == other.read_bytes()
    assert replaced.stale_marked is not None


def test_convert_pdf_trust_comes_from_the_request_or_the_settings_and_is_counted_in_the_result(world, monkeypatch, tmp_path):
    import test_pdf_markdown as pdfs
    from chatbot_eval import pdf_markdown

    truth, layers, llm = pdfs._broken_layer_world(monkeypatch, None)
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: llm)
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "doc.pdf").write_bytes(pdfs._pdf([[pdfs._text(72, 80, 12, "x")], [pdfs._text(72, 80, 12, "y")]]))

    def run(**fields):
        return run_convert_pdf(
            ConvertPdfRequest(input=folder, output=tmp_path / f"md-{len(llm.calls)}", backend="gemini", pages_per_call=2, ocr="off", no_cache=True, **fields),
            world.settings,
        )

    auto = run()
    assert (auto.model_kept_despite_disagreement, auto.local_fallback_pages) == (1, 1) and auto.methods == {"gemini": 1, "local_fallback": 1}
    assert json.loads(auto.report_path.read_text(encoding="utf-8"))[0]["page_details"][0]["choice"] == "model"
    manifest = json.loads((auto.output / ".alloy" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["parameters"]["trust"] == "auto" and manifest["parameters"]["layer_distrust_threshold"] == 0.3
    strict = run(trust="text_layer")
    assert (strict.model_kept_despite_disagreement, strict.local_fallback_pages) == (0, 2)
    with pytest.raises(ValueError, match="--trust must be auto, model or text_layer"):
        run(trust="sometimes")
    configured = world.tmp / "trust.toml"
    configured.write_text('[conversion]\ntrust = "model"\nlayer_distrust_threshold = 0.9\n', encoding="utf-8")
    from_config = run_convert_pdf(
        ConvertPdfRequest(input=folder, output=tmp_path / "md-config", backend="gemini", pages_per_call=2, ocr="off", no_cache=True),
        load_settings(configured, require_api_key=False),
    )
    assert from_config.local_fallback_pages == 0 and from_config.model_kept_despite_disagreement == 2


def test_the_registry_lists_every_stage_with_json_schemas_and_the_model_flag():
    assert set(STAGES) == {
        "profile-check", "personas", "generate-personal", "plan", "generate", "evaluate-file", "review-export", "convert-pdf",
        "add-documents",
    }
    listed = json.loads(json.dumps(describe_stages()))  # a frontend gets plain JSON
    by_name = {entry["name"]: entry for entry in listed}
    assert {name: entry["calls_model"] for name, entry in by_name.items()} == {
        "profile-check": False, "personas": False, "generate-personal": True, "plan": True, "generate": True,
        "evaluate-file": True, "review-export": False, "convert-pdf": True, "add-documents": True,
    }
    assert by_name["convert-pdf"]["calls_model_when"] == "backend = gemini"
    assert {name for name, entry in by_name.items() if not entry["needs_settings"]} == {"profile-check", "personas"}
    for entry in listed:
        assert entry["request_schema"]["properties"] and entry["result_schema"]["properties"], entry["name"]
        assert entry["request_schema"].get("additionalProperties") is False  # unknown fields are rejected
    assert "documents" in by_name["generate"]["request_schema"]["required"]


# CLI options that are not fields of the request, or whose field has another name.
_NOT_IN_REQUEST = {"config", "no_progress", "log_file", "log_level", "command"}
_RENAMED = {("profile-check", "schema"): "schema_path", ("personas", "schema"): "schema_path", ("evaluate-file", "column"): "columns"}


def test_every_cli_option_of_a_stage_command_is_a_field_of_its_request():
    """A CLI option that the request lacks would be parsed and then silently ignored: this fails instead."""
    import argparse

    commands = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction)).choices
    for name, stage in STAGES.items():
        fields = set(stage.request.model_fields)
        for action in commands[name]._actions:
            if action.dest in ("help",) or action.dest in _NOT_IN_REQUEST:
                continue
            field = _RENAMED.get((name, action.dest), action.dest)
            assert field in fields, f"{name}: option --{action.dest.replace('_', '-')} has no field in {stage.request.__name__}"


def test_progress_events_reach_the_callback_and_enabled_false_silences_a_loop():
    events: list[ProgressEvent] = []
    with reporting("demo", events.append):
        assert list(track(range(3), enabled=True, description="Counting", total=3)) == [0, 1, 2]
        assert list(track(range(2), enabled=False, description="Silent")) == [0, 1]
        note("Writing", "two files")
    steps = [(event.step, event.done, event.total, event.message) for event in events]
    assert steps[0] == ("stage", 0, 1, "started") and steps[-1] == ("stage", 1, 1, "finished")
    assert [s for s in steps if s[0] == "Counting"] == [
        ("Counting", 0, 3, "started"), ("Counting", 1, 3, ""), ("Counting", 2, 3, ""), ("Counting", 3, 3, ""),
        ("Counting", 3, 3, "finished"),
    ]
    assert not [s for s in steps if s[0] == "Silent"]
    assert ("Writing", 0, None, "two files") in steps and all(event.stage == "demo" for event in events)


def test_a_failing_stage_reports_failed_and_the_terminal_bars_are_one_consumer(capsys):
    events: list[ProgressEvent] = []
    with pytest.raises(RuntimeError):
        with reporting("demo", events.append):
            raise RuntimeError("boom")
    assert events[-1].message == "failed"
    bars = TqdmProgress()
    with reporting("demo", bars):
        list(track(range(2), enabled=True, description="Reading documents", total=2))
        note("a note", "draws no bar")
    err = capsys.readouterr().err
    assert "Reading documents" in err and "2/2" in err and "a note" not in err
    with reporting("demo", None):  # no consumer: nothing is drawn
        list(track(range(2), enabled=True, description="Hidden", total=2))
    assert "Hidden" not in capsys.readouterr().err
    list(track(range(2), enabled=True, description="Standalone", total=2))  # outside a stage: its own bar, as before
    assert "Standalone" in capsys.readouterr().err


# --- the job runner ---------------------------------------------------------------------------------

class _JobsRequest(StageRequest):
    steps: int = 2
    fail: str | None = None  # raise this message
    gate: str | None = None  # wait until the test opens this gate


class _JobsResult(StageResult):
    steps: int


def _fake_job_stages(gates, running):
    """Fake stages: one counts steps (waiting at a named gate first), so a test controls when a job finishes."""
    import threading

    def run(request, settings, progress=None):
        with reporting("fake", progress):
            running.append(1)
            gates["peak"] = max(gates.get("peak", 0), len(running))
            try:
                if request.gate:
                    assert gates.setdefault(request.gate, threading.Event()).wait(10), "the test never opened the gate"
                for _ in track(range(request.steps), enabled=True, description="Counting", total=request.steps):
                    pass
                if request.fail:
                    raise ValueError(request.fail)
                return _JobsResult(steps=request.steps)
            finally:
                running.pop()

    return {"fake": Stage("fake", "A fake stage", _JobsRequest, _JobsResult, run, calls_model=False, needs_settings=False)}


def test_a_job_runs_in_the_background_and_keeps_its_events_result_and_failure_in_files(tmp_path):
    from chatbot_eval.stages.jobs import JobRunner, UnknownJob

    runner = JobRunner(tmp_path / "jobs", None, max_concurrent=2, stages=_fake_job_stages({}, []))
    done = runner.submit("fake", {"steps": 3})
    status = runner.wait(done, 10)
    assert status.state == "done" and status.result == {"steps": 3} and status.error is None
    assert status.started_at and status.finished_at and status.request["steps"] == 3
    assert [e.message for e in status.events if e.step == "stage"] == ["started", "finished"]
    assert [e.done for e in status.events if e.step == "Counting" and e.message == ""] == [1, 2, 3]
    assert runner.status(done, events_since=status.event_count - 1).events == status.events[-1:] and status.event_count == len(status.events)

    failed = runner.wait(runner.submit("fake", _JobsRequest(fail="boom")), 10)
    assert failed.state == "failed" and failed.error == "boom" and failed.error_type == "ValueError" and failed.result is None
    assert [e.message for e in failed.events if e.step == "stage"][-1] == "failed"
    # A bad request never becomes a job.
    with pytest.raises(ValueError, match="Unknown stage 'nope'"):
        runner.submit("nope", {})
    with pytest.raises(ValueError):
        runner.submit("fake", {"steps": "many"})
    with pytest.raises(ValueError):
        runner.submit("fake", {"stepz": 1})
    assert {record.id for record in runner.list_jobs()} == {done, failed.id}
    assert [record.id for record in runner.list_jobs(state="failed")] == [failed.id]
    with pytest.raises(UnknownJob):
        runner.status("0" * 12)
    with pytest.raises(UnknownJob):
        runner.status("../../etc")
    # A restart lists the earlier jobs with their results.
    again = JobRunner(tmp_path / "jobs", None, max_concurrent=1, stages=_fake_job_stages({}, []))
    assert again.status(done).result == {"steps": 3} and {r.id for r in again.list_jobs()} == {done, failed.id}
    assert json.loads((tmp_path / "jobs" / done / "job.json").read_text(encoding="utf-8"))["state"] == "done"
    runner.shutdown()
    again.shutdown()


def test_the_job_runner_never_runs_more_jobs_than_the_limit_and_fails_jobs_a_stopped_process_left(tmp_path):
    import threading
    import time

    from chatbot_eval.stages.jobs import JobRecord, JobRunner

    gates, running = {"open": threading.Event()}, []
    runner = JobRunner(tmp_path / "jobs", None, max_concurrent=2, stages=_fake_job_stages(gates, running))
    ids = [runner.submit("fake", {"gate": "open"}) for _ in range(5)]
    deadline = time.time() + 10
    while len(running) < 2 and time.time() < deadline:
        time.sleep(0.01)
    states = [runner.status(i).state for i in ids]
    assert sorted(states) == ["queued"] * 3 + ["running"] * 2
    gates["open"].set()
    assert {runner.wait(i, 10).state for i in ids} == {"done"} and gates["peak"] == 2
    runner.shutdown()

    # A job a stopped process left queued or running is failed by the next runner on the folder, not shown as running forever.
    stuck = JobRecord(id="abcdef012345", stage="fake", state="running", request={}, submitted_at="2026-12-06T00:00:00+00:00")
    (tmp_path / "jobs" / stuck.id).mkdir()
    (tmp_path / "jobs" / stuck.id / "job.json").write_text(stuck.model_dump_json(), encoding="utf-8")
    restarted = JobRunner(tmp_path / "jobs", None, max_concurrent=1, stages=_fake_job_stages({}, []))
    after = restarted.status(stuck.id)
    assert after.state == "failed" and after.error_type == "Interrupted" and after.finished_at
    assert restarted.status(ids[0]).state == "done"
    with pytest.raises(ValueError, match="max_concurrent"):
        JobRunner(tmp_path / "other", None, max_concurrent=0, stages={})
    restarted.shutdown()


def test_the_job_runner_runs_a_real_registered_stage_with_the_limit_from_the_config(world):
    from chatbot_eval.stages.jobs import JobRunner

    questions = [SilverQuestion(id="Q1", topic="t", question="שאלה?", expected_answer="ת")]
    _, jsonl = write_questions(questions, world.tmp / "set")
    assert world.settings.jobs_max_concurrent == 2
    runner = JobRunner(world.tmp / "jobs", world.settings)
    assert runner.max_concurrent == 2
    status = runner.wait(runner.submit("review-export", {"questions": str(jsonl), "output": str(world.tmp / "rv")}), 10)
    assert status.state == "done" and status.result["exported_count"] == 1 and (world.tmp / "rv" / "questions_for_review.csv").exists()
    assert [e.stage for e in status.events][0] == "review-export"
    runner.shutdown()


def test_evaluate_file_insights_run_on_the_insights_model_and_record_it(world, monkeypatch):
    import dataclasses
    from chatbot_eval.stages import evaluate as evaluate_stage

    models = []

    def fake_insights(records, llm, model, **kwargs):
        models.append(model)
        raise RuntimeError("no insights in this test")

    monkeypatch.setattr(evaluate_stage, "generate_insights", fake_insights)
    results = world.tmp / "results.csv"
    results.write_text("question,expected_answer,answer,topic\nמה המענק?,מענק חודשי,המענק חודשי,כספים\n", encoding="utf-8")
    settings = dataclasses.replace(world.settings, insights_model="m-strong", insights_thinking_level="high", cache_enabled=False)
    request = EvaluateFileRequest(results=results, output=world.tmp / "ins", config_dir=world.tmp, generate_insights=True)
    result = run_evaluate_file(request, settings, world.events.append)
    assert models == ["m-strong#thinking=high"]
    assert result.insights_status["model"] == "m-strong#thinking=high"  # recorded even when the call fails


def test_evaluate_file_rejudges_only_the_changed_rows_and_a_renamed_file_keeps_its_checkpoint(world):
    first = world.tmp / "first.csv"
    first.write_text("id,question,expected_answer,answer\nA,מה המענק?,מענק חודשי,המענק חודשי\nB,מה השכר?,שכר בסיס,שכר בסיס\n",
                     encoding="utf-8")
    output = world.tmp / "rj"
    run_evaluate_file(EvaluateFileRequest(results=first, output=output, config_dir=world.tmp), world.settings)
    judged = world.router.schemas.count("JudgeResponse")
    renamed = world.tmp / "renamed.csv"  # the same rows in a file with another name: nothing is judged again
    renamed.write_text(first.read_text(encoding="utf-8"), encoding="utf-8")
    again = run_evaluate_file(EvaluateFileRequest(results=renamed, output=output, config_dir=world.tmp, resume=True), world.settings)
    assert world.router.schemas.count("JudgeResponse") == judged and again.record_count == 2
    edited = world.tmp / "edited.csv"  # row B's reference changed (as a relabel or a review edit does)
    edited.write_text(first.read_text(encoding="utf-8").replace("שכר בסיס,שכר", "שכר בסיס ותוספות,שכר"), encoding="utf-8")
    with pytest.raises(ValueError, match="--rejudge-changed"):
        run_evaluate_file(EvaluateFileRequest(results=edited, output=output, config_dir=world.tmp, resume=True), world.settings)
    run_evaluate_file(EvaluateFileRequest(results=edited, output=output, config_dir=world.tmp, resume=True,
                                          rejudge_changed=True), world.settings)
    assert world.router.schemas.count("JudgeResponse") - judged in {1, 2}  # row B only (plus a possible extra sample)
