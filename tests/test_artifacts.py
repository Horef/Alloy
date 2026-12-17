"""Tests for artifacts: checkpoint resume and contract checks, journal tail repair, manifest redaction."""
import json

import pytest
from pydantic import BaseModel

from chatbot_eval.artifacts import (
    EvaluationCheckpoint, RunManifest, StructuredCallCheckpoint, evaluation_fingerprint,
)
from chatbot_eval.config import load_settings
from chatbot_eval.models import ChatbotResult, EvaluationRecord, Outcome, SilverQuestion, TopicCandidate


class TopicMap(BaseModel):
    """A small structured response for the call-checkpoint tests."""

    topics: list[TopicCandidate]


def _record(answer="תשובה"):
    question = SilverQuestion(
        id="Q1", topic="נושא", question="שאלה", expected_answer="תשובה",
        reference_claims=["תשובה"],
    )
    return EvaluationRecord(
        question=question,
        result=ChatbotResult(question_id="Q1", answer=answer),
        outcome=Outcome.CORRECT_ANSWER,
    )


def test_checkpoint_round_trip_and_input_mismatch_detection(tmp_path):
    record = _record()
    fingerprint = evaluation_fingerprint(record.question)
    path = tmp_path / "checkpoint.jsonl"
    checkpoint = EvaluationCheckpoint(path, {"Q1": fingerprint}, resume=False)
    checkpoint.append(record)

    loaded = EvaluationCheckpoint(path, {"Q1": fingerprint}, resume=True).load()
    assert loaded["Q1"].result.answer == "תשובה"

    with pytest.raises(ValueError, match="input mismatch"):
        EvaluationCheckpoint(path, {"Q1": "different"}, resume=True).load()


def test_checkpoint_rejects_changed_evaluation_contract(tmp_path):
    record = _record()
    fingerprint = evaluation_fingerprint(record.question, contract={"judge": "v1"})
    path = tmp_path / "checkpoint.jsonl"
    checkpoint = EvaluationCheckpoint(
        path, {"Q1": fingerprint}, resume=False, run_signature="contract-v1",
    )
    checkpoint.append(record)

    with pytest.raises(ValueError, match="contract mismatch"):
        EvaluationCheckpoint(
            path, {"Q1": fingerprint}, resume=True, run_signature="contract-v2",
        ).load()


def test_structured_call_checkpoint_replays_without_calling_llm(tmp_path):
    response = TopicMap(topics=[TopicCandidate(
        name="נושא", description="תיאור", importance=5, source_ids=[],
    )])

    class LLM:
        calls = 0

        def generate(self, prompt, schema, model):
            self.calls += 1
            return response

    llm = LLM()
    path = tmp_path / "generation.jsonl"
    first = StructuredCallCheckpoint(path, llm, signature="same", resume=False)
    assert first.generate("prompt", TopicMap, "model") == response
    resumed = StructuredCallCheckpoint(path, llm, signature="same", resume=True)
    assert resumed.generate("prompt", TopicMap, "model") == response
    assert llm.calls == 1


def test_manifest_records_failure_without_api_key(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text("[gemini]\napi_key_env='TEST_GEMINI_KEY'\n", encoding="utf-8")
    monkeypatch.setenv("TEST_GEMINI_KEY", "secret-value")
    settings = load_settings(config)
    input_path = tmp_path / "input.txt"
    input_path.write_text("input", encoding="utf-8")

    with pytest.raises(RuntimeError):
        with RunManifest(
            tmp_path / "output", command="test", settings=settings,
            inputs=[input_path], parameters={"safe": True},
        ):
            raise RuntimeError("expected failure")

    manifest = json.loads((tmp_path / "output" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["inputs"][0]["sha256"]
    assert "api_key" not in manifest["settings"]
    assert "apigee_api_key" not in manifest["settings"]
    assert "secret-value" not in json.dumps(manifest)


def test_manifest_redacts_apigee_api_key(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text(
        """
[gemini]
transport = "apigee"
apigee_api_key_env = "TEST_APIGEE_KEY"
apigee_base_url = "https://gateway.example.com/v1/team"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_APIGEE_KEY", "apigee-secret-value")
    settings = load_settings(config)
    input_path = tmp_path / "input.txt"
    input_path.write_text("input", encoding="utf-8")

    with RunManifest(
        tmp_path / "output", command="test", settings=settings,
        inputs=[input_path], parameters={},
    ):
        pass

    manifest_text = (tmp_path / "output" / "run_manifest.json").read_text(encoding="utf-8")
    assert "apigee_api_key" not in manifest_text
    assert "apigee-secret-value" not in manifest_text


@pytest.mark.parametrize('kind', ['evaluation', 'generation'])
def test_journal_valid_unterminated_tail_can_append_and_resume(tmp_path, kind):
    path = tmp_path / 'journal.jsonl'
    if kind == 'evaluation':
        checkpoint = EvaluationCheckpoint(path, {'Q1': 'fp'}, resume=False)
        checkpoint.append(_record('first'))
        path.write_text(path.read_text().rstrip('\n'))
        checkpoint = EvaluationCheckpoint(path, {'Q1': 'fp'}, resume=True)
        assert checkpoint.load()['Q1'].result.answer == 'first'
        checkpoint.append(_record('second'))
        assert checkpoint.load()['Q1'].result.answer == 'second'
    else:
        class LLM:
            def generate(self, *args):
                return TopicMap(topics=[])
        checkpoint = StructuredCallCheckpoint(path, LLM(), signature='same', resume=False)
        checkpoint.generate('p', TopicMap, 'm')
        path.write_text(path.read_text().rstrip('\n'))
        checkpoint = StructuredCallCheckpoint(path, LLM(), signature='same', resume=True)
        checkpoint.generate('p', TopicMap, 'm')
        checkpoint.generate('p', TopicMap, 'm')
        resumed = StructuredCallCheckpoint(path, LLM(), signature='same', resume=True)
        assert len(next(iter(resumed._responses.values()))) == 2
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize('kind', ['evaluation', 'generation'])
@pytest.mark.parametrize('newline', ['', '\n'])
def test_journal_semantic_errors_are_never_torn_tail(tmp_path, kind, newline):
    path = tmp_path / 'journal.jsonl'
    content = json.dumps({'signature': 'wrong', 'response': {}, 'call_key': 'x'}) + newline
    path.write_text(content)
    with pytest.raises(ValueError):
        if kind == 'evaluation':
            EvaluationCheckpoint(path, {'Q1': 'fp'}, resume=True).load()
        else:
            StructuredCallCheckpoint(path, None, signature='same', resume=True)
    assert path.read_text() == content


@pytest.mark.parametrize('kind', ['evaluation', 'generation'])
def test_journal_recovers_only_unterminated_bad_json(tmp_path, kind):
    path = tmp_path / 'journal.jsonl'
    for tail, recoverable in [('{"broken":', True), ('{"broken":\n', False), ('{}\n{"broken":', False)]:
        path.write_text(tail)
        def load():
            if kind == 'evaluation':
                EvaluationCheckpoint(path, {'Q1': 'fp'}, resume=True).load()
            else:
                StructuredCallCheckpoint(path, None, signature='same', resume=True)
        if recoverable:
            load()
            assert path.read_text() == ''
        else:
            with pytest.raises(ValueError):
                load()
            assert path.read_text() == tail


def _premade_pair(identifier, question="כמה ימים?", answer="שלושה", source_row=2, parent=""):
    item = SilverQuestion(
        id=identifier, topic="נושא", question=question, expected_answer="תשובה", reference_claims=["תשובה"],
        parent_question_id=parent,
    )
    return item, ChatbotResult(question_id=identifier, answer=answer, metadata={"source_row": source_row})


def test_fingerprint_ignores_the_source_row_of_a_premade_answer():
    question, result = _premade_pair("Q-a", source_row=2)
    moved_question, moved = _premade_pair("Q-a", source_row=9)
    assert evaluation_fingerprint(question, result) == evaluation_fingerprint(moved_question, moved)
    assert evaluation_fingerprint(question, result) != evaluation_fingerprint(*_premade_pair("Q-a", answer="אחר"))


def test_resume_of_a_row_position_checkpoint_matches_rows_by_question_text(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    old_question, old_result = _premade_pair("ROW00002")
    EvaluationCheckpoint(path, {"ROW00002": evaluation_fingerprint(old_question, old_result)}, resume=False, run_signature="s").append(
        EvaluationRecord(question=old_question, result=old_result, outcome=Outcome.CORRECT_ANSWER),
    )
    new_question, new_result = _premade_pair("Q-abc", source_row=7)
    other_question, other_result = _premade_pair("Q-def", question="שאלה אחרת", source_row=2)
    items = {item.id: (item, result) for item, result in ((new_question, new_result), (other_question, other_result))}
    checkpoint = EvaluationCheckpoint(
        path, {key: evaluation_fingerprint(*pair) for key, pair in items.items()}, resume=True, run_signature="s", rows=items,
    )
    loaded = checkpoint.load()
    assert list(loaded) == ["Q-abc"]
    record = loaded["Q-abc"]
    assert record.question.id == record.result.question_id == "Q-abc" and record.result.metadata["source_row"] == 7

    # A changed chatbot answer is a different row: the old judgement is not reused.
    changed = {"Q-abc": _premade_pair("Q-abc", answer="חמישה")}
    with pytest.raises(ValueError, match="not in the current input"):
        EvaluationCheckpoint(
            path, {"Q-abc": evaluation_fingerprint(*changed["Q-abc"])}, resume=True, run_signature="s", rows=changed,
        ).load()
    # A contract change still rejects the old entries.
    with pytest.raises(ValueError, match="contract mismatch"):
        EvaluationCheckpoint(
            path, {key: evaluation_fingerprint(*pair) for key, pair in items.items()}, resume=True, run_signature="t", rows=items,
        ).load()


def test_rejudge_changed_leaves_changed_rows_out_and_lists_them_but_a_changed_contract_still_fails(tmp_path):
    same, edited = _record(), _record().model_copy(deep=True)
    edited.question.id = edited.result.question_id = "Q2"
    path = tmp_path / "checkpoint.jsonl"
    prints = {"Q1": evaluation_fingerprint(same.question), "Q2": evaluation_fingerprint(edited.question)}
    writer = EvaluationCheckpoint(path, prints, resume=False, run_signature="v1")
    writer.append(same)
    writer.append(edited)
    now = {**prints, "Q2": "the question was relabelled"}
    with pytest.raises(ValueError, match="--rejudge-changed"):
        EvaluationCheckpoint(path, now, resume=True, run_signature="v1").load()
    checkpoint = EvaluationCheckpoint(path, now, resume=True, run_signature="v1", rejudge_changed=True)
    assert list(checkpoint.load()) == ["Q1"] and checkpoint.changed == ["Q2"]
    with pytest.raises(ValueError, match="contract mismatch"):
        EvaluationCheckpoint(path, now, resume=True, run_signature="v2", rejudge_changed=True).load()


def test_a_premade_row_is_the_same_row_in_a_renamed_file_and_old_checkpoints_still_match(tmp_path):
    from chatbot_eval.artifacts import LEGACY_IGNORED_ROW_METADATA
    record = _record()
    result = ChatbotResult(question_id="Q1", answer="תשובה", metadata={"source_file": "a.jsonl", "source_row": 2})
    renamed = result.model_copy(update={"metadata": {"source_file": "b.jsonl", "source_sheet": "x", "source_row": 9}})
    assert evaluation_fingerprint(record.question, result) == evaluation_fingerprint(record.question, renamed)
    # A checkpoint written before the file name was ignored stored the legacy form; it is still accepted.
    legacy = evaluation_fingerprint(record.question, result, ignored_metadata=LEGACY_IGNORED_ROW_METADATA)
    assert legacy != evaluation_fingerprint(record.question, result)
    path = tmp_path / "checkpoint.jsonl"
    EvaluationCheckpoint(path, {"Q1": legacy}, resume=False).append(record)
    loaded = EvaluationCheckpoint(path, {"Q1": evaluation_fingerprint(record.question, result)}, resume=True,
                                  legacy_fingerprints={"Q1": legacy}).load()
    assert list(loaded) == ["Q1"]
