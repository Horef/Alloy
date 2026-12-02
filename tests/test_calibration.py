"""Tests for calibration: strata and allocation, the reviewer files, kappa, confusion matrix and weighted estimates."""
import csv
import json
import random

import pytest

from chatbot_eval import cli
from chatbot_eval.calibration import (
    HALLUCINATION_STRATUM, HumanLabels, allocate_sample, build_calibration_report, draw_sample, parse_outcome,
    read_reviews, stratum_of, write_sample_files,
)
from chatbot_eval.models import (
    ChatbotResult, ClaimVerification, EvaluationRecord, JudgeScores, Outcome, SilverQuestion,
)


def _scores(**kwargs):
    base = dict(
        claim_assessments=[], required_points_total=1, answer_points_addressed=1, answer_points_correct=1,
        answer_false_claims=0, answer_unsupported_claims=0, answer_extraneous_claims=0, retrieval_points_found=1,
        retrieved_chunks_total=1, retrieved_chunks_relevant=1, retrieved_chunks_contradictory=0,
        answer_scope="exact", incorrect_type="not_applicable", response_is_abstention=False,
        explanation="נימוק", missing_or_wrong="", retrieval_explanation="",
    )
    base.update(kwargs)
    return JudgeScores(**base)


def _record(identifier, outcome, *, scores=None, anchor=False):
    return EvaluationRecord(
        question=SilverQuestion(id=identifier, topic="נושא", question=f"שאלה {identifier}", expected_answer="תשובה", anchor=anchor),
        result=ChatbotResult(question_id=identifier, answer=f"תשובה של הצ׳אטבוט {identifier}"),
        outcome=outcome, scores=scores or _scores(),
    )


def _run(correct=70, hallucination=6, partial=12):
    """A synthetic run: mostly correct answers, a rare hallucination stratum, a few partial answers."""
    records = [_record(f"C{i:03d}", Outcome.CORRECT_ANSWER) for i in range(correct)]
    records += [_record(f"H{i:03d}", Outcome.MISLEADING_HALLUCINATION, scores=_scores(answer_false_claims=1)) for i in range(hallucination)]
    records += [_record(f"P{i:03d}", Outcome.PARTIAL_TOO_LITTLE) for i in range(partial)]
    return records


def test_a_row_lands_in_the_first_matching_stratum():
    assert stratum_of(_record("a", Outcome.CORRECT_ANSWER)) == "outcome:correct_answer"
    assert stratum_of(_record("b", Outcome.CORRECT_ANSWER, scores=_scores(requires_verification=["100"]))) == "requires_verification"
    assert stratum_of(_record("c", Outcome.CORRECT_ANSWER, scores=_scores(votes_disagree=True, requires_verification=["x"]))) == "votes_disagree"
    overturned = _scores(false_claim_verifications=[ClaimVerification(claim="c", verdict="supports")], votes_disagree=True)
    assert stratum_of(_record("d", Outcome.CORRECT_ANSWER, scores=overturned)) == "overturned"
    assert stratum_of(_record("e", Outcome.MISLEADING_HALLUCINATION, scores=overturned)) == HALLUCINATION_STRATUM


def test_allocation_oversamples_rare_strata_within_each_strata_size():
    sizes = {"common": 900, "rare": 10, "other": 90}
    plain = allocate_sample(sizes, 100, min_per_stratum=0, oversample_factor=1.0, oversampled=frozenset())
    boosted = allocate_sample(sizes, 100, min_per_stratum=0, oversample_factor=20.0, oversampled=frozenset({"rare"}))
    assert sum(plain.values()) == sum(boosted.values()) == 100
    assert plain["rare"] == 1 and boosted["rare"] > plain["rare"]
    assert all(boosted[name] <= sizes[name] for name in sizes)
    # a floor keeps tiny strata in the sample, and a sample larger than the run takes everything
    assert allocate_sample(sizes, 100, min_per_stratum=5, oversample_factor=1.0, oversampled=frozenset())["rare"] >= 5
    assert allocate_sample(sizes, 5000, min_per_stratum=5, oversample_factor=5.0) == sizes
    assert sum(allocate_sample(sizes, 4, min_per_stratum=5, oversample_factor=5.0).values()) == 4


def test_sample_is_seeded_excludes_errors_and_anchors_and_records_probabilities():
    records = _run() + [
        _record("E1", Outcome.CHATBOT_ERROR), _record("J1", Outcome.JUDGE_ERROR), _record("A1", Outcome.CORRECT_ANSWER, anchor=True),
    ]
    options = dict(sample_size=30, min_per_stratum=3, oversample_factor=5.0, canonical_scoring="gap")
    first = draw_sample(records, seed=1, **options)
    again = draw_sample(records, seed=1, **options)
    other = draw_sample(records, seed=2, **options)
    assert [r.question.id for r in first.records] == [r.question.id for r in again.records]
    assert [r.question.id for r in first.records] != [r.question.id for r in other.records]
    sidecar = first.sidecar
    assert sidecar["excluded"] == {"infrastructure_errors": 2, "anchors": 1}
    assert sidecar["population"] == 88 and sidecar["sample_size"] == len(first.records) == 30
    assert set(sidecar["rows"]) == {r.question.id for r in first.records}
    hallucination = sidecar["strata"][HALLUCINATION_STRATUM]
    assert hallucination["probability"] == hallucination["sampled"] / 6
    assert hallucination["probability"] > sidecar["strata"]["outcome:correct_answer"]["probability"]
    assert draw_sample(records, seed=1, **{**options, "canonical_scoring": "include"}).sidecar["population"] == 89
    with pytest.raises(ValueError):
        draw_sample(records, seed=1, **{**options, "oversample_factor": 0.5})


def test_reviewer_file_hides_the_judge_verdict_and_reads_back_in_either_language(tmp_path):
    draw = draw_sample(_run(), sample_size=20, min_per_stratum=2, oversample_factor=5.0, seed=0, canonical_scoring="gap")
    csv_path, sidecar_path, guide_path = write_sample_files(draw, tmp_path, hebrew_columns=True)
    text = csv_path.read_text(encoding="utf-8-sig")
    assert "נימוק" not in text and "outcome:" not in text and "misleading_hallucination" not in text
    assert "סיווג סוקר 1" in text and "סיווג סוקר 2" in text
    assert "misleading_hallucination" in guide_path.read_text(encoding="utf-8")
    assert json.loads(sidecar_path.read_text(encoding="utf-8"))["rows"]

    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["סיווג סוקר 1"] = "הזיה מטעה"
    rows[0]["סיווג סוקר 2"] = " Correct Answer "
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = read_reviews([csv_path])[rows[0]["id"]]
    assert (labels.first, labels.second) == (Outcome.MISLEADING_HALLUCINATION, Outcome.CORRECT_ANSWER)


def test_unknown_outcomes_fail_with_the_row_and_the_allowed_values(tmp_path):
    assert parse_outcome("") is None
    with pytest.raises(ValueError, match="unknown outcome 'maybe'"):
        parse_outcome("maybe")
    with pytest.raises(ValueError, match="chatbot_error"):
        parse_outcome("chatbot_error")
    path = tmp_path / "review.csv"
    path.write_text("id,reviewer_1_outcome\nQ7,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"review.csv row 2 \(Q7\) reviewer_1_outcome"):
        read_reviews([path])


def test_reference_label_prefers_adjudication_and_leaves_disagreement_unresolved():
    a, b = Outcome.CORRECT_ANSWER, Outcome.MISLEADING_HALLUCINATION
    assert HumanLabels(a, a).reference() == (a, "agreed")
    assert HumanLabels(a, b).reference() == (None, "unresolved")
    assert HumanLabels(a, b, adjudicated=b).reference() == (b, "adjudicated")
    assert HumanLabels(first=a).reference() == (a, "single_reviewer")
    assert HumanLabels().reference() == (None, "unlabeled")


def _reviewed(records, draw, judge_is_right):
    """Both reviewers label every sampled row as the judge did, except for the ids in ``judge_is_right`` set False."""
    reviews = {}
    for record in draw.records:
        truth = record.outcome if judge_is_right.get(record.question.id, True) else Outcome.CORRECT_ANSWER
        reviews[record.question.id] = HumanLabels(truth, truth)
    return reviews


def test_perfect_agreement_gives_kappa_one_and_recovers_the_population_rate_by_weighting():
    records = _run()
    draw = draw_sample(records, sample_size=30, min_per_stratum=3, oversample_factor=5.0, seed=3, canonical_scoring="gap")
    report = build_calibration_report(records, draw.sidecar, _reviewed(records, draw, {}))
    assert report["judge_human"]["full_taxonomy"]["sample"]["kappa"] == pytest.approx(1.0)
    assert report["human_human"]["hallucination"]["weighted"]["kappa"] == pytest.approx(1.0)
    estimate = report["estimates"]["hallucination"]
    assert estimate["judge_population_rate"] == pytest.approx(6 / 88)
    assert estimate["human_weighted"]["rate"] == pytest.approx(6 / 88)
    # the sample over-represents hallucinations, which only the weighting corrects
    assert report["judge_human"]["hallucination"]["precision_recall"]["true_positive"] / 30 > 6 / 88
    precision = report["judge_human"]["hallucination"]["precision_recall"]["precision"]["sample"]
    assert precision["rate"] == 1.0 and precision["denominator"] == draw.sidecar["strata"][HALLUCINATION_STRATUM]["sampled"]


def test_a_missed_hallucination_lowers_recall_and_a_false_alarm_lowers_precision():
    records = _run()
    draw = draw_sample(records, sample_size=88, min_per_stratum=0, oversample_factor=1.0, seed=0, canonical_scoring="gap")
    reviews = {}
    for record in draw.records:
        identifier = record.question.id
        truth = record.outcome
        if identifier == "H000":  # the judge called a hallucination that the humans consider correct
            truth = Outcome.CORRECT_ANSWER
        if identifier == "C000":  # a fabrication that only the humans noticed
            truth = Outcome.MISLEADING_HALLUCINATION
        reviews[identifier] = HumanLabels(truth, truth)
    block = build_calibration_report(records, draw.sidecar, reviews)["judge_human"]["hallucination"]["precision_recall"]
    assert (block["true_positive"], block["false_positive"], block["false_negative"], block["true_negative"]) == (5, 1, 1, 81)
    assert block["precision"]["sample"]["rate"] == pytest.approx(5 / 6)
    assert block["recall"]["sample"]["rate"] == pytest.approx(5 / 6)
    low, high = block["recall"]["sample"]["interval_95"]
    assert low < 5 / 6 < high


def test_weights_undo_the_oversampling_when_the_judge_misses_a_common_error():
    records = _run(correct=80, hallucination=4, partial=4)
    draw = draw_sample(records, sample_size=20, min_per_stratum=2, oversample_factor=10.0, seed=5, canonical_scoring="gap")
    reviews = {}
    for record in draw.records:
        wrong = record.outcome == Outcome.CORRECT_ANSWER and record.question.id < "C020"
        truth = Outcome.MISLEADING_HALLUCINATION if wrong else record.outcome
        reviews[record.question.id] = HumanLabels(truth, truth)
    report = build_calibration_report(records, draw.sidecar, reviews)
    recall = report["judge_human"]["hallucination"]["precision_recall"]["recall"]
    assert recall["weighted"]["rate"] < recall["sample"]["rate"]
    assert report["estimates"]["hallucination"]["human_weighted"]["rate"] > report["estimates"]["hallucination"]["judge_population_rate"]


def test_confusion_matrix_unresolved_rows_and_warnings():
    records = _run()
    draw = draw_sample(records, sample_size=20, min_per_stratum=2, oversample_factor=5.0, seed=0, canonical_scoring="gap")
    ids = [record.question.id for record in draw.records if not record.question.id.startswith("P")]
    reviews = {i: HumanLabels(Outcome.CORRECT_ANSWER, Outcome.CORRECT_ANSWER) for i in ids[:10]}
    reviews[ids[10]] = HumanLabels(Outcome.CORRECT_ANSWER, Outcome.MISLEADING_HALLUCINATION)
    report = build_calibration_report(records, draw.sidecar, reviews)
    assert report["sample"]["reference_sources"]["unresolved"] == 1
    assert report["sample"]["reference_sources"]["unlabeled"] == 9
    assert "outcome:partial_too_little" in " ".join(report["warnings"])
    assert report["judge_human"]["rows"] == 10
    matrix = report["judge_human"]["confusion_matrix"]
    assert sum(sum(row) for row in matrix["counts"]) == 10
    assert any("no labeled rows in strata" in warning for warning in report["warnings"])

    with pytest.raises(ValueError, match="not in the sample"):
        build_calibration_report(records, draw.sidecar, {"ZZZ": HumanLabels(Outcome.CORRECT_ANSWER)})
    with pytest.raises(ValueError, match="not in the evaluation run"):
        build_calibration_report(records[:5], draw.sidecar, {})
    assert "no labeled rows" in build_calibration_report(records, draw.sidecar, {})["warnings"][-1]


def test_cli_exports_a_sample_and_merges_the_filled_files(tmp_path):
    random.seed(0)
    settings_path = tmp_path / "config.toml"
    settings_path.write_text("", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    (run / "evaluation_details.jsonl").write_text(
        "".join(record.model_dump_json() + "\n" for record in _run()), encoding="utf-8",
    )
    exported = tmp_path / "calibration"
    assert cli.main([
        "--config", str(settings_path), "calibration-export", "--results", str(run), "--output", str(exported),
        "--sample-size", "25", "--min-per-stratum", "3", "--seed", "4",
    ]) == 0
    sample = exported / "calibration_sample.csv"
    with sample.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 25
    sidecar = json.loads((exported / "calibration_sampling.json").read_text(encoding="utf-8"))
    truth = {r.question.id: r.outcome.value for r in _run()}
    for row in rows:
        row["reviewer_1_outcome"] = row["reviewer_2_outcome"] = truth[row["id"]]
    with sample.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report_dir = tmp_path / "report"
    assert cli.main([
        "--config", str(settings_path), "calibration-merge", "--results", str(run), "--review", str(sample),
        "--output", str(report_dir),
    ]) == 0
    report = json.loads((report_dir / "calibration_report.json").read_text(encoding="utf-8"))
    assert report["sample"]["sampled"] == 25 == sidecar["sample_size"]
    assert report["judge_human"]["full_taxonomy"]["sample"]["kappa"] == pytest.approx(1.0)
    assert "# Judge calibration report" in (report_dir / "calibration_report.md").read_text(encoding="utf-8")
