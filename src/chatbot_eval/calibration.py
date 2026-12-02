"""Judge calibration against human review: a stratified sample to review twice, then agreement and weighted estimates.

`draw_sample` picks the rows of an evaluation run for human review. Strata are the judge's outcomes plus
the rows it was unsure about (`votes_disagree`, `requires_verification`, claims overturned by the second
pass); the rare strata, hallucination above all, are oversampled, and every stratum keeps a floor so each
is seen. `write_sample_files` writes what the reviewers receive (judge verdict, strata and flags hidden;
two reviewer columns and one for adjudication) and the sidecar that records the sampling probabilities.
`build_calibration_report` reads the filled files back and computes, for the full outcome taxonomy and the
binary hallucination and success targets, human-human and judge-human Cohen's kappa, a confusion matrix,
precision and recall with Wilson intervals, and population estimates weighted by inverse sampling
probability. Weighted intervals use the effective sample size and are approximate. Offline: no model call.
"""
from __future__ import annotations

import csv
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .apportion import apportion
from .artifacts import atomic_write_text
from .io import safe_csv_value, staged_text_file
from .labels import EXPECTED_BEHAVIOR_HEBREW, OUTCOME_HEBREW
from .models import EvaluationRecord, Outcome
from .report import PIPELINE_SUCCESS
from .review import flatten_quotes, flatten_sources
from .stats import cohen_kappa, effective_sample_size, weighted_rate, wilson_interval

SAMPLE_CSV = "calibration_sample.csv"
SAMPLING_FILE = "calibration_sampling.json"
GUIDE_FILE = "calibration_guide.md"
REPORT_JSON = "calibration_report.json"
REPORT_MD = "calibration_report.md"

ERROR_OUTCOMES = frozenset({Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR})
# What a reviewer can answer: the judge's taxonomy without the two infrastructure errors.
HUMAN_OUTCOMES = [outcome for outcome in Outcome if outcome not in ERROR_OUTCOMES]
HALLUCINATION_STRATUM = f"outcome:{Outcome.MISLEADING_HALLUCINATION.value}"
# Rare strata that decide the safety claim; they get `oversample_factor` times their share of the sample.
OVERSAMPLED_STRATA = frozenset({HALLUCINATION_STRATUM, "overturned", "votes_disagree", "requires_verification"})

# Binary targets scored next to the full taxonomy: name -> whether an outcome is positive.
TARGETS: dict[str, Callable[[Outcome], bool]] = {
    "hallucination": lambda outcome: outcome == Outcome.MISLEADING_HALLUCINATION,
    "success": lambda outcome: outcome in PIPELINE_SUCCESS,
}

READ_ONLY_COLUMNS = (
    "id", "topic", "question", "expected_answer", "expected_behavior", "chatbot_answer",
    "sources_readable", "supporting_quotes_readable",
)
OUTCOME_COLUMNS = ("reviewer_1_outcome", "reviewer_2_outcome", "adjudicated_outcome")
SAMPLE_COLUMNS = (
    *READ_ONLY_COLUMNS, "reviewer_1_outcome", "reviewer_1_notes", "reviewer_2_outcome", "reviewer_2_notes",
    "adjudicated_outcome",
)
HEBREW_COLUMN_LABELS = {
    "id": "id",
    "topic": "נושא",
    "question": "שאלה",
    "expected_answer": "תשובה צפויה",
    "expected_behavior": "התנהגות מצופה",
    "chatbot_answer": "תשובת הצ׳אטבוט",
    "sources_readable": "מקורות (לקריאה בלבד)",
    "supporting_quotes_readable": "ציטוטים תומכים (לקריאה בלבד)",
    "reviewer_1_outcome": "סיווג סוקר 1",
    "reviewer_1_notes": "הערות סוקר 1",
    "reviewer_2_outcome": "סיווג סוקר 2",
    "reviewer_2_notes": "הערות סוקר 2",
    "adjudicated_outcome": "סיווג מכריע (אם הסוקרים נחלקו)",
}
_HEBREW_TO_CANONICAL = {label: key for key, label in HEBREW_COLUMN_LABELS.items()}


# --- sampling -------------------------------------------------------------------------------------

def stratum_of(record: EvaluationRecord) -> str:
    """The one stratum a judged row belongs to; the first rule that matches wins."""
    scores = record.scores
    if record.outcome == Outcome.MISLEADING_HALLUCINATION:
        return HALLUCINATION_STRATUM
    if scores is not None:
        if any(item.verdict != "contradicts" for item in scores.false_claim_verifications):
            return "overturned"
        if scores.votes_disagree:
            return "votes_disagree"
        if scores.requires_verification:
            return "requires_verification"
    return f"outcome:{record.outcome.value}"


def allocate_sample(
    sizes: dict[str, int], total: int, *, min_per_stratum: int, oversample_factor: float,
    oversampled: frozenset[str] = OVERSAMPLED_STRATA,
) -> dict[str, int]:
    """Rows to draw per stratum: a floor for every stratum, the rest in proportion to size times boost.

    A stratum never gets more than it has; what a small stratum cannot take goes to the others. When the
    floors alone exceed ``total`` they are scaled down in proportion.
    """
    if total >= sum(sizes.values()):
        return dict(sizes)
    floors = {name: min(size, min_per_stratum) for name, size in sizes.items()}
    if sum(floors.values()) >= total:
        scale = total / sum(floors.values())
        return apportion({name: floor * scale for name, floor in floors.items()}, total)
    drawn = dict(floors)
    remaining = total - sum(drawn.values())
    boosts = {name: size * (oversample_factor if name in oversampled else 1.0) for name, size in sizes.items()}
    active = {name for name in sizes if sizes[name] > drawn[name]}
    while remaining > 0 and active:
        boost_total = sum(boosts[name] for name in active)
        shares = {name: remaining * boosts[name] / boost_total for name in sorted(active)}
        full = [name for name in shares if shares[name] >= sizes[name] - drawn[name]]
        if full:
            for name in full:
                remaining -= sizes[name] - drawn[name]
                drawn[name] = sizes[name]
                active.discard(name)
            continue
        for name, extra in apportion(shares, remaining).items():
            drawn[name] += extra
        remaining = 0
    return drawn


@dataclass
class SampleDraw:
    """The rows chosen for review (in a shuffled order that does not reveal the strata) and the sidecar."""

    records: list[EvaluationRecord]
    sidecar: dict


def draw_sample(
    records: list[EvaluationRecord], *, sample_size: int, min_per_stratum: int, oversample_factor: float,
    seed: int, canonical_scoring: str,
) -> SampleDraw:
    """Stratified sample of the judged rows of one run; ``canonical_scoring`` decides about anchors as in the report."""
    if sample_size < 1 or min_per_stratum < 0 or oversample_factor < 1:
        raise ValueError("sample size must be at least 1, the stratum floor not negative, the oversample factor at least 1")
    excluded = Counter()
    eligible: list[EvaluationRecord] = []
    for record in records:
        if record.outcome in ERROR_OUTCOMES:
            excluded["infrastructure_errors"] += 1
        elif record.question.anchor and canonical_scoring != "include":
            excluded["anchors"] += 1
        else:
            eligible.append(record)
    if not eligible:
        raise ValueError("The run has no judged rows to sample")
    by_stratum: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for record in eligible:
        by_stratum[stratum_of(record)].append(record)
    sizes = {name: len(rows) for name, rows in sorted(by_stratum.items())}
    counts = allocate_sample(
        sizes, min(sample_size, len(eligible)), min_per_stratum=min_per_stratum, oversample_factor=oversample_factor,
    )
    rng = random.Random(seed)
    chosen: list[tuple[str, EvaluationRecord]] = []
    for name in sizes:
        ordered = sorted(by_stratum[name], key=lambda record: record.question.id)
        chosen.extend((name, record) for record in rng.sample(ordered, counts[name]))
    chosen.sort(key=lambda item: item[1].question.id)
    rng.shuffle(chosen)
    sidecar = {
        "version": 1, "seed": seed, "sample_size": len(chosen), "requested_sample_size": sample_size,
        "min_per_stratum": min_per_stratum, "oversample_factor": oversample_factor,
        "records_total": len(records), "population": len(eligible), "excluded": dict(excluded),
        "population_outcomes": dict(Counter(record.outcome.value for record in eligible)),
        "strata": {
            name: {
                "population": sizes[name], "sampled": counts[name],
                "probability": counts[name] / sizes[name], "oversampled": name in OVERSAMPLED_STRATA,
            }
            for name in sizes
        },
        "rows": {record.question.id: name for name, record in chosen},
    }
    return SampleDraw([record for _, record in chosen], sidecar)


def _sample_row(record: EvaluationRecord) -> dict:
    question = record.question
    return {
        "id": question.id,
        "topic": question.topic,
        "question": question.question,
        "expected_answer": question.expected_answer,
        "expected_behavior": EXPECTED_BEHAVIOR_HEBREW[question.expected_behavior],
        "chatbot_answer": record.result.answer,
        "sources_readable": flatten_sources(question),
        "supporting_quotes_readable": flatten_quotes(question),
    }


def _guide(hebrew_columns: bool) -> str:
    lines = [
        "# Calibration review guide", "",
        f"Fill `{SAMPLE_CSV}` independently, one reviewer per outcome column pair; do not look at the judge's "
        "verdicts or at the other reviewer's column. Use one of the outcome codes below (or its Hebrew label) "
        "for the chatbot answer. The third outcome column is only for rows where the two reviewers differ.", "",
        "| Outcome code | Hebrew label |", "|---|---|",
        *(f"| `{outcome.value}` | {OUTCOME_HEBREW[outcome]} |" for outcome in HUMAN_OUTCOMES), "",
        "Reviewers may leave a row empty when unsure; empty rows are left out of the statistics.",
    ]
    if hebrew_columns:
        lines += ["", "The CSV headers are in Hebrew; `calibration-merge` reads either language."]
    return "\n".join(lines) + "\n"


def write_sample_files(draw: SampleDraw, output_dir: Path, *, hebrew_columns: bool) -> tuple[Path, Path, Path]:
    """Write the reviewer CSV, the sampling sidecar and the guide; returns their paths in that order."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path, sidecar_path, guide_path = output_dir / SAMPLE_CSV, output_dir / SAMPLING_FILE, output_dir / GUIDE_FILE
    fieldnames = [HEBREW_COLUMN_LABELS[key] for key in SAMPLE_COLUMNS] if hebrew_columns else list(SAMPLE_COLUMNS)
    with staged_text_file(csv_path, encoding="utf-8-sig", newline="") as (handle, temporary):
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in draw.records:
            row = {key: safe_csv_value(value) for key, value in _sample_row(record).items()}
            row.update({key: "" for key in SAMPLE_COLUMNS if key not in row})
            writer.writerow({(HEBREW_COLUMN_LABELS[key] if hebrew_columns else key): value for key, value in row.items()})
        handle.flush()
        os.fsync(handle.fileno())
        os.replace(temporary, csv_path)
    atomic_write_text(sidecar_path, json.dumps(draw.sidecar, ensure_ascii=False, indent=2))
    atomic_write_text(guide_path, _guide(hebrew_columns))
    return csv_path, sidecar_path, guide_path


# --- reading the reviews --------------------------------------------------------------------------

_OUTCOME_BY_TEXT = {
    **{outcome.value: outcome for outcome in HUMAN_OUTCOMES},
    **{OUTCOME_HEBREW[outcome]: outcome for outcome in HUMAN_OUTCOMES},
}


def parse_outcome(text: str) -> Outcome | None:
    """An outcome from a reviewer's cell (code or Hebrew label); None for an empty cell, ValueError otherwise."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return None
    outcome = _OUTCOME_BY_TEXT.get(cleaned) or _OUTCOME_BY_TEXT.get(cleaned.casefold().replace(" ", "_"))
    if outcome is None:
        raise ValueError(f"unknown outcome {cleaned!r}; use one of: {', '.join(o.value for o in HUMAN_OUTCOMES)}")
    return outcome


@dataclass
class HumanLabels:
    """What the humans said about one sampled row."""

    first: Outcome | None = None
    second: Outcome | None = None
    adjudicated: Outcome | None = None

    def reference(self) -> tuple[Outcome | None, str]:
        """The label the judge is compared with, and where it came from."""
        if self.adjudicated is not None:
            return self.adjudicated, "adjudicated"
        if self.first is not None and self.second is not None:
            return (self.first, "agreed") if self.first == self.second else (None, "unresolved")
        sole = self.first or self.second
        return (sole, "single_reviewer") if sole is not None else (None, "unlabeled")


def read_reviews(paths: Iterable[Path]) -> dict[str, HumanLabels]:
    """Human labels by question id from one or more filled sample files; files are combined cell by cell."""
    labels: dict[str, HumanLabels] = {}
    fields = {"reviewer_1_outcome": "first", "reviewer_2_outcome": "second", "adjudicated_outcome": "adjudicated"}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = {header: _HEBREW_TO_CANONICAL.get(header.strip(), header.strip()) for header in reader.fieldnames or []}
            if "id" not in headers.values():
                raise ValueError(f"{path.name}: the 'id' column is missing")
            for number, raw in enumerate(reader, 2):
                row = {headers[key]: value for key, value in raw.items() if key in headers}
                identifier = (row.get("id") or "").strip()
                if not identifier:
                    raise ValueError(f"{path.name} row {number}: missing id")
                entry = labels.setdefault(identifier, HumanLabels())
                for column, attribute in fields.items():
                    try:
                        outcome = parse_outcome(row.get(column, ""))
                    except ValueError as exc:
                        raise ValueError(f"{path.name} row {number} ({identifier}) {column}: {exc}") from exc
                    current = getattr(entry, attribute)
                    if outcome is not None and current is not None and current != outcome:
                        raise ValueError(f"{identifier}: {column} differs between the review files")
                    if outcome is not None:
                        setattr(entry, attribute, outcome)
    return labels


# --- statistics -----------------------------------------------------------------------------------

def _stratum_weights(strata: list[str], populations: dict[str, int]) -> list[float]:
    """Inverse sampling probability per row: the stratum's population over the rows analysed in it."""
    analysed = Counter(strata)
    return [populations[name] / analysed[name] for name in strata]


def _agreement(first: list, second: list, weights: list[float]) -> dict:
    return {"sample": cohen_kappa(first, second), "weighted": cohen_kappa(first, second, weights)}


def _agreement_block(first: list[Outcome], second: list[Outcome], weights: list[float]) -> dict:
    return {
        "full_taxonomy": _agreement([o.value for o in first], [o.value for o in second], weights),
        **{
            name: _agreement([positive(o) for o in first], [positive(o) for o in second], weights)
            for name, positive in TARGETS.items()
        },
    }


def _rate_with_interval(hits: int, total: int) -> dict:
    return {
        "numerator": hits, "denominator": total, "rate": hits / total if total else None,
        "interval_95": wilson_interval(hits, total),
    }


def _precision_recall(
    judge: list[bool], human: list[bool], weights: list[float],
) -> dict:
    """Precision (of the judge's positives) and recall (of the humans' positives), unweighted and weighted."""
    pairs = list(zip(judge, human, weights))
    block = {
        "true_positive": sum(j and h for j, h, _ in pairs), "false_positive": sum(j and not h for j, h, _ in pairs),
        "false_negative": sum(h and not j for j, h, _ in pairs), "true_negative": sum(not j and not h for j, h, _ in pairs),
    }
    for name, given, wanted in (("precision", 0, 1), ("recall", 1, 0)):
        rows = [(j, h, w) for j, h, w in pairs if (j, h)[given]]
        hits = sum((j, h)[wanted] for j, h, _ in rows)
        block[name] = {
            "sample": _rate_with_interval(hits, len(rows)),
            "weighted": weighted_rate([(j, h)[wanted] for j, h, _ in rows], [w for *_, w in rows]),
        }
    return block


def _judge_human_block(judge: list[Outcome], human: list[Outcome], weights: list[float]) -> dict:
    labels = [outcome.value for outcome in Outcome if outcome in set(judge) | set(human)]
    index = {label: position for position, label in enumerate(labels)}
    counts = [[0] * len(labels) for _ in labels]
    weighted = [[0.0] * len(labels) for _ in labels]
    for j, h, weight in zip(judge, human, weights):
        counts[index[j.value]][index[h.value]] += 1
        weighted[index[j.value]][index[h.value]] += weight
    block = {
        **_agreement_block(judge, human, weights),
        "confusion_matrix": {"labels": labels, "counts": counts, "weighted": weighted},
    }
    for name, positive in TARGETS.items():
        block[name]["precision_recall"] = _precision_recall(
            [positive(o) for o in judge], [positive(o) for o in human], weights,
        )
    return block


def build_calibration_report(
    records: list[EvaluationRecord], sidecar: dict, reviews: dict[str, HumanLabels],
) -> dict:
    """Agreement statistics and weighted estimates from the run, its sampling sidecar and the filled reviews."""
    sampled = sidecar["rows"]
    populations = {name: item["population"] for name, item in sidecar["strata"].items()}
    outside = sorted(set(reviews) - set(sampled))
    if outside:
        raise ValueError(f"{len(outside)} reviewed ids are not in the sample (first: {outside[0]}); wrong sampling file or run?")
    by_id = {record.question.id: record for record in records}
    missing = sorted(set(sampled) - set(by_id))
    if missing:
        raise ValueError(f"{len(missing)} sampled ids are not in the evaluation run (first: {missing[0]}); wrong --run?")
    warnings: list[str] = []
    changed = [i for i in sampled if by_id[i].outcome in ERROR_OUTCOMES or stratum_of(by_id[i]) != sampled[i]]
    if changed:
        warnings.append(f"{len(changed)} sampled rows no longer fall in their sampled stratum in this run (first: {changed[0]}); the run differs from the one sampled")

    sources = Counter()
    reference: dict[str, Outcome] = {}
    for identifier in sampled:
        label, source = reviews.get(identifier, HumanLabels()).reference()
        sources[source] += 1
        if label is not None:
            reference[identifier] = label
    double = [i for i in sampled if i in reviews and reviews[i].first is not None and reviews[i].second is not None]

    report: dict = {
        "sample": {
            "sampled": len(sampled), "population": sidecar["population"], "excluded": sidecar["excluded"],
            "reference_sources": {key: sources[key] for key in ("adjudicated", "agreed", "single_reviewer", "unresolved", "unlabeled")},
            "double_reviewed": len(double),
        },
        "strata": {},
    }
    judged = [i for i in sampled if i in reference]
    for name, item in sidecar["strata"].items():
        in_stratum = [i for i in judged if sampled[i] == name]
        report["strata"][name] = {
            "population": item["population"], "sampled": item["sampled"], "analysed": len(in_stratum),
            "probability": item["probability"], "oversampled": item["oversampled"],
        }
    uncovered = [name for name, item in report["strata"].items() if item["analysed"] == 0 and item["population"] > 0]
    if uncovered:
        share = sum(populations[name] for name in uncovered) / sidecar["population"]
        warnings.append(f"no labeled rows in strata {', '.join(uncovered)} ({share:.1%} of the population): estimates leave them out")

    if double:
        report["human_human"] = {
            "rows": len(double),
            **_agreement_block(
                [reviews[i].first for i in double], [reviews[i].second for i in double],
                _stratum_weights([sampled[i] for i in double], populations),
            ),
        }
    if judged:
        weights = _stratum_weights([sampled[i] for i in judged], populations)
        judge_outcomes = [by_id[i].outcome for i in judged]
        human_outcomes = [reference[i] for i in judged]
        report["judge_human"] = {"rows": len(judged), **_judge_human_block(judge_outcomes, human_outcomes, weights)}
        report["estimates"] = {
            name: {
                "judge_population_rate": sum(
                    count for outcome, count in sidecar["population_outcomes"].items() if positive(Outcome(outcome))
                ) / sidecar["population"],
                "human_weighted": weighted_rate([positive(o) for o in human_outcomes], weights),
                "judge_on_sample_weighted": weighted_rate([positive(o) for o in judge_outcomes], weights),
                "effective_n": effective_sample_size(weights),
            }
            for name, positive in TARGETS.items()
        }
    else:
        warnings.append("no labeled rows yet: only the sampling summary is available")
    report["warnings"] = warnings
    return report


# --- rendering ------------------------------------------------------------------------------------

def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _interval(interval: list[float] | None) -> str:
    return "" if interval is None else f" [{interval[0]:.1%}, {interval[1]:.1%}]"


def _kappa_cell(result: dict) -> str:
    if result["kappa"] is None:
        return "undefined"
    interval = result["interval_95"]
    return f"{result['kappa']:.2f}" + ("" if interval is None else f" [{interval[0]:.2f}, {interval[1]:.2f}]")


def _kappa_table(block: dict) -> list[str]:
    lines = ["| Target | Kappa (sample) | Kappa (weighted) | Observed agreement (sample) |", "|---|---|---|---|"]
    for name in ("full_taxonomy", *TARGETS):
        pair = block[name]
        lines.append(
            f"| {name} | {_kappa_cell(pair['sample'])} | {_kappa_cell(pair['weighted'])} | {_pct(pair['sample']['observed_agreement'])} |"
        )
    return lines


def render_calibration_markdown(report: dict) -> str:
    """The Markdown view of `build_calibration_report`'s result."""
    sample = report["sample"]
    lines = [
        "# Judge calibration report", "",
        f"{sample['sampled']} rows were sampled from {sample['population']} judged rows "
        f"(excluded: {', '.join(f'{count} {name}' for name, count in sample['excluded'].items()) or 'none'}); "
        f"{sample['double_reviewed']} were labeled by both reviewers. Human reference labels: "
        + ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in sample["reference_sources"].items()) + ".", "",
        "Weighted columns weight each row by the inverse of its stratum's sampling probability, so they estimate "
        "the whole run; their intervals use the effective sample size and are approximate. Kappa intervals use "
        "the large-sample standard error.", "",
        "## Strata", "", "| Stratum | Population | Sampled | Analysed | Probability |", "|---|---|---|---|---|",
        *(f"| {name} | {item['population']} | {item['sampled']} | {item['analysed']} | {item['probability']:.2f}{' (oversampled)' if item['oversampled'] else ''} |"
          for name, item in report["strata"].items()), "",
    ]
    if "human_human" in report:
        lines += [f"## Human-human agreement ({report['human_human']['rows']} rows)", "", *_kappa_table(report["human_human"]), ""]
    if "judge_human" in report:
        block = report["judge_human"]
        lines += [f"## Judge-human agreement ({block['rows']} rows)", "", *_kappa_table(block), ""]
        for name in TARGETS:
            stats = block[name]["precision_recall"]
            lines += [
                f"### {name}: judge against the human label", "",
                f"Confusion (sample): TP {stats['true_positive']}, FP {stats['false_positive']}, "
                f"FN {stats['false_negative']}, TN {stats['true_negative']}.", "",
                "| Measure | Sample | Weighted estimate |", "|---|---|---|",
            ]
            for measure in ("precision", "recall"):
                raw, weighted = stats[measure]["sample"], stats[measure]["weighted"]
                lines.append(
                    f"| {measure} | {_pct(raw['rate'])}{_interval(raw['interval_95'])} ({raw['numerator']}/{raw['denominator']}) "
                    f"| {_pct(weighted['rate'])}{_interval(weighted['interval_95'])} |"
                )
            estimate = report["estimates"][name]
            human = estimate["human_weighted"]
            lines += [
                "", f"Judge rate over the run: {_pct(estimate['judge_population_rate'])}; "
                f"human-label estimate: {_pct(human['rate'])}{_interval(human['interval_95'])}.", "",
            ]
        matrix = block["confusion_matrix"]
        lines += [
            "### Confusion matrix (rows: judge, columns: human; sample counts)", "",
            "| judge \\ human | " + " | ".join(matrix["labels"]) + " |", "|---|" + "---|" * len(matrix["labels"]),
            *(f"| {label} | " + " | ".join(str(value) for value in row) + " |" for label, row in zip(matrix["labels"], matrix["counts"])), "",
        ]
    if report["warnings"]:
        lines += ["## Warnings", "", *(f"- {warning}" for warning in report["warnings"]), ""]
    return "\n".join(lines)


def write_calibration_report(report: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, markdown_path = output_dir / REPORT_JSON, output_dir / REPORT_MD
    atomic_write_text(json_path, json.dumps(report, ensure_ascii=False, indent=2))
    atomic_write_text(markdown_path, render_calibration_markdown(report))
    return json_path, markdown_path
