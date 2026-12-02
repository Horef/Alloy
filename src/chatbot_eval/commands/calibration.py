"""Judge-calibration commands: `calibration-export` draws the sample reviewers fill, `calibration-merge` scores the judge.

Both are offline: they read an evaluation run and calibration files and never call a model.
"""
from __future__ import annotations

import json
import logging

from ..artifacts import RunManifest, input_inventory
from ..calibration import (
    SAMPLING_FILE, build_calibration_report, draw_sample, read_reviews, write_calibration_report, write_sample_files,
)
from ..history import read_evaluation_records

from .common import Command, never

logger = logging.getLogger(__name__)


def _calibration_export(args, settings) -> int:
    records = read_evaluation_records(args.results)
    with RunManifest(
        args.output, command=args.command, settings=settings, inputs=[args.results],
        parameters={
            "sample_size": args.sample_size, "min_per_stratum": args.min_per_stratum,
            "oversample_factor": args.oversample_factor, "seed": args.seed, "hebrew_columns": args.hebrew_columns,
            "canonical_scoring": settings.canonical_scoring,
        },
    ) as manifest:
        draw = draw_sample(
            records, sample_size=args.sample_size, min_per_stratum=args.min_per_stratum,
            oversample_factor=args.oversample_factor, seed=args.seed, canonical_scoring=settings.canonical_scoring,
        )
        csv_path, sidecar_path, guide_path = write_sample_files(draw, args.output, hebrew_columns=args.hebrew_columns)
        manifest.complete(
            record_count=len(records), sampled=len(draw.records), strata=draw.sidecar["strata"],
            outputs=input_inventory([csv_path, sidecar_path, guide_path]),
        )
    strata = ", ".join(
        f"{name} {item['sampled']}/{item['population']}" for name, item in draw.sidecar["strata"].items()
    )
    print(
        f"Sampled {len(draw.records)} of {draw.sidecar['population']} judged rows ({strata}).\n"
        f"Give each reviewer the CSV (the judge's verdicts are not in it): {csv_path}\n"
        f"Guide: {guide_path}\nSampling probabilities, needed by calibration-merge; keep it from the reviewers: {sidecar_path}"
    )
    logger.info("command_completed command=calibration-export sampled=%d output=%s", len(draw.records), args.output)
    return 0


def _calibration_merge(args, settings) -> int:
    records = read_evaluation_records(args.results)
    sampling_path = args.sampling or args.review[0].parent / SAMPLING_FILE
    sidecar = json.loads(sampling_path.read_text(encoding="utf-8"))
    with RunManifest(
        args.output, command=args.command, settings=settings, inputs=[args.results, sampling_path, *args.review],
        parameters={"review_files": len(args.review)},
    ) as manifest:
        report = build_calibration_report(records, sidecar, read_reviews(args.review))
        json_path, markdown_path = write_calibration_report(report, args.output)
        manifest.complete(
            sampled=report["sample"]["sampled"], double_reviewed=report["sample"]["double_reviewed"],
            warnings=report["warnings"], outputs=input_inventory([json_path, markdown_path]),
        )
    print(f"Calibration report: {markdown_path}\nJSON: {json_path}")
    for warning in report["warnings"]:
        print(f"Warning: {warning}")
    logger.info("command_completed command=calibration-merge sampled=%d output=%s", report["sample"]["sampled"], args.output)
    return 0


COMMANDS = {
    "calibration-export": Command(_calibration_export, requires_api_key=never),
    "calibration-merge": Command(_calibration_merge, requires_api_key=never),
}
