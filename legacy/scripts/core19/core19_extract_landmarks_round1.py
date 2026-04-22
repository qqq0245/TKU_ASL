from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mediapipe as mp

from landmarks.core19_extractor import (
    FAILURE_LOG_FIELDS,
    INPUT_MINIMAL,
    OUTPUT_ROOT_DRYRUN,
    RESULT_MANIFEST_FIELDS,
    RETRY_LOG_FIELDS,
    ExtractionConfig,
    get_code_commit,
    load_minimal_input,
    run_sample_with_retries,
    validate_result_row,
)
from landmarks.core19_manifest_writer import write_csv


def load_sample_subset(input_rows: list[dict[str, str]], sample_list_path: Path | None) -> list[dict[str, str]]:
    if sample_list_path is None:
        return input_rows
    with sample_list_path.open(newline="", encoding="utf-8") as f:
        wanted = [row["sample_id"] for row in csv.DictReader(f)]
    lookup = {row["sample_id"]: row for row in input_rows}
    return [lookup[sid] for sid in wanted if sid in lookup]


def main() -> int:
    parser = argparse.ArgumentParser(description="Core19 round1 landmark extraction executor")
    parser.add_argument("--input", default=str(INPUT_MINIMAL))
    parser.add_argument("--sample-list", default="")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT_DRYRUN))
    parser.add_argument("--result-manifest", required=True)
    parser.add_argument("--failure-log", required=True)
    parser.add_argument("--retry-list", required=True)
    args = parser.parse_args()

    rows = load_minimal_input(Path(args.input))
    rows = load_sample_subset(rows, Path(args.sample_list) if args.sample_list else None)

    cfg = ExtractionConfig(
        output_root=Path(args.output_root),
        code_commit=get_code_commit(),
        mediapipe_version=getattr(mp, "__version__", "unknown"),
    )

    result_rows: list[dict[str, str]] = []
    failure_rows: list[dict[str, str]] = []
    retry_rows: list[dict[str, str]] = []

    for sample in rows:
        result_row, sample_retry_rows = run_sample_with_retries(sample, cfg)
        result_rows.append(result_row)
        retry_rows.extend(sample_retry_rows)
        validation_errors = validate_result_row(result_row)
        if result_row["extraction_status"] == "failure" or validation_errors:
            failure_reason = result_row["last_error_type"] if not validation_errors else ";".join(validation_errors)
            failure_rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "gloss": sample["gloss"],
                    "experiment_split": sample["experiment_split"],
                    "local_path": sample["local_path"],
                    "last_error_type": failure_reason,
                    "failure_reason": failure_reason,
                    "retry_count": result_row["retry_count"],
                    "note_tags": result_row["note_tags"],
                }
            )

    write_csv(Path(args.result_manifest), RESULT_MANIFEST_FIELDS, result_rows)
    write_csv(Path(args.failure_log), FAILURE_LOG_FIELDS, failure_rows)
    write_csv(Path(args.retry_list), RETRY_LOG_FIELDS, retry_rows)
    print(Path(args.result_manifest))
    print(Path(args.failure_log))
    print(Path(args.retry_list))
    print(
        f"processed={len(rows)} success={sum(1 for r in result_rows if r['extraction_status']=='success')} "
        f"failure={sum(1 for r in result_rows if r['extraction_status']=='failure')} retry_rows={len(retry_rows)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
