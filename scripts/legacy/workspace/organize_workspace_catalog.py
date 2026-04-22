from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "archive" / "workspace_catalog"


SKIP_DIR_NAMES = {
    ".git",
}


FIXED_PATH_PATTERNS = [
    "reports/core9_*",
    "artifacts/core9*",
    "outputs/sequences/core9_v1/**",
    "Core9 v1 訓練與測試自動迭代總規劃 v10.md",
    "AGENTS.md",
    "train_core9_baseline.py",
    "train_core9_strategy_reset.py",
]


FORMAL_RELEASE_PROGRAMS = {
    "demo_llm_sentence.py": (
        "formal_release",
        "llm_demo_launcher",
        "(root)",
        "formal release surface: stable launcher for the live demo",
    ),
    "tools/demo_llm_sentence.py": (
        "formal_release",
        "llm_demo_impl",
        "tools",
        "formal release surface: implementation behind the stable live-demo launcher",
    ),
    "scripts/core9_obs_eval.py": (
        "formal_release",
        "obs_eval",
        "scripts",
        "formal release surface: official OBS or live-equivalent evaluation entrypoint",
    ),
    "tools/run_test_video_ensemble.py": (
        "formal_release",
        "stage2_ensemble_eval",
        "tools",
        "formal release surface: official ensemble evaluator for the current stage2 solution",
    ),
}


RESEARCH_RETAINED_PROGRAMS = {
    "train_core9_baseline.py": (
        "research_retained",
        "baseline_training",
        "(root)",
        "research-retained surface: baseline training entrypoint kept for reproducibility",
    ),
    "train_core9_strategy_reset.py": (
        "research_retained",
        "strategy_reset_training",
        "(root)",
        "research-retained surface: strategy-reset training entrypoint kept for reproducibility",
    ),
    "train_core9_stage2.py": (
        "research_retained",
        "stage2_training",
        "(root)",
        "research-retained surface: stage2 training entrypoint kept for retraining and ablation work",
    ),
    "scripts/core9_export_sequence_v1.py": (
        "research_retained",
        "sequence_export",
        "scripts",
        "research-retained surface: core9 v1 sequence export pipeline",
    ),
    "scripts/core9_sequence_quality_qa.py": (
        "research_retained",
        "sequence_qa",
        "scripts",
        "research-retained surface: core9 sequence quality assurance pipeline",
    ),
    "scripts/review_core9_sequence_spotcheck.py": (
        "research_retained",
        "sequence_spotcheck",
        "scripts",
        "research-retained surface: manual spotcheck helper for core9 sequence review",
    ),
    "tools/run_test_video_stage2.py": (
        "research_retained",
        "stage2_single_eval",
        "tools",
        "research-retained surface: single-model stage2 test-video evaluator",
    ),
    "tools/export_stage2_for_inference.py": (
        "research_retained",
        "stage2_export",
        "tools",
        "research-retained surface: stage2 checkpoint export helper",
    ),
}


ACTIVE_PROGRAMS = FORMAL_RELEASE_PROGRAMS | RESEARCH_RETAINED_PROGRAMS


SUPPORT_PROGRAMS = {
    "scripts/organize_workspace_catalog.py": (
        "active_support",
        "workspace_catalog",
        "scripts",
        "maintains the workspace organization and program inventory indexes",
    ),
    "scripts/build_literature_report.py": (
        "reference_keep",
        "literature_report",
        "scripts",
        "report generation helper retained outside the release-critical path",
    ),
    "train_core9_enhanced.py": (
        "reference_keep",
        "enhanced_training",
        "(root)",
        "historical confusion-repair training entrypoint retained for traceability",
    ),
    "tools/confusion_analysis_suite.py": (
        "reference_keep",
        "confusion_diagnostic",
        "tools",
        "diagnostic tool from the confusion-repair line",
    ),
    "tools/inference_replay_simulator.py": (
        "reference_keep",
        "inference_replay",
        "tools",
        "offline inference sweep used in the confusion-repair line",
    ),
    "tools/run_test_video_batch.py": (
        "reference_keep",
        "batch_video_eval",
        "tools",
        "historic batch evaluator referenced by confusion-repair reports",
    ),
    "tools/stage2_data_audit.py": (
        "reference_keep",
        "stage2_data_audit",
        "tools",
        "stage2 data audit helper retained for reproducibility",
    ),
}


LEGACY_SCRIPT_PREFIXES = {
    "scripts/legacy/core19/": "core19_round1",
    "scripts/legacy/core21/": "core21_round1",
    "scripts/legacy/core6/": "core6_round2",
    "scripts/legacy/wlasl/": "wlasl",
    "scripts/legacy/borderline9/": "borderline9",
}


KEEP_IN_PLACE_PROGRAMS = set(FORMAL_RELEASE_PROGRAMS) | set(RESEARCH_RETAINED_PROGRAMS) | set(SUPPORT_PROGRAMS)


def normalize(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def detect_version_group(rel_posix: str, name: str) -> str:
    lower_rel = rel_posix.lower()
    lower_name = name.lower()

    if lower_rel.startswith(".venv/"):
        return "environment"
    if lower_rel.startswith("__pycache__/") or "/__pycache__/" in lower_rel or lower_name.endswith(".pyc"):
        return "python_cache"
    if lower_rel.startswith("archive/"):
        return "archive_snapshot"
    if lower_rel.startswith("backups/"):
        return "backup_snapshot"
    if lower_rel.startswith("datasets/"):
        return "dataset_source"
    if lower_rel.startswith("outputs/sequences/core9_v1/"):
        return "core9_v1_sequences"
    if lower_rel.startswith("outputs/landmarks/core19_"):
        return "core19_landmarks"
    if lower_rel == "demo_llm_sentence.py" or lower_rel == "tools/demo_llm_sentence.py" or lower_rel.startswith("src/llm_sentence/"):
        return "core9_llm_demo"
    if lower_rel.startswith("scripts/legacy/core19/"):
        return "core19_round1"
    if lower_rel.startswith("scripts/legacy/core21/"):
        return "core21_round1"
    if lower_rel.startswith("scripts/legacy/core6/"):
        return "core6_round2"
    if lower_rel.startswith("scripts/legacy/wlasl/"):
        return "wlasl"
    if lower_rel.startswith("scripts/legacy/borderline9/"):
        return "borderline9"
    if "/stage2_run_" in lower_rel or lower_name.startswith("stage2_") or lower_rel == "train_core9_stage2.py" or lower_rel.startswith("src/training/core9_stage2"):
        return "core9_stage2"
    if lower_rel.startswith("artifacts/core9_enhanced/") or lower_name.startswith("enhanced_") or lower_rel == "train_core9_enhanced.py" or lower_rel.startswith("src/training/core9_enhanced") or lower_rel.startswith("src/data/core9_enhanced"):
        return "core9_enhanced"
    if lower_rel.startswith("artifacts/core9_strategy_reset/"):
        return "core9_strategy_reset"
    if lower_rel.startswith("artifacts/core9_obs_eval/"):
        return "core9_obs_eval"
    if lower_rel.startswith("artifacts/core9/"):
        return "core9_mainline"

    prefix_checks = [
        ("strategy_reset_", "core9_strategy_reset"),
        ("core9_", "core9_mainline"),
        ("core19_", "core19_round1"),
        ("core21_", "core21_round1"),
        ("core6_", "core6_round2"),
        ("demo_v1_", "demo_v1"),
        ("borderline_9_", "borderline9"),
        ("wlasl_", "wlasl"),
    ]
    for prefix, group in prefix_checks:
        if lower_name.startswith(prefix):
            return group

    if lower_rel.startswith("src/"):
        return "source_code"
    if lower_rel.startswith("scripts/"):
        return "scripts_active_surface"
    if lower_rel.startswith("tools/"):
        return "tooling"
    if lower_rel.startswith("reports/"):
        return "reports_misc"
    if lower_rel.startswith("outputs/"):
        return "outputs_misc"
    if lower_rel.startswith("artifacts/"):
        return "artifacts_misc"

    return "misc"


def detect_file_class(rel_posix: str, name: str, suffix: str) -> str:
    lower_rel = rel_posix.lower()
    lower_name = name.lower()
    lower_suffix = suffix.lower()

    if lower_suffix in {".pt", ".pth", ".ckpt"}:
        return "checkpoint"
    if lower_suffix == ".npz":
        return "sequence_npz"
    if lower_suffix in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        return "video"
    if lower_suffix == ".py":
        return "python_source"
    if lower_suffix == ".pyc":
        return "python_cache"
    if lower_suffix == ".json":
        return "config_json"
    if lower_suffix in {".yaml", ".yml", ".toml", ".ini"}:
        return "config_text"
    if lower_suffix == ".md":
        if "summary" in lower_name:
            return "summary_doc"
        if "report" in lower_name:
            return "report_doc"
        if "plan" in lower_name:
            return "plan_doc"
        if "issue" in lower_name:
            return "issue_doc"
        return "markdown_doc"
    if lower_suffix == ".csv":
        if "manifest" in lower_name:
            return "manifest_csv"
        if "metric" in lower_name:
            return "metrics_csv"
        if "confusion" in lower_name:
            return "confusion_csv"
        if "summary" in lower_name:
            return "summary_csv"
        if "log" in lower_name:
            return "log_csv"
        return "table_csv"
    if not lower_suffix:
        return "extensionless"
    if lower_rel.startswith(".venv/"):
        return "environment_file"
    return f"other_{lower_suffix.lstrip('.')}"


def is_program_entry(rel_posix: str, file_class: str) -> bool:
    if file_class != "python_source":
        return False
    return "/" not in rel_posix or rel_posix.startswith("scripts/") or rel_posix.startswith("tools/")


def detect_program_status(rel_posix: str) -> tuple[str, str, str, str]:
    if rel_posix in FORMAL_RELEASE_PROGRAMS:
        return FORMAL_RELEASE_PROGRAMS[rel_posix]
    if rel_posix in RESEARCH_RETAINED_PROGRAMS:
        return RESEARCH_RETAINED_PROGRAMS[rel_posix]
    if rel_posix in SUPPORT_PROGRAMS:
        return SUPPORT_PROGRAMS[rel_posix]
    for prefix, group in LEGACY_SCRIPT_PREFIXES.items():
        if rel_posix.startswith(prefix):
            return (
                "legacy_reference",
                f"{group}_script",
                prefix.rstrip("/"),
                "historical prep or review script moved out of the active script surface",
            )
    if rel_posix.startswith("tools/"):
        return (
            "active_support",
            "tooling",
            "tools",
            "tool retained outside the release-critical path",
        )
    if rel_posix.startswith("scripts/"):
        return (
            "review_needed",
            "script",
            "scripts",
            "script remains outside the legacy buckets and should be reviewed manually if no longer needed",
        )
    return (
        "review_needed",
        "root_program",
        "(root)",
        "root-level program retained in place; review manually before any move",
    )


def detect_usage_bucket(rel_posix: str, file_class: str) -> tuple[str, str]:
    if rel_posix in FORMAL_RELEASE_PROGRAMS:
        return ("formal_release_surface", FORMAL_RELEASE_PROGRAMS[rel_posix][3])
    if rel_posix in RESEARCH_RETAINED_PROGRAMS:
        return ("research_retained_surface", RESEARCH_RETAINED_PROGRAMS[rel_posix][3])
    if rel_posix in SUPPORT_PROGRAMS:
        return (SUPPORT_PROGRAMS[rel_posix][0], SUPPORT_PROGRAMS[rel_posix][3])
    if rel_posix.startswith("scripts/legacy/") or rel_posix.startswith("reports/legacy/"):
        return ("legacy_reference", "historical material separated from the active surface")
    if rel_posix.startswith("archive/") or rel_posix.startswith("backups/"):
        return ("archived_snapshot", "archived or backup snapshot retained for traceability")
    if rel_posix.startswith(".venv/") or "__pycache__/" in rel_posix or rel_posix.endswith(".pyc"):
        return ("generated_or_external", "environment-managed or generated cache file")
    if rel_posix.startswith("src/"):
        return ("active_source_module", "library or application module used by program entrypoints")
    if file_class == "python_source":
        return ("reference_keep", "python source retained for reproducibility or manual review")
    if rel_posix.startswith(("datasets/", "outputs/", "artifacts/", "reports/")):
        return ("data_and_report_asset", "dataset, checkpoint, output, or report artifact")
    return ("workspace_misc", "workspace file retained outside the main program surface")


def detect_move_policy(rel_posix: str) -> tuple[str, str]:
    if any(Path(rel_posix).match(pattern) for pattern in FIXED_PATH_PATTERNS):
        return (
            "keep_in_place",
            "authoritative fixed-path asset; moving may break training/inference/autorun flow",
        )
    if rel_posix in KEEP_IN_PLACE_PROGRAMS:
        return (
            "keep_in_place",
            "current or reference entrypoint intentionally retained at its stable path",
        )
    if rel_posix.startswith("artifacts/core9/"):
        return (
            "keep_in_place",
            "core9 checkpoint lineage should stay stable for reload and report traceability",
        )
    if rel_posix.startswith("artifacts/core9_strategy_reset/"):
        return (
            "keep_in_place",
            "strategy-reset checkpoints and configs are part of the verified release lineage",
        )
    if rel_posix.startswith("artifacts/core9_obs_eval/"):
        return (
            "keep_in_place",
            "OBS inference config is part of the final validated pipeline",
        )
    if rel_posix.startswith("reports/core9_"):
        return (
            "keep_in_place",
            "core9 report path is explicitly referenced by project instructions and automation",
        )
    if rel_posix.startswith("scripts/legacy/"):
        return (
            "already_organized",
            "historical script already moved under scripts/legacy",
        )
    if rel_posix.startswith("archive/"):
        return ("already_organized", "already stored as archive/index material")
    if rel_posix.startswith("backups/"):
        return ("keep_in_place", "backup snapshot should remain immutable")
    if rel_posix.startswith(".venv/") or "__pycache__/" in rel_posix or rel_posix.endswith(".pyc"):
        return ("optional_cleanup", "generated environment/cache file")
    if rel_posix.startswith("reports/"):
        return ("index_only", "flat report layout is useful for existing scripts; classify through catalog")
    return ("review_for_move", "not explicitly protected; can be moved manually after path audit")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | int]] = []
    program_rows: list[dict[str, str]] = []
    version_stats: dict[str, Counter] = defaultdict(Counter)
    top_level_stats: Counter = Counter()
    file_class_stats: Counter = Counter()
    usage_stats: Counter = Counter()
    program_status_stats: Counter = Counter()

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_posix = normalize(path)
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue

        version_group = detect_version_group(rel_posix, path.name)
        file_class = detect_file_class(rel_posix, path.name, path.suffix)
        usage_bucket, usage_reason = detect_usage_bucket(rel_posix, file_class)
        move_policy, move_reason = detect_move_policy(rel_posix)
        top_level = rel_posix.split("/", 1)[0] if "/" in rel_posix else "(root)"
        size_bytes = path.stat().st_size

        rows.append(
            {
                "relative_path": rel_posix,
                "top_level_dir": top_level,
                "version_group": version_group,
                "file_class": file_class,
                "extension": path.suffix.lower(),
                "size_bytes": size_bytes,
                "usage_bucket": usage_bucket,
                "usage_reason": usage_reason,
                "move_policy": move_policy,
                "move_reason": move_reason,
            }
        )

        version_stats[version_group]["file_count"] += 1
        version_stats[version_group]["total_bytes"] += size_bytes
        top_level_stats[top_level] += 1
        file_class_stats[file_class] += 1
        usage_stats[usage_bucket] += 1

        if is_program_entry(rel_posix, file_class):
            program_status, program_role, suggested_home, program_note = detect_program_status(rel_posix)
            program_rows.append(
                {
                    "relative_path": rel_posix,
                    "version_group": version_group,
                    "program_status": program_status,
                    "program_role": program_role,
                    "suggested_home": suggested_home,
                    "move_policy": move_policy,
                    "usage_note": program_note,
                }
            )
            program_status_stats[program_status] += 1

    rows.sort(key=lambda item: str(item["relative_path"]))
    program_rows.sort(key=lambda item: item["relative_path"])

    workspace_csv = OUTPUT_DIR / "workspace_file_index.csv"
    with workspace_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "relative_path",
                "top_level_dir",
                "version_group",
                "file_class",
                "extension",
                "size_bytes",
                "usage_bucket",
                "usage_reason",
                "move_policy",
                "move_reason",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    version_csv = OUTPUT_DIR / "version_summary.csv"
    with version_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["version_group", "file_count", "total_bytes"])
        for version_group, stats in sorted(
            version_stats.items(),
            key=lambda item: (-item[1]["file_count"], item[0]),
        ):
            writer.writerow([version_group, stats["file_count"], stats["total_bytes"]])

    top_level_csv = OUTPUT_DIR / "top_level_summary.csv"
    with top_level_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["top_level_dir", "file_count"])
        for name, count in sorted(top_level_stats.items(), key=lambda item: (-item[1], item[0])):
            writer.writerow([name, count])

    file_class_csv = OUTPUT_DIR / "file_class_summary.csv"
    with file_class_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file_class", "file_count"])
        for name, count in sorted(file_class_stats.items(), key=lambda item: (-item[1], item[0])):
            writer.writerow([name, count])

    usage_csv = OUTPUT_DIR / "usage_summary.csv"
    with usage_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["usage_bucket", "file_count"])
        for name, count in sorted(usage_stats.items(), key=lambda item: (-item[1], item[0])):
            writer.writerow([name, count])

    program_inventory_csv = OUTPUT_DIR / "program_inventory.csv"
    with program_inventory_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "relative_path",
                "version_group",
                "program_status",
                "program_role",
                "suggested_home",
                "move_policy",
                "usage_note",
            ],
        )
        writer.writeheader()
        writer.writerows(program_rows)

    program_status_csv = OUTPUT_DIR / "program_status_summary.csv"
    with program_status_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["program_status", "file_count"])
        for name, count in sorted(program_status_stats.items(), key=lambda item: (-item[1], item[0])):
            writer.writerow([name, count])

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formal_release_rows = [row for row in program_rows if row["program_status"] == "formal_release"]
    research_retained_rows = [row for row in program_rows if row["program_status"] == "research_retained"]
    support_program_rows = [row for row in program_rows if row["program_status"] in {"active_support", "reference_keep"}]
    legacy_program_rows = [row for row in program_rows if row["program_status"] == "legacy_reference"]

    md_lines = [
        "# Workspace Organization Map",
        "",
        f"- Generated at: `{generated_at}`",
        f"- Workspace root: `{ROOT}`",
        f"- Indexed files: `{len(rows)}`",
        f"- Program entrypoints indexed: `{len(program_rows)}`",
        f"- Formal release entrypoints: `{len(formal_release_rows)}`",
        f"- Research-retained entrypoints: `{len(research_retained_rows)}`",
        "",
        "## Organization Rule",
        "",
        "- `core9` mainline files stay in their original paths because the training and autorun documents explicitly reference those locations.",
        "- `outputs/sequences/core9_v1/**` remains untouched because it is a locked baseline artifact.",
        "- `archive/versions/**` is treated as the human-readable version shelf.",
        "- `archive/workspace_catalog/**` is the cross-project lookup layer for version, file-type, and program-surface classification.",
        "- The active surface is now split into a formal release layer and a research-retained layer so the final presentation path stays narrow.",
        "- `scripts/legacy/**` now holds historical dataset-prep and review scripts that are not part of the current active script surface.",
        "",
        "## Top-Level Areas",
        "",
    ]
    for name, count in sorted(top_level_stats.items(), key=lambda item: (-item[1], item[0])):
        md_lines.append(f"- `{name}`: {count} files")

    md_lines.extend(
        [
            "",
            "## Version Groups",
            "",
        ]
    )
    for version_group, stats in sorted(version_stats.items(), key=lambda item: (-item[1]["file_count"], item[0])):
        md_lines.append(
            f"- `{version_group}`: {stats['file_count']} files, {stats['total_bytes']} bytes"
        )

    md_lines.extend(
        [
            "",
            "## File Classes",
            "",
        ]
    )
    for file_class, count in sorted(file_class_stats.items(), key=lambda item: (-item[1], item[0]))[:20]:
        md_lines.append(f"- `{file_class}`: {count} files")

    md_lines.extend(
        [
            "",
            "## Usage Buckets",
            "",
        ]
    )
    for usage_bucket, count in sorted(usage_stats.items(), key=lambda item: (-item[1], item[0])):
        md_lines.append(f"- `{usage_bucket}`: {count} files")

    md_lines.extend(
        [
            "",
            "## Formal Release Surface (正式發表版)",
            "",
        ]
    )
    for row in formal_release_rows:
        md_lines.append(f"- `{row['relative_path']}` — {row['usage_note']}")

    md_lines.extend(
        [
            "",
            "## Research Retained Surface (研究保留版)",
            "",
        ]
    )
    for row in research_retained_rows:
        md_lines.append(f"- `{row['relative_path']}` — {row['usage_note']}")

    md_lines.extend(
        [
            "",
            "## Supporting And Reference Entry Points",
            "",
        ]
    )
    for row in support_program_rows:
        md_lines.append(f"- `{row['relative_path']}` — {row['usage_note']}")

    md_lines.extend(
        [
            "",
            "## Legacy Scripts Moved Out Of The Active Surface",
            "",
        ]
    )
    for row in legacy_program_rows:
        md_lines.append(f"- `{row['relative_path']}`")

    md_lines.extend(
        [
            "",
            "## Recommended Human Browsing Order",
            "",
            "1. `archive/README.md`",
            "2. `archive/versions/version_index.md`",
            "3. `archive/workspace_catalog/folder_organization.md`",
            "4. `archive/workspace_catalog/program_inventory.md`",
            "5. `archive/workspace_catalog/workspace_file_index.csv`",
            "",
            "## Safe Cleanup Candidates",
            "",
            "- Python cache directories: `__pycache__/` and `*.pyc`",
            "- Environment-managed files inside `.venv/` should be ignored, not reorganized with project artifacts",
            "- Flat files in `reports/` should be browsed through the catalog unless a script audit confirms they can be moved",
        ]
    )

    (OUTPUT_DIR / "folder_organization.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    program_md_lines = [
        "# Program Inventory",
        "",
        f"- Generated at: `{generated_at}`",
        f"- Program entrypoints indexed: `{len(program_rows)}`",
        f"- Formal release entrypoints: `{len(formal_release_rows)}`",
        f"- Research-retained entrypoints: `{len(research_retained_rows)}`",
        "",
        "## Formal Release Surface (正式發表版)",
        "",
    ]
    for row in formal_release_rows:
        program_md_lines.append(f"- `{row['relative_path']}` — {row['usage_note']}")

    program_md_lines.extend(
        [
            "",
            "## Research Retained Surface (研究保留版)",
            "",
        ]
    )
    for row in research_retained_rows:
        program_md_lines.append(f"- `{row['relative_path']}` — {row['usage_note']}")

    program_md_lines.extend(
        [
            "",
            "## Active Support And Reference Keep",
            "",
        ]
    )
    for row in support_program_rows:
        program_md_lines.append(f"- `{row['relative_path']}` — {row['usage_note']}")

    program_md_lines.extend(
        [
            "",
            "## Legacy Reference",
            "",
        ]
    )
    for row in legacy_program_rows:
        program_md_lines.append(f"- `{row['relative_path']}` — {row['usage_note']}")

    review_rows = [row for row in program_rows if row["program_status"] == "review_needed"]
    if review_rows:
        program_md_lines.extend(
            [
                "",
                "## Review Needed",
                "",
            ]
        )
        for row in review_rows:
            program_md_lines.append(f"- `{row['relative_path']}` — {row['usage_note']}")

    (OUTPUT_DIR / "program_inventory.md").write_text("\n".join(program_md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
