"""Build a hygienic video manifest for final30 ASL clips.

Required manifest columns:
clip_id, source, gloss, file_path, usable, width, height,
fps, num_frames, duration_sec, split, notes
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

FINAL30 = {
    "EAT",
    "DRINK",
    "HELP",
    "GIVE",
    "WORK",
    "STUDY",
    "LEARN",
    "LIKE",
    "TEACHER",
    "STUDENT",
    "MOTHER",
    "FATHER",
    "FRIEND",
    "YOU",
    "SCHOOL",
    "HOME",
    "WATER",
    "FOOD",
    "BOOK",
    "CAR",
    "HELLO",
    "SORRY",
    "PLEASE",
    "THANK-YOU",
    "YES",
    "NO",
    "FINE",
    "FAMILY",
    "WANT",
    "GO",
}

GLOSS_ALIASES = {
    "THANKYOU": "THANK-YOU",
    "THANK_YOU": "THANK-YOU",
    "THANK-YOU": "THANK-YOU",
}

POLLUTION_TOKENS = {
    "tmp",
    "temp",
    "cache",
    "downloads",
    "download",
    "tmp_dl",
    "tmp-dl",
    "html",
    "export",
}

DOMAIN_LIKE_RE = re.compile(r"(www|http|com|net|org|io|weebly|wordpress|blogspot)", re.IGNORECASE)

REQUIRED_FIELDS = [
    "clip_id",
    "source",
    "gloss",
    "file_path",
    "usable",
    "width",
    "height",
    "fps",
    "num_frames",
    "duration_sec",
    "split",
    "notes",
]


@dataclass
class SourceRoot:
    source: str
    root: Path


@dataclass
class ManifestRow:
    clip_id: str
    source: str
    gloss: str
    file_path: str
    usable: str
    width: int
    height: int
    fps: float
    num_frames: int
    duration_sec: float
    split: str
    notes: str


@dataclass
class IgnoredRow:
    source: str
    file_path: str
    raw_gloss: str
    normalized_gloss: str
    reason: str


def log_append(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def normalize_gloss(raw: str) -> str:
    g = raw.strip().upper()
    g = g.replace("_", "-")
    g = re.sub(r"[^A-Z\-]", "", g)
    key = g.replace("-", "_")
    if key in GLOSS_ALIASES:
        return GLOSS_ALIASES[key]
    if g in GLOSS_ALIASES:
        return GLOSS_ALIASES[g]
    return g


def is_hidden_path(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def has_pollution_token(path: Path) -> bool:
    lowered_parts = [p.lower() for p in path.parts]
    return any(p in POLLUTION_TOKENS for p in lowered_parts)


def looks_like_domain(text: str) -> bool:
    return bool(DOMAIN_LIKE_RE.search(text))


def infer_split(path: Path) -> str:
    tokens = [p.lower() for p in path.parts]
    if "test_video" in tokens:
        return "test_self"
    if "train_dev" in tokens:
        return "train_dev"
    if "train" in tokens:
        return "train"
    if "val" in tokens:
        return "val"
    if "test" in tokens:
        return "test"
    return "unassigned"


def build_clip_id(source: str, gloss: str, file_path: Path, root: Path) -> str:
    rel = str(file_path.relative_to(root)).replace("\\", "/")
    short_hash = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]
    return f"{source}_{gloss}_{short_hash}"


def probe_video(path: Path, enable_probe: bool) -> tuple[bool, int, int, float, int, float, str]:
    if not enable_probe:
        return True, 0, 0, 0.0, 0, 0.0, "probe_disabled"

    try:
        import cv2  # type: ignore
    except Exception:
        return True, 0, 0, 0.0, 0, 0.0, "probe_skipped_no_cv2"

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False, 0, 0, 0.0, 0, 0.0, "cannot_open"

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = round((num_frames / fps), 3) if fps > 0 and num_frames > 0 else 0.0

    ok, _ = cap.read()
    cap.release()
    if not ok:
        return False, width, height, fps, num_frames, duration_sec, "first_frame_unreadable"

    return True, width, height, fps, num_frames, duration_sec, ""


def discover_source_roots(root: Path) -> list[SourceRoot]:
    candidates = [
        SourceRoot("WLASL", root / "videos" / "TKU_ASL_test" / "datasets" / "wlasl" / "videos" / "final30"),
        SourceRoot("CORE6", root / "videos" / "TKU_ASL_test" / "datasets" / "core6_round2" / "hf_zahid"),
        SourceRoot("ASLLVD", root / "videos" / "TKU_ASL_test" / "datasets" / "core21_cross_dataset" / "asllvd_bu"),
        SourceRoot("CORE21", root / "videos" / "TKU_ASL_test" / "datasets" / "core21_cross_dataset" / "hf_zahid"),
        SourceRoot("WLASL", root / "datasets" / "wlasl" / "videos" / "final30"),
        SourceRoot("CORE6", root / "datasets" / "core6_round2" / "hf_zahid"),
        SourceRoot("ASLLVD", root / "datasets" / "core21_cross_dataset" / "asllvd_bu"),
        SourceRoot("CORE21", root / "datasets" / "core21_cross_dataset" / "hf_zahid"),
        SourceRoot("SELF_RECORDED", root / "test_video"),
        SourceRoot("SELF_RECORDED", root / "videos" / "TKU_ASL_test" / "test_video"),
    ]

    unique: dict[tuple[str, str], SourceRoot] = {}
    for c in candidates:
        key = (c.source, str(c.root.resolve()))
        unique[key] = c

    return [c for c in unique.values() if c.root.exists()]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_summaries(report_dir: Path, manifest_rows: list[ManifestRow]) -> tuple[int, int, int, list[dict], int]:
    total = len(manifest_rows)
    usable = sum(1 for r in manifest_rows if r.usable == "yes")
    unusable = total - usable

    dataset_summary_rows = [
        {
            "total_clips": total,
            "usable_clips": usable,
            "unusable_clips": unusable,
            "unique_sources": len(sorted({r.source for r in manifest_rows})),
            "unique_glosses": len(sorted({r.gloss for r in manifest_rows})),
        }
    ]
    write_csv(
        report_dir / "dataset_summary.csv",
        ["total_clips", "usable_clips", "unusable_clips", "unique_sources", "unique_glosses"],
        dataset_summary_rows,
    )

    source_rows = []
    by_source: dict[str, list[ManifestRow]] = {}
    for r in manifest_rows:
        by_source.setdefault(r.source, []).append(r)
    for src in sorted(by_source):
        rows = by_source[src]
        src_usable = sum(1 for x in rows if x.usable == "yes")
        source_rows.append(
            {
                "source": src,
                "total_clips": len(rows),
                "usable_clips": src_usable,
                "unusable_clips": len(rows) - src_usable,
            }
        )
    write_csv(report_dir / "source_summary.csv", ["source", "total_clips", "usable_clips", "unusable_clips"], source_rows)

    gloss_rows = []
    by_gloss: dict[str, list[ManifestRow]] = {}
    for r in manifest_rows:
        by_gloss.setdefault(r.gloss, []).append(r)
    for gloss in sorted(FINAL30):
        rows = by_gloss.get(gloss, [])
        gl_usable = sum(1 for x in rows if x.usable == "yes")
        gloss_rows.append(
            {
                "gloss": gloss,
                "total_clips": len(rows),
                "usable_clips": gl_usable,
                "unusable_clips": len(rows) - gl_usable,
                "low_resource": "yes" if gl_usable < 15 else "no",
            }
        )
    write_csv(
        report_dir / "gloss_summary.csv",
        ["gloss", "total_clips", "usable_clips", "unusable_clips", "low_resource"],
        gloss_rows,
    )

    unusable_rows = [
        {
            "clip_id": r.clip_id,
            "source": r.source,
            "gloss": r.gloss,
            "file_path": r.file_path,
            "notes": r.notes,
        }
        for r in manifest_rows
        if r.usable != "yes"
    ]
    write_csv(report_dir / "unusable_clips.csv", ["clip_id", "source", "gloss", "file_path", "notes"], unusable_rows)

    low_resource_count = sum(1 for r in gloss_rows if r["low_resource"] == "yes")
    return total, usable, unusable, gloss_rows, low_resource_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Build hygienic ASL final30 manifest")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Project root")
    parser.add_argument("--output", type=Path, default=Path("reports/phase1_manifest.csv"), help="Manifest CSV path")
    parser.add_argument("--log-file", type=Path, default=Path("reports/phase1_manifest_build.log"), help="Internal log path")
    parser.add_argument("--no-probe", action="store_true", help="Do not probe video metadata")
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else (root / args.output)
    log_file = args.log_file if args.log_file.is_absolute() else (root / args.log_file)
    report_dir = output.parent
    enable_probe = not args.no_probe

    log_append(log_file, "=== phase1b-fix manifest build start ===")
    log_append(log_file, f"root={root}")
    log_append(log_file, f"output={output}")
    log_append(log_file, f"probe_enabled={enable_probe}")

    source_roots = discover_source_roots(root)
    log_append(log_file, f"source_roots_count={len(source_roots)}")
    for sr in source_roots:
        log_append(log_file, f"source_root={sr.source}:{sr.root}")

    manifest_rows: list[ManifestRow] = []
    ignored_rows: list[IgnoredRow] = []

    scanned_files = 0
    for sr in source_roots:
        for p in sr.root.rglob("*"):
            if is_hidden_path(p):
                continue
            if p.is_dir():
                continue
            if p.suffix.lower() not in VIDEO_EXTS:
                continue
            if has_pollution_token(p):
                ignored_rows.append(IgnoredRow(sr.source, str(p), p.parent.name, "", "pollution_path"))
                continue

            scanned_files += 1
            raw_gloss = p.parent.name.strip()
            normalized_gloss = normalize_gloss(raw_gloss)

            if not normalized_gloss:
                ignored_rows.append(IgnoredRow(sr.source, str(p), raw_gloss, normalized_gloss, "empty_gloss"))
                continue
            if looks_like_domain(raw_gloss) or looks_like_domain(normalized_gloss):
                ignored_rows.append(IgnoredRow(sr.source, str(p), raw_gloss, normalized_gloss, "domain_like_gloss"))
                continue
            if normalized_gloss not in FINAL30:
                ignored_rows.append(IgnoredRow(sr.source, str(p), raw_gloss, normalized_gloss, "non_final30_gloss"))
                continue

            usable, width, height, fps, num_frames, duration_sec, note = probe_video(p, enable_probe)
            clip_id = build_clip_id(sr.source, normalized_gloss, p, root)
            manifest_rows.append(
                ManifestRow(
                    clip_id=clip_id,
                    source=sr.source,
                    gloss=normalized_gloss,
                    file_path=str(p),
                    usable="yes" if usable else "no",
                    width=width,
                    height=height,
                    fps=round(fps, 3),
                    num_frames=num_frames,
                    duration_sec=round(duration_sec, 3),
                    split=infer_split(p),
                    notes=note,
                )
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, REQUIRED_FIELDS, [r.__dict__ for r in manifest_rows])

    ignored_csv = report_dir / "ignored_glosses.csv"
    write_csv(
        ignored_csv,
        ["source", "file_path", "raw_gloss", "normalized_gloss", "reason"],
        [r.__dict__ for r in ignored_rows],
    )

    total, usable, unusable, gloss_rows, low_resource_count = make_summaries(report_dir, manifest_rows)

    ignored_reason_counts = Counter(r.reason for r in ignored_rows)
    illegal_gloss_present = sorted(
        {
            g
            for g in {r.gloss for r in manifest_rows}
            if g not in FINAL30 or not g
        }
    )
    empty_gloss_present = any((not r.gloss) for r in manifest_rows)

    hygiene_report = report_dir / "manifest_hygiene_report.md"
    report_lines = [
        "# Manifest Hygiene Report",
        "",
        "- Date: 2026-04-07",
        "- Audit: not executed",
        "",
        "## Scan Control",
        "",
        f"- source_roots_used: {len(source_roots)}",
        f"- scanned_video_files_before_filter: {scanned_files}",
        f"- manifest_rows_after_filter: {total}",
        f"- ignored_rows: {len(ignored_rows)}",
        "",
        "## Hygiene Rules",
        "",
        "- explicit source roots only",
        "- final30 allowlist only (after normalization)",
        "- hidden path excluded",
        "- tmp/temp/cache/download/html-export style path excluded",
        "- domain-like gloss names excluded",
        "",
        "## Checks",
        "",
        f"- only_final30_gloss: {'yes' if not illegal_gloss_present else 'no'}",
        f"- empty_gloss_present: {'yes' if empty_gloss_present else 'no'}",
        f"- total_clips: {total}",
        f"- usable_clips: {usable}",
        f"- unusable_clips: {unusable}",
        f"- low_resource_gloss_count(<15 usable): {low_resource_count}",
        "",
        "## Ignored Reason Counts",
        "",
    ]
    if ignored_reason_counts:
        for reason, count in sorted(ignored_reason_counts.items()):
            report_lines.append(f"- {reason}: {count}")
    else:
        report_lines.append("- none")

    hygiene_report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    log_append(log_file, f"scanned_files={scanned_files}")
    log_append(log_file, f"manifest_rows={total}")
    log_append(log_file, f"usable={usable}")
    log_append(log_file, f"unusable={unusable}")
    log_append(log_file, f"ignored={len(ignored_rows)}")
    log_append(log_file, f"illegal_gloss_present={illegal_gloss_present}")
    log_append(log_file, f"empty_gloss_present={empty_gloss_present}")
    log_append(log_file, "=== phase1b-fix manifest build done ===")

    print(f"Manifest written: {output}")
    print(f"Rows: {total} (usable={usable}, unusable={unusable})")
    print(f"Ignored rows: {len(ignored_rows)}")
    print(f"Hygiene report: {hygiene_report}")
    print(f"Internal log: {log_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
