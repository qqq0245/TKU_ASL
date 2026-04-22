from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "final29_data_config.json"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
GLOSS_ALIASES = {"THANKYOU": "THANK-YOU", "THANK_YOU": "THANK-YOU"}


@dataclass
class SourceDef:
    name: str
    root: Path


@dataclass
class ClipInfo:
    clip_id: str
    source: str
    gloss: str
    file_path: str
    usable: bool
    width: int
    height: int
    fps: float
    num_frames: int
    duration_sec: float
    split: str
    notes: str
    is_test_video: bool
    file_size_bytes: int
    md5_prefix: str
    low_resource_class: bool = False


@dataclass
class ExcludedSample:
    clip_id: str
    source: str
    gloss: str
    file_path: str
    reason: str
    notes: str


MANIFEST_FIELDS = [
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
    "is_test_video",
    "file_size_bytes",
    "md5_prefix",
    "low_resource_class",
]


def normalize_gloss(raw: str) -> str:
    token = raw.strip().upper().replace("_", "-")
    key = token.replace("-", "_")
    if key in GLOSS_ALIASES:
        return GLOSS_ALIASES[key]
    return token


def md5_prefix(path: Path, nbytes: int = 8192) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:12]


def probe_video(path: Path, skip_probe: bool) -> dict:
    if skip_probe:
        return {
            "usable": True,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "num_frames": 0,
            "duration_sec": 0.0,
            "notes": "probe_skipped",
        }
    out = {
        "usable": False,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "num_frames": 0,
        "duration_sec": 0.0,
        "notes": "",
    }
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        out["notes"] = "cannot_open"
        cap.release()
        return out
    out["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    out["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    out["fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    out["num_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if out["fps"] > 0 and out["num_frames"] > 0:
        out["duration_sec"] = round(out["num_frames"] / out["fps"], 3)
    ok, _ = cap.read()
    if not ok:
        out["notes"] = "first_frame_unreadable"
        cap.release()
        return out
    if out["num_frames"] > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, out["num_frames"] - 1)
        ok2, _ = cap.read()
        if not ok2:
            out["notes"] = "last_frame_unreadable"
    out["usable"] = True
    cap.release()
    return out


def load_config(path: Path) -> dict:
    default = {
        "manifest_output": "dataset/manifests/final29_manifest.csv",
        "report_prefix": "final29",
        "low_resource_threshold": 15,
        "split": {"seed": 42, "train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15},
        "target_glosses": [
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
        ],
        "dropped_glosses": ["FOOD"],
        "dropped_reason_map": {"FOOD": "dropped_gloss_similarity_conflict"},
        "sources": [],
        "include_self_test_video_dir": "test_video",
    }
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as f:
        loaded = json.load(f)
    merged = {**default, **loaded}
    merged["split"] = {**default["split"], **loaded.get("split", {})}
    return merged


def to_sources(cfg: dict) -> list[SourceDef]:
    out: list[SourceDef] = []
    for item in cfg.get("sources", []):
        root = Path(item["root"])
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        out.append(SourceDef(name=item["name"], root=root))
    return out


def scan_sources(
    sources: list[SourceDef],
    target_glosses: set[str],
    dropped_glosses: set[str],
    dropped_reason_map: dict[str, str],
    skip_probe: bool,
) -> tuple[list[ClipInfo], list[ExcludedSample], int]:
    clips: list[ClipInfo] = []
    excluded: list[ExcludedSample] = []
    scanned_count = 0
    for src in sources:
        if not src.root.exists():
            continue
        for f in sorted(src.root.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in VIDEO_EXTS:
                continue
            scanned_count += 1
            gloss = normalize_gloss(f.parent.name)
            clip_id = f"{src.name}_{gloss}_{f.stem}"
            if gloss in dropped_glosses:
                excluded.append(
                    ExcludedSample(
                        clip_id=clip_id,
                        source=src.name,
                        gloss=gloss,
                        file_path=str(f),
                        reason=dropped_reason_map.get(gloss, "dropped_gloss"),
                        notes="excluded_from_final29",
                    )
                )
                continue
            if gloss not in target_glosses:
                excluded.append(
                    ExcludedSample(
                        clip_id=clip_id,
                        source=src.name,
                        gloss=gloss,
                        file_path=str(f),
                        reason="non_target_gloss",
                        notes="not_in_final29_allowlist",
                    )
                )
                continue
            meta = probe_video(f, skip_probe=skip_probe)
            clips.append(
                ClipInfo(
                    clip_id=clip_id,
                    source=src.name,
                    gloss=gloss,
                    file_path=str(f),
                    usable=bool(meta["usable"]),
                    width=int(meta["width"]),
                    height=int(meta["height"]),
                    fps=float(meta["fps"]),
                    num_frames=int(meta["num_frames"]),
                    duration_sec=float(meta["duration_sec"]),
                    split="",
                    notes=str(meta["notes"]),
                    is_test_video=False,
                    file_size_bytes=f.stat().st_size,
                    md5_prefix=md5_prefix(f),
                )
            )
    return clips, excluded, scanned_count


def scan_self_test(
    self_test_dir: Path,
    target_glosses: set[str],
    dropped_glosses: set[str],
    dropped_reason_map: dict[str, str],
    skip_probe: bool,
) -> tuple[list[ClipInfo], list[ExcludedSample], int]:
    clips: list[ClipInfo] = []
    excluded: list[ExcludedSample] = []
    scanned_count = 0
    if not self_test_dir.exists():
        return clips, excluded, scanned_count
    for f in sorted(self_test_dir.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in VIDEO_EXTS:
            continue
        scanned_count += 1
        stem = f.stem
        gloss_raw = stem.rsplit("_", 1)[0] if "_" in stem else stem
        gloss = normalize_gloss(gloss_raw)
        clip_id = f"SELF_{gloss}_{stem}"
        if gloss in dropped_glosses:
            excluded.append(
                ExcludedSample(
                    clip_id=clip_id,
                    source="SELF_RECORDED",
                    gloss=gloss,
                    file_path=str(f),
                    reason=dropped_reason_map.get(gloss, "dropped_gloss"),
                    notes="self_video_excluded_from_final29",
                )
            )
            continue
        if gloss not in target_glosses:
            excluded.append(
                ExcludedSample(
                    clip_id=clip_id,
                    source="SELF_RECORDED",
                    gloss=gloss,
                    file_path=str(f),
                    reason="non_target_gloss",
                    notes="self_video_not_in_final29_allowlist",
                )
            )
            continue
        meta = probe_video(f, skip_probe=skip_probe)
        clips.append(
            ClipInfo(
                clip_id=clip_id,
                source="SELF_RECORDED",
                gloss=gloss,
                file_path=str(f),
                usable=bool(meta["usable"]),
                width=int(meta["width"]),
                height=int(meta["height"]),
                fps=float(meta["fps"]),
                num_frames=int(meta["num_frames"]),
                duration_sec=float(meta["duration_sec"]),
                split="test_self",
                notes=str(meta["notes"]),
                is_test_video=True,
                file_size_bytes=f.stat().st_size,
                md5_prefix=md5_prefix(f),
            )
        )
    return clips, excluded, scanned_count


def dedup_clips(clips: list[ClipInfo]) -> None:
    seen: dict[str, ClipInfo] = {}
    for c in clips:
        key = f"{c.gloss}|{c.md5_prefix}|{c.file_size_bytes}"
        if key in seen and c.md5_prefix:
            c.usable = False
            c.notes = (c.notes + ";duplicate_of:" + seen[key].clip_id).strip(";")
            c.split = "excluded"
        else:
            seen[key] = c


def assign_splits(clips: list[ClipInfo], seed: int, train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    rng = random.Random(seed)
    by_gloss_source: dict[tuple[str, str], list[ClipInfo]] = {}
    for c in clips:
        if c.is_test_video:
            continue
        if not c.usable:
            c.split = "excluded"
            continue
        by_gloss_source.setdefault((c.gloss, c.source), []).append(c)
    for _, group in by_gloss_source.items():
        rng.shuffle(group)
        n = len(group)
        if n < 3:
            for c in group:
                c.split = "train"
            continue
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1
        n_train = n - n_val - n_test
        if n_train <= 0:
            n_train = 1
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
        for i, c in enumerate(group):
            if i < n_train:
                c.split = "train"
            elif i < n_train + n_val:
                c.split = "val"
            else:
                c.split = "test"


def write_manifest(path: Path, clips: list[ClipInfo]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for c in clips:
            row = asdict(c)
            row["usable"] = "yes" if c.usable else "no"
            row["is_test_video"] = "yes" if c.is_test_video else "no"
            row["low_resource_class"] = "yes" if c.low_resource_class else "no"
            w.writerow({k: row[k] for k in MANIFEST_FIELDS})


def build_reports(
    report_root: Path,
    prefix: str,
    clips: list[ClipInfo],
    excluded: list[ExcludedSample],
    target_glosses: list[str],
    low_resource_threshold: int,
    scanned_count: int,
) -> dict[str, object]:
    report_root.mkdir(parents=True, exist_ok=True)
    usable = [c for c in clips if c.usable]
    unusable = [c for c in clips if not c.usable]
    by_gloss = {g: [] for g in target_glosses}
    for c in usable:
        by_gloss.setdefault(c.gloss, []).append(c)
    gloss_rows = []
    for g in target_glosses:
        gc = by_gloss.get(g, [])
        row = {
            "gloss": g,
            "total_clips": len(gc),
            "train": sum(1 for x in gc if x.split == "train"),
            "val": sum(1 for x in gc if x.split == "val"),
            "test": sum(1 for x in gc if x.split == "test"),
            "test_self": sum(1 for x in gc if x.split == "test_self"),
            "low_resource": "yes" if len(gc) < low_resource_threshold else "no",
        }
        gloss_rows.append(row)
    low_rows = [
        {
            "gloss": r["gloss"],
            "current_usable": r["total_clips"],
            "deficit_to_15": max(0, 15 - int(r["total_clips"])),
            "deficit_to_20": max(0, 20 - int(r["total_clips"])),
        }
        for r in gloss_rows
        if int(r["total_clips"]) < low_resource_threshold
    ]
    low_set = {r["gloss"] for r in low_rows}
    for c in clips:
        c.low_resource_class = c.gloss in low_set
    source_agg: dict[str, dict[str, int]] = {}
    for c in clips:
        source_agg.setdefault(c.source, {"total_clips": 0, "usable_clips": 0, "unusable_clips": 0})
        source_agg[c.source]["total_clips"] += 1
        if c.usable:
            source_agg[c.source]["usable_clips"] += 1
        else:
            source_agg[c.source]["unusable_clips"] += 1
    source_rows = [{"source": s, **vals} for s, vals in sorted(source_agg.items())]
    dataset_row = {
        "scanned_video_files": scanned_count,
        "manifest_total_clips": len(clips),
        "manifest_usable_clips": len(usable),
        "manifest_unusable_clips": len(unusable),
        "target_gloss_count": len(target_glosses),
        "excluded_samples": len(excluded),
    }

    def write_csv(name: str, fieldnames: list[str], rows: list[dict]) -> None:
        with (report_root / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    write_csv(f"{prefix}_dataset_summary.csv", list(dataset_row.keys()), [dataset_row])
    write_csv(
        f"{prefix}_gloss_summary.csv",
        ["gloss", "total_clips", "train", "val", "test", "test_self", "low_resource"],
        gloss_rows,
    )
    write_csv(
        f"{prefix}_source_summary.csv",
        ["source", "total_clips", "usable_clips", "unusable_clips"],
        source_rows,
    )
    write_csv(
        f"{prefix}_low_resource_glosses.csv",
        ["gloss", "current_usable", "deficit_to_15", "deficit_to_20"],
        low_rows,
    )
    write_csv(
        f"{prefix}_excluded_gloss_samples.csv",
        ["clip_id", "source", "gloss", "file_path", "reason", "notes"],
        [asdict(x) for x in excluded],
    )
    return {
        "dataset": dataset_row,
        "gloss_rows": gloss_rows,
        "low_rows": low_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build unified manifest for final29/final30 by config.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    target_glosses = [normalize_gloss(x) for x in cfg.get("target_glosses", [])]
    target_set = set(target_glosses)
    dropped_glosses = {normalize_gloss(x) for x in cfg.get("dropped_glosses", [])}
    dropped_reason_map = {normalize_gloss(k): v for k, v in cfg.get("dropped_reason_map", {}).items()}
    sources = to_sources(cfg)
    split_cfg = cfg.get("split", {})
    low_threshold = int(cfg.get("low_resource_threshold", 15))
    report_prefix = str(cfg.get("report_prefix", "final29"))
    manifest_path = Path(str(cfg.get("manifest_output", "dataset/manifests/final29_manifest.csv")))
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    report_root = PROJECT_ROOT / "reports"

    start = time.time()
    clips, excluded, scanned = scan_sources(
        sources=sources,
        target_glosses=target_set,
        dropped_glosses=dropped_glosses,
        dropped_reason_map=dropped_reason_map,
        skip_probe=args.skip_probe,
    )
    self_dir = PROJECT_ROOT / str(cfg.get("include_self_test_video_dir", "test_video"))
    self_clips, self_excluded, scanned_self = scan_self_test(
        self_test_dir=self_dir,
        target_glosses=target_set,
        dropped_glosses=dropped_glosses,
        dropped_reason_map=dropped_reason_map,
        skip_probe=args.skip_probe,
    )
    clips.extend(self_clips)
    excluded.extend(self_excluded)
    scanned += scanned_self

    dedup_clips(clips)
    assign_splits(
        clips=clips,
        seed=int(split_cfg.get("seed", 42)),
        train_ratio=float(split_cfg.get("train_ratio", 0.7)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
    )

    summary = build_reports(
        report_root=report_root,
        prefix=report_prefix,
        clips=clips,
        excluded=excluded,
        target_glosses=target_glosses,
        low_resource_threshold=low_threshold,
        scanned_count=scanned,
    )
    write_manifest(manifest_path, clips)

    elapsed = round(time.time() - start, 2)
    print(f"manifest={manifest_path}")
    print(f"report_prefix={report_prefix}")
    print(f"scanned={scanned}")
    print(f"total={summary['dataset']['manifest_total_clips']}")
    print(f"usable={summary['dataset']['manifest_usable_clips']}")
    print(f"unusable={summary['dataset']['manifest_unusable_clips']}")
    print(f"excluded={summary['dataset']['excluded_samples']}")
    print(f"elapsed_sec={elapsed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
