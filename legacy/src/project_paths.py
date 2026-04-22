from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_VIDEO_BUCKET = "TKU_ASL_test"
LEGACY_PROJECT_ROOTS = (
    Path(r"E:\TKU_ASL_test"),
    Path(r"e:\TKU_ASL_test"),
)
SHARED_VIDEOS_DIR = PROJECT_ROOT.parent / "videos" / PROJECT_VIDEO_BUCKET
LOCAL_VIDEOS_DIR = PROJECT_ROOT / "videos"
VIDEOS_DIR = SHARED_VIDEOS_DIR
TRAIN_VIDEOS_DIR = SHARED_VIDEOS_DIR
TEST_VIDEOS_DIR = SHARED_VIDEOS_DIR / "test_video"
LOCAL_TRAIN_VIDEOS_DIR = LOCAL_VIDEOS_DIR / "train"
LOCAL_TEST_VIDEOS_DIR = LOCAL_VIDEOS_DIR / "test"
LEGACY_TEST_VIDEO_DIR = PROJECT_ROOT / "test_video"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_GENERIC_VIDEO_DIRS = {
    "videos",
    "video",
    "train",
    "test",
    "raw",
    "raw_videos",
    "root_captures",
    "test_assets",
    "captures",
}
_RELOCATED_VIDEO_PREFIXES = (
    (Path("test_video"), SHARED_VIDEOS_DIR / "test_video"),
    (Path("videos") / "test", SHARED_VIDEOS_DIR / "test_video"),
    (Path("videos") / "train", SHARED_VIDEOS_DIR),
    (Path("datasets") / "wlasl" / "videos" / "final30", SHARED_VIDEOS_DIR / "datasets" / "wlasl" / "videos" / "final30"),
    (Path("datasets") / "core6_round2", SHARED_VIDEOS_DIR / "datasets" / "core6_round2"),
    (Path("datasets") / "core21_cross_dataset", SHARED_VIDEOS_DIR / "datasets" / "core21_cross_dataset"),
)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _map_project_root(path: Path) -> Path:
    if not path.is_absolute():
        return path

    normalized = os.path.normcase(str(path))
    for legacy_root in (*LEGACY_PROJECT_ROOTS, PROJECT_ROOT):
        legacy_norm = os.path.normcase(str(legacy_root))
        if normalized == legacy_norm:
            return PROJECT_ROOT
        if normalized.startswith(legacy_norm + os.sep):
            relative = Path(os.path.relpath(str(path), str(legacy_root)))
            return PROJECT_ROOT / relative
    return path


def _candidate_video_roots() -> tuple[Path, ...]:
    return (
        TEST_VIDEOS_DIR,
        TRAIN_VIDEOS_DIR,
        LOCAL_TEST_VIDEOS_DIR,
        LOCAL_TRAIN_VIDEOS_DIR,
        LEGACY_TEST_VIDEO_DIR,
    )


def _remap_relocated_video_path(path: Path) -> Path | None:
    for prefix, target_root in _RELOCATED_VIDEO_PREFIXES:
        if path.is_absolute() and _is_relative_to(path, PROJECT_ROOT / prefix):
            relative = path.relative_to(PROJECT_ROOT / prefix)
            candidate = target_root / relative
            if candidate.exists():
                return candidate
        if not path.is_absolute() and _is_relative_to(path, prefix):
            relative = path.relative_to(prefix)
            candidate = target_root / relative
            if candidate.exists():
                return candidate
    return None


@lru_cache(maxsize=1)
def _video_name_index() -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for root in _candidate_video_roots():
        if not root.exists():
            continue
        for candidate in root.rglob("*"):
            if not candidate.is_file() or candidate.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            index.setdefault(candidate.name.lower(), []).append(candidate)
    return index


def _find_relocated_video(path: Path) -> Path | None:
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return None
    candidates = _video_name_index().get(path.name.lower(), [])
    if not candidates:
        return None
    label = infer_label_from_video_path(path).lower()
    for candidate in candidates:
        if candidate.parent.name.lower() == label:
            return candidate
    return candidates[0]


def resolve_legacy_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    mapped_path = _map_project_root(path)

    if mapped_path.exists():
        return mapped_path

    remapped_video = _remap_relocated_video_path(mapped_path)
    if remapped_video is not None:
        return remapped_video

    relocated_by_name = _find_relocated_video(mapped_path)
    if relocated_by_name is not None:
        return relocated_by_name

    return mapped_path


def normalize_path_fields(row: dict[str, str]) -> dict[str, str]:
    normalized = dict(row)
    for key, value in row.items():
        text = str(value).strip()
        if not text:
            continue
        if key.endswith("_path") or key in {"manifest_path", "default_manifest_path"}:
            normalized[key] = str(resolve_legacy_path(text))
    return normalized


def preferred_test_video_dir() -> Path:
    for candidate in (TEST_VIDEOS_DIR, LOCAL_TEST_VIDEOS_DIR, LEGACY_TEST_VIDEO_DIR):
        if candidate.exists():
            return candidate
    return TEST_VIDEOS_DIR


def collect_video_files(root: str | Path) -> list[Path]:
    root_path = resolve_legacy_path(root)
    if root_path.is_file():
        return [root_path] if root_path.suffix.lower() in VIDEO_EXTENSIONS else []
    if not root_path.exists():
        return []
    return sorted(path for path in root_path.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)


def infer_label_from_video_path(path_like: str | Path) -> str:
    path = Path(path_like)
    parent_name = path.parent.name.strip()
    if parent_name and parent_name.lower() not in _GENERIC_VIDEO_DIRS:
        label = parent_name
    else:
        label = path.stem.split("_", 1)[0]
    return label.replace("-", "_").strip().upper()