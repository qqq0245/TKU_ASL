import csv
import json
import random
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
from yt_dlp import YoutubeDL


FINAL_WORDS = [
    "YOU",
    "MOTHER",
    "FATHER",
    "TEACHER",
    "STUDENT",
    "FRIEND",
    "FAMILY",
    "LIKE",
    "WANT",
    "GO",
    "EAT",
    "DRINK",
    "HELP",
    "LEARN",
    "STUDY",
    "WORK",
    "SCHOOL",
    "BOOK",
    "HOME",
    "WATER",
    "FOOD",
    "CAR",
    "HELLO",
    "THANK-YOU",
    "YES",
    "NO",
    "PLEASE",
    "SORRY",
    "FINE",
    "GIVE",
]

ROOT = Path(__file__).resolve().parents[3]
METADATA_PATH = ROOT / "datasets" / "wlasl" / "metadata" / "WLASL_v0.3.json"
RAW_ROOT = ROOT / "datasets" / "wlasl" / "raw" / "final30"
RAW_VIDEO_DIR = RAW_ROOT / "raw_videos"
MANIFEST_DIR = RAW_ROOT / "manifests"
LOG_DIR = RAW_ROOT / "logs"
CLIP_DIR = ROOT / "datasets" / "wlasl" / "videos" / "final30"
REPORT_DIR = ROOT / "reports" / "legacy" / "wlasl"

INSTANCE_MANIFEST = MANIFEST_DIR / "wlasl_final30_instances.csv"
RAW_MANIFEST = MANIFEST_DIR / "wlasl_final30_raw_sources.csv"
INSTANCE_STATUS = LOG_DIR / "wlasl_final30_instance_status.csv"
RAW_STATUS = LOG_DIR / "wlasl_final30_raw_status.csv"
STATS_CSV = REPORT_DIR / "wlasl_final30_download_stats.csv"
SAMPLE_CSV = REPORT_DIR / "wlasl_final30_manual_audit_samples.csv"
SUMMARY_MD = REPORT_DIR / "wlasl_final30_download_report.md"

SMALL_FILE_BYTES = 20 * 1024
MIN_VALID_FRAMES = 3
DEFAULT_TIMEOUT = 45
RANDOM_SEED = 30


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def ensure_dirs() -> None:
    for path in [RAW_VIDEO_DIR, MANIFEST_DIR, LOG_DIR, CLIP_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_metadata():
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_instance_rows(data):
    lookup = {norm(item["gloss"]): item for item in data}
    rows = []
    for requested_gloss in FINAL_WORDS:
        key = norm(requested_gloss)
        if key not in lookup:
            raise KeyError(f"Missing gloss in WLASL metadata: {requested_gloss}")
        item = lookup[key]
        actual_gloss = item["gloss"]
        for inst in item["instances"]:
            url = inst["url"]
            parsed = urllib.parse.urlparse(url)
            host = parsed.netloc.lower()
            url_key = youtube_key(url) if is_youtube(url) else url
            rows.append(
                {
                    "requested_gloss": requested_gloss,
                    "wlasl_gloss": actual_gloss,
                    "video_id": str(inst["video_id"]),
                    "url": url,
                    "url_key": url_key,
                    "host": host,
                    "source": inst["source"],
                    "split": inst["split"],
                    "signer_id": str(inst["signer_id"]),
                    "variation_id": str(inst["variation_id"]),
                    "fps": str(inst["fps"]),
                    "frame_start": str(inst["frame_start"]),
                    "frame_end": str(inst["frame_end"]),
                    "bbox": json.dumps(inst["bbox"], ensure_ascii=True),
                }
            )
    return rows


def build_raw_rows(instance_rows):
    by_key = {}
    for row in instance_rows:
        key = row["url_key"]
        if key not in by_key:
            by_key[key] = {
                "url_key": key,
                "url": row["url"],
                "host": row["host"],
                "source": row["source"],
                "is_youtube": "yes" if is_youtube(row["url"]) else "no",
            }
    return list(by_key.values())


def write_csv(path: Path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def youtube_key(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.lower() == "youtu.be":
        return parsed.path.strip("/")
    if parsed.query:
        qs = urllib.parse.parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
    return url.rsplit("=", 1)[-1]


def is_youtube(url: str) -> bool:
    host = urllib.parse.urlparse(url).netloc.lower()
    return "youtube.com" in host or host == "youtu.be"


def safe_name(value: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "_", value.lower()).strip("_")


def raw_target_stub(raw_row):
    if raw_row["is_youtube"] == "yes":
        return RAW_VIDEO_DIR / "youtube" / raw_row["url_key"]
    host_dir = safe_name(raw_row["host"] or raw_row["source"] or "other")
    filename = safe_name(raw_row["url_key"])
    return RAW_VIDEO_DIR / host_dir / filename


def clip_target(instance_row):
    gloss_dir = CLIP_DIR / safe_name(instance_row["wlasl_gloss"])
    gloss_dir.mkdir(parents=True, exist_ok=True)
    return gloss_dir / f"{instance_row['video_id']}.mp4"


def ssl_context_for(url: str):
    if "aslsignbank.haskins.yale.edu" in url:
        return ssl._create_unverified_context()
    return None


def url_headers(url: str):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0 Safari/537.36"
        ),
        "Accept": "*/*",
    }
    if "aslpro.com" in url:
        headers["Referer"] = "http://www.aslpro.com/cgi-bin/aslpro/aslpro.cgi"
    elif "signingsavvy.com" in url:
        headers["Referer"] = "https://www.signingsavvy.com/"
    return headers


def existing_file_for_stub(stub: Path):
    if stub.exists() and stub.is_file():
        return stub
    parent = stub.parent
    if not parent.exists():
        return None
    matches = sorted(parent.glob(stub.name + ".*"))
    return matches[0] if matches else None


def download_with_urllib(url: str, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers=url_headers(url))
    context = ssl_context_for(url)
    with urllib.request.urlopen(request, timeout=DEFAULT_TIMEOUT, context=context) as response:
        content_type = response.headers.get("Content-Type", "")
        extension = guess_extension(url, content_type)
        final_path = target.with_suffix(extension)
        with final_path.open("wb") as f:
            shutil.copyfileobj(response, f)
        return final_path, content_type


def guess_extension(url: str, content_type: str):
    lower_ct = content_type.lower()
    parsed_path = urllib.parse.urlparse(url).path.lower()
    if parsed_path.endswith(".swf") or "flash" in lower_ct:
        return ".swf"
    if parsed_path.endswith(".mov") or "quicktime" in lower_ct:
        return ".mov"
    if parsed_path.endswith(".webm") or "webm" in lower_ct:
        return ".webm"
    if parsed_path.endswith(".mkv") or "matroska" in lower_ct:
        return ".mkv"
    return ".mp4"


def download_with_ytdlp(url: str, target_stub: Path):
    target_stub.parent.mkdir(parents=True, exist_ok=True)
    output_template = str(target_stub) + ".%(ext)s"
    ydl_opts = {
        "outtmpl": output_template,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": "mp4/bestvideo+bestaudio/best",
        "merge_output_format": "mp4",
        "retries": 2,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        file_path = ydl.prepare_filename(info)
        ext = info.get("ext")
        if ext:
            candidate = target_stub.with_suffix(f".{ext}")
            if candidate.exists():
                file_path = str(candidate)
        merged = target_stub.with_suffix(".mp4")
        if merged.exists():
            file_path = str(merged)
        return Path(file_path), info.get("webpage_url") or url


def convert_swf_to_mp4(src_path: Path):
    dst_path = src_path.with_suffix(".mp4")
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        str(dst_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg swf conversion failed")
    return dst_path


def download_raw_sources(raw_rows):
    raw_results = {}
    for raw_row in raw_rows:
        target_stub = raw_target_stub(raw_row)
        existing = existing_file_for_stub(target_stub)
        record = {
            "url_key": raw_row["url_key"],
            "url": raw_row["url"],
            "host": raw_row["host"],
            "source": raw_row["source"],
            "is_youtube": raw_row["is_youtube"],
            "status": "",
            "content_type": "",
            "local_path": "",
            "error": "",
            "downloaded_at": "",
        }
        try:
            if existing and existing.stat().st_size > 0:
                local_path = existing
                status = "existing"
            elif raw_row["is_youtube"] == "yes":
                local_path, _ = download_with_ytdlp(raw_row["url"], target_stub)
                status = "downloaded"
            else:
                local_path, content_type = download_with_urllib(raw_row["url"], target_stub)
                status = "downloaded"
                record["content_type"] = content_type
            record["local_path"] = str(local_path)
            record["status"] = status
            record["downloaded_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        except Exception as exc:
            record["status"] = "bad_url"
            record["error"] = f"{type(exc).__name__}: {exc}"
        raw_results[raw_row["url_key"]] = record
    return raw_results


def copy_clip(src_path: Path, dst_path: Path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path
    shutil.copyfile(src_path, dst_path)
    return dst_path


def extract_youtube_clip(src_path: Path, dst_path: Path, start_frame: int, end_frame: int, fps: float):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError("cannot open raw video")

    writer = None
    frame_index = 0
    written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index >= start_frame and (end_frame < 0 or frame_index <= end_frame):
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(dst_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps or 25.0,
                        (width, height),
                    )
                writer.write(frame)
                written += 1
            if end_frame >= 0 and frame_index > end_frame:
                break
            frame_index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if written == 0:
        raise RuntimeError("no frames written for youtube clip")
    return dst_path


def validate_video(path: Path):
    if not path.exists():
        return "missing_file", 0, 0.0, 0
    size_bytes = path.stat().st_size
    if size_bytes < SMALL_FILE_BYTES:
        return "file_too_small", 0, 0.0, size_bytes

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return "cannot_open", 0, 0.0, size_bytes

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    prop_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    decoded_frames = 0
    first_read_ok = False
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        first_read_ok = True
        decoded_frames += 1
    cap.release()

    if not first_read_ok or decoded_frames == 0:
        return "cannot_open", decoded_frames, fps, size_bytes
    if decoded_frames < MIN_VALID_FRAMES:
        return "duration_abnormal", decoded_frames, fps, size_bytes
    if prop_frames > 0 and decoded_frames + 2 < prop_frames:
        return "corrupt_or_missing_frames", decoded_frames, fps, size_bytes
    return "valid", decoded_frames, fps, size_bytes


def process_instances(instance_rows, raw_results):
    instance_results = []
    for row in instance_rows:
        clip_path = clip_target(row)
        raw_record = raw_results.get(row["url_key"])
        result = dict(row)
        result["raw_status"] = raw_record["status"] if raw_record else "missing_raw_record"
        result["raw_local_path"] = raw_record["local_path"] if raw_record else ""
        result["clip_local_path"] = str(clip_path)
        result["downloaded"] = "no"
        result["validation_status"] = "missing_file"
        result["decoded_frames"] = "0"
        result["measured_fps"] = "0"
        result["file_size_bytes"] = "0"
        result["error"] = ""

        try:
            if not raw_record or raw_record["status"] == "bad_url":
                result["error"] = raw_record["error"] if raw_record else "raw record missing"
                result["validation_status"] = "bad_url"
            else:
                src_path = Path(raw_record["local_path"])
                if src_path.suffix.lower() == ".swf":
                    src_path = convert_swf_to_mp4(src_path)
                    result["raw_local_path"] = str(src_path)

                if is_youtube(row["url"]):
                    start_frame = int(row["frame_start"]) - 1
                    end_frame = int(row["frame_end"]) - 1
                    extract_youtube_clip(src_path, clip_path, start_frame, end_frame, float(row["fps"]))
                else:
                    copy_clip(src_path, clip_path)

                result["downloaded"] = "yes"
                status, decoded_frames, measured_fps, size_bytes = validate_video(clip_path)
                result["validation_status"] = status
                result["decoded_frames"] = str(decoded_frames)
                result["measured_fps"] = f"{measured_fps:.3f}"
                result["file_size_bytes"] = str(size_bytes)
        except Exception as exc:
            result["downloaded"] = "no"
            result["validation_status"] = "extract_failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
        instance_results.append(result)
    return instance_results


def build_stats(instance_results):
    ordered_glosses = [norm(word) for word in FINAL_WORDS]
    gloss_order = {key: index for index, key in enumerate(ordered_glosses)}
    grouped = {}
    for row in instance_results:
        key = norm(row["requested_gloss"])
        grouped.setdefault(key, []).append(row)

    stats_rows = []
    for key in sorted(grouped, key=lambda item: gloss_order[item]):
        rows = grouped[key]
        requested_gloss = rows[0]["requested_gloss"]
        actual_gloss = rows[0]["wlasl_gloss"]
        planned_count = len(rows)
        downloaded_count = sum(1 for row in rows if row["downloaded"] == "yes")
        valid_count = sum(1 for row in rows if row["validation_status"] == "valid")
        private_count = sum(1 for row in rows if is_private_failure(row))
        bad_url_count = sum(1 for row in rows if row["raw_status"] == "bad_url")
        missing_count = planned_count - downloaded_count
        issue_counts = {}
        for row in rows:
            issue_counts[row["validation_status"]] = issue_counts.get(row["validation_status"], 0) + 1
        if valid_count >= 15:
            recommendation = "keep"
        elif valid_count >= 10:
            recommendation = "borderline"
        else:
            recommendation = "replace"
        stats_rows.append(
            {
                "requested_gloss": requested_gloss,
                "wlasl_gloss": actual_gloss,
                "planned_count": str(planned_count),
                "downloaded_count": str(downloaded_count),
                "valid_count": str(valid_count),
                "private_count": str(private_count),
                "missing_count": str(missing_count),
                "bad_url_count": str(bad_url_count),
                "recommendation": recommendation,
                "validation_breakdown": json.dumps(issue_counts, ensure_ascii=True, sort_keys=True),
            }
        )
    return stats_rows


def build_manual_sample_rows(instance_results):
    random.seed(RANDOM_SEED)
    grouped = {}
    for row in instance_results:
        grouped.setdefault(row["requested_gloss"], []).append(row)

    sample_rows = []
    for requested_gloss in FINAL_WORDS:
        rows = grouped[requested_gloss]
        preferred = [row for row in rows if row["validation_status"] == "valid"]
        fallback = [row for row in rows if row["downloaded"] == "yes"]
        pool = preferred if preferred else fallback if fallback else rows
        sample_size = min(5, len(pool))
        for row in random.sample(pool, sample_size):
            sample_rows.append(
                {
                    "gloss": row["requested_gloss"],
                    "wlasl_gloss": row["wlasl_gloss"],
                    "video_id": row["video_id"],
                    "url": row["url"],
                    "local_path": row["clip_local_path"],
                    "split": row["split"],
                    "signer_id": row["signer_id"],
                    "validation_status": row["validation_status"],
                }
            )
    return sample_rows


def render_summary(stats_rows, raw_results, instance_results):
    total_planned = sum(int(row["planned_count"]) for row in stats_rows)
    total_downloaded = sum(int(row["downloaded_count"]) for row in stats_rows)
    total_valid = sum(int(row["valid_count"]) for row in stats_rows)
    total_private = sum(int(row["private_count"]) for row in stats_rows)
    total_missing = sum(int(row["missing_count"]) for row in stats_rows)
    total_bad_urls = sum(int(row["bad_url_count"]) for row in stats_rows)
    raw_bad = [row for row in raw_results.values() if row["status"] == "bad_url"]
    invalid = [row for row in instance_results if row["validation_status"] != "valid"]
    keep = [row["requested_gloss"] for row in stats_rows if row["recommendation"] == "keep"]
    borderline = [row["requested_gloss"] for row in stats_rows if row["recommendation"] == "borderline"]
    replace = [row["requested_gloss"] for row in stats_rows if row["recommendation"] == "replace"]

    top_failures = {}
    for row in invalid:
        top_failures[row["validation_status"]] = top_failures.get(row["validation_status"], 0) + 1

    lines = [
        "# WLASL Final 30 Download Report",
        "",
        "## Summary",
        "",
        f"- planned instances: `{total_planned}`",
        f"- downloaded clip files: `{total_downloaded}`",
        f"- valid clips: `{total_valid}`",
        f"- private video instances: `{total_private}`",
        f"- missing clips: `{total_missing}`",
        f"- instances with bad source URLs: `{total_bad_urls}`",
        f"- raw source URLs attempted: `{len(raw_results)}`",
        f"- raw source URL failures: `{len(raw_bad)}`",
        "",
        "## Recommendation",
        "",
        f"- keep: `{', '.join(keep) if keep else '-'}`",
        f"- borderline: `{', '.join(borderline) if borderline else '-'}`",
        f"- replace: `{', '.join(replace) if replace else '-'}`",
        "",
        "## Validation Issues",
        "",
    ]
    for key, value in sorted(top_failures.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"- {key}: `{value}`")

    lines.extend(
        [
            "",
            "## Raw URL Failures",
            "",
        ]
    )
    if not raw_bad:
        lines.append("- none")
    else:
        for row in raw_bad[:50]:
            lines.append(f"- `{row['host']}` `{row['url']}` -> `{row['error']}`")

    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- instance manifest: `{INSTANCE_MANIFEST}`",
            f"- raw manifest: `{RAW_MANIFEST}`",
            f"- instance status: `{INSTANCE_STATUS}`",
            f"- raw status: `{RAW_STATUS}`",
            f"- stats csv: `{STATS_CSV}`",
            f"- manual audit csv: `{SAMPLE_CSV}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    ensure_dirs()
    data = load_metadata()
    instance_rows = build_instance_rows(data)
    raw_rows = build_raw_rows(instance_rows)

    write_csv(
        INSTANCE_MANIFEST,
        instance_rows,
        [
            "requested_gloss",
            "wlasl_gloss",
            "video_id",
            "url",
            "url_key",
            "host",
            "source",
            "split",
            "signer_id",
            "variation_id",
            "fps",
            "frame_start",
            "frame_end",
            "bbox",
        ],
    )
    write_csv(
        RAW_MANIFEST,
        raw_rows,
        ["url_key", "url", "host", "source", "is_youtube"],
    )

    raw_results = download_raw_sources(raw_rows)
    raw_result_rows = list(raw_results.values())
    write_csv(
        RAW_STATUS,
        raw_result_rows,
        [
            "url_key",
            "url",
            "host",
            "source",
            "is_youtube",
            "status",
            "content_type",
            "local_path",
            "error",
            "downloaded_at",
        ],
    )

    instance_results = process_instances(instance_rows, raw_results)
    write_csv(
        INSTANCE_STATUS,
        instance_results,
        [
            "requested_gloss",
            "wlasl_gloss",
            "video_id",
            "url",
            "url_key",
            "host",
            "source",
            "split",
            "signer_id",
            "variation_id",
            "fps",
            "frame_start",
            "frame_end",
            "bbox",
            "raw_status",
            "raw_local_path",
            "clip_local_path",
            "downloaded",
            "validation_status",
            "decoded_frames",
            "measured_fps",
            "file_size_bytes",
            "error",
        ],
    )

    stats_rows = build_stats(instance_results)
    write_csv(
        STATS_CSV,
        stats_rows,
        [
            "requested_gloss",
            "wlasl_gloss",
            "planned_count",
            "downloaded_count",
            "valid_count",
            "private_count",
            "missing_count",
            "bad_url_count",
            "recommendation",
            "validation_breakdown",
        ],
    )

    sample_rows = build_manual_sample_rows(instance_results)
    write_csv(
        SAMPLE_CSV,
        sample_rows,
        [
            "gloss",
            "wlasl_gloss",
            "video_id",
            "url",
            "local_path",
            "split",
            "signer_id",
            "validation_status",
        ],
    )

    SUMMARY_MD.write_text(render_summary(stats_rows, raw_results, instance_results), encoding="utf-8")
    print(f"instance_manifest={INSTANCE_MANIFEST}")
    print(f"raw_manifest={RAW_MANIFEST}")
    print(f"raw_status={RAW_STATUS}")
    print(f"instance_status={INSTANCE_STATUS}")
    print(f"stats={STATS_CSV}")
    print(f"samples={SAMPLE_CSV}")
    print(f"summary={SUMMARY_MD}")


def is_private_failure(row):
    error_text = (row.get("error") or "").lower()
    return "private video" in error_text


if __name__ == "__main__":
    sys.exit(main())
