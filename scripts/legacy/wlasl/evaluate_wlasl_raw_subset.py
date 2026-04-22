import csv
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PREP_PATH = ROOT / "scripts" / "legacy" / "wlasl" / "prepare_wlasl_final30.py"

TARGET_GLOSSES = ["GOOD", "CHAIR"]

RAW_ROOT = ROOT / "datasets" / "wlasl" / "raw" / "good_chair"
MANIFEST_DIR = RAW_ROOT / "manifests"
LOG_DIR = RAW_ROOT / "logs"
REPORT_DIR = ROOT / "reports" / "legacy" / "wlasl"

INSTANCE_MANIFEST = MANIFEST_DIR / "wlasl_good_chair_instances.csv"
RAW_MANIFEST = MANIFEST_DIR / "wlasl_good_chair_raw_sources.csv"
RAW_STATUS = LOG_DIR / "wlasl_good_chair_raw_status.csv"
INSTANCE_STATUS = LOG_DIR / "wlasl_good_chair_instance_status.csv"
STATS_CSV = REPORT_DIR / "wlasl_good_chair_stats.csv"


def load_prep_module():
    spec = importlib.util.spec_from_file_location("prep", PREP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_dirs():
    for path in [RAW_ROOT, MANIFEST_DIR, LOG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def build_subset_instance_rows(prep):
    data = prep.load_metadata()
    lookup = {prep.norm(item["gloss"]): item for item in data}
    rows = []
    for requested_gloss in TARGET_GLOSSES:
        item = lookup[prep.norm(requested_gloss)]
        for inst in item["instances"]:
            url = inst["url"]
            url_key = prep.youtube_key(url) if prep.is_youtube(url) else url
            rows.append(
                {
                    "requested_gloss": requested_gloss,
                    "wlasl_gloss": item["gloss"],
                    "video_id": str(inst["video_id"]),
                    "url": url,
                    "url_key": url_key,
                    "host": prep.urllib.parse.urlparse(url).netloc.lower(),
                    "source": inst["source"],
                    "split": inst["split"],
                    "signer_id": str(inst["signer_id"]),
                }
            )
    return rows


def raw_target_stub(prep, raw_row):
    if raw_row["is_youtube"] == "yes":
        return RAW_ROOT / "raw_videos" / "youtube" / raw_row["url_key"]
    host_dir = prep.safe_name(raw_row["host"] or raw_row["source"] or "other")
    filename = prep.safe_name(raw_row["url_key"])
    return RAW_ROOT / "raw_videos" / host_dir / filename


def download_raw_sources(prep, raw_rows):
    raw_results = {}
    old_raw_root = prep.RAW_VIDEO_DIR
    prep.RAW_VIDEO_DIR = RAW_ROOT / "raw_videos"
    try:
        for raw_row in raw_rows:
            target_stub = raw_target_stub(prep, raw_row)
            existing = prep.existing_file_for_stub(target_stub)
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
                    local_path, _ = prep.download_with_ytdlp(raw_row["url"], target_stub)
                    status = "downloaded"
                else:
                    local_path, content_type = prep.download_with_urllib(raw_row["url"], target_stub)
                    status = "downloaded"
                    record["content_type"] = content_type
                record["local_path"] = str(local_path)
                record["status"] = status
                record["downloaded_at"] = prep.time.strftime("%Y-%m-%d %H:%M:%S")
            except Exception as exc:
                record["status"] = "bad_url"
                record["error"] = f"{type(exc).__name__}: {exc}"
            raw_results[raw_row["url_key"]] = record
    finally:
        prep.RAW_VIDEO_DIR = old_raw_root
    return raw_results


def validate_raw_instance_rows(prep, instance_rows, raw_results):
    result_rows = []
    for row in instance_rows:
        raw_record = raw_results[row["url_key"]]
        result = dict(row)
        result["downloaded"] = "no"
        result["validation_status"] = "bad_url"
        result["raw_status"] = raw_record["status"]
        result["raw_local_path"] = raw_record["local_path"]
        result["decoded_frames"] = "0"
        result["measured_fps"] = "0"
        result["file_size_bytes"] = "0"
        result["error"] = raw_record["error"]
        if raw_record["status"] != "bad_url":
            try:
                local_path = Path(raw_record["local_path"])
                if local_path.suffix.lower() == ".swf":
                    local_path = prep.convert_swf_to_mp4(local_path)
                    result["raw_local_path"] = str(local_path)
                status, decoded_frames, measured_fps, size_bytes = prep.validate_video(local_path)
                result["downloaded"] = "yes"
                result["validation_status"] = status
                result["decoded_frames"] = str(decoded_frames)
                result["measured_fps"] = f"{measured_fps:.3f}"
                result["file_size_bytes"] = str(size_bytes)
                result["error"] = ""
            except Exception as exc:
                result["downloaded"] = "no"
                result["validation_status"] = "extract_failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
        result_rows.append(result)
    return result_rows


def build_stats(prep, result_rows):
    stats = []
    for requested_gloss in TARGET_GLOSSES:
        rows = [row for row in result_rows if row["requested_gloss"] == requested_gloss]
        planned_count = len(rows)
        downloaded_count = sum(1 for row in rows if row["downloaded"] == "yes")
        valid_count = sum(1 for row in rows if row["validation_status"] == "valid")
        private_count = sum(1 for row in rows if prep.is_private_failure(row))
        missing_count = planned_count - downloaded_count
        if valid_count >= 15:
            recommendation = "keep"
        elif valid_count >= 10:
            recommendation = "borderline"
        else:
            recommendation = "replace"
        stats.append(
            {
                "requested_gloss": requested_gloss,
                "wlasl_gloss": rows[0]["wlasl_gloss"],
                "planned_count": str(planned_count),
                "downloaded_count": str(downloaded_count),
                "valid_count": str(valid_count),
                "private_count": str(private_count),
                "missing_count": str(missing_count),
                "recommendation": recommendation,
            }
        )
    return stats


def main():
    ensure_dirs()
    prep = load_prep_module()
    instance_rows = build_subset_instance_rows(prep)
    raw_rows = prep.build_raw_rows(instance_rows)

    prep.write_csv(
        INSTANCE_MANIFEST,
        instance_rows,
        ["requested_gloss", "wlasl_gloss", "video_id", "url", "url_key", "host", "source", "split", "signer_id"],
    )
    prep.write_csv(RAW_MANIFEST, raw_rows, ["url_key", "url", "host", "source", "is_youtube"])

    raw_results = download_raw_sources(prep, raw_rows)
    prep.write_csv(
        RAW_STATUS,
        list(raw_results.values()),
        ["url_key", "url", "host", "source", "is_youtube", "status", "content_type", "local_path", "error", "downloaded_at"],
    )

    result_rows = validate_raw_instance_rows(prep, instance_rows, raw_results)
    prep.write_csv(
        INSTANCE_STATUS,
        result_rows,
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
            "downloaded",
            "validation_status",
            "raw_status",
            "raw_local_path",
            "decoded_frames",
            "measured_fps",
            "file_size_bytes",
            "error",
        ],
    )

    stats = build_stats(prep, result_rows)
    prep.write_csv(
        STATS_CSV,
        stats,
        ["requested_gloss", "wlasl_gloss", "planned_count", "downloaded_count", "valid_count", "private_count", "missing_count", "recommendation"],
    )

    print(STATS_CSV)


if __name__ == "__main__":
    main()
