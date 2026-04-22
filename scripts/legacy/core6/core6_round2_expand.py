import csv
import json
import re
import ssl
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[3]
CORE6_REPORT_DIR = ROOT / "reports" / "legacy" / "core6"
CORE21_REPORT_DIR = ROOT / "reports" / "legacy" / "core21"
TMP_DIR = ROOT / "tmp_dl"
ASLLVD_XLSX = ROOT / "datasets" / "asllvd" / "metadata" / "dai-asllvd-BU_glossing_with_variations_HS_information-extended-urls-RU.xlsx"

ROUND1_SUMMARY = CORE21_REPORT_DIR / "core21_expanded_valid_summary.csv"
ROUND1_DOWNLOAD_STATUS = CORE21_REPORT_DIR / "core21_cross_dataset_download_status.csv"

LOOKUP_CSV = CORE6_REPORT_DIR / "core6_round2_lookup.csv"
DOWNLOAD_STATUS_CSV = CORE6_REPORT_DIR / "core6_round2_download_status.csv"
VALID_SUMMARY_CSV = CORE6_REPORT_DIR / "core6_round2_valid_summary.csv"
REPORT_MD = CORE6_REPORT_DIR / "core6_round2_report.md"

ROUND2_DL_ROOT = ROOT / "datasets" / "core6_round2"
HF_DL = ROUND2_DL_ROOT / "hf_zahid"

TARGET_WORDS = ["GOOD", "STUDENT", "WANT", "CHAIR", "TEACHER", "SCHOOL"]
TARGET_SET = set(TARGET_WORDS)

HF_DATASET_ID = "ZahidYasinMittha/American-Sign-Language-Dataset"
HF_DATASET_PAGE = f"https://huggingface.co/datasets/{HF_DATASET_ID}"
HF_METADATA_CSV_URL = f"{HF_DATASET_PAGE}/resolve/main/Aslense%20Dataset.csv?download=true"
HF_DATASET_API = f"https://huggingface.co/api/datasets/{HF_DATASET_ID}"

SOURCE_ASLLVD = "ASLLVD_BU_direct"
SOURCE_RUTGERS = "ASLLRP_Rutgers_mirror"
SOURCE_RIT = "RIT_NTID_ASL_Video_Dictionary"
SOURCE_HF = "HF_ZahidYasinMittha_American_Sign_Language_Dataset"
SOURCE_ASL_CITIZEN = "ASL_Citizen_Microsoft_release"


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)


def parse_hyperlink(formula):
    if not formula or not isinstance(formula, str):
        return None
    match = re.search(r'HYPERLINK\("([^"]+)"', formula, flags=re.IGNORECASE)
    return match.group(1) if match else None


def canonical_asllvd_gloss(value):
    text = (value or "").strip().upper()
    text = re.sub(r"^\([0-9A-Z]+\)", "", text).strip()
    return text


def safe_name(text):
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


def build_hf_download_url(path):
    quoted = urllib.parse.quote(path, safe="/")
    return f"{HF_DATASET_PAGE}/resolve/main/{quoted}?download=true"


def parse_hf_path_from_url(url):
    if "/resolve/main/" not in url:
        return None
    path = url.split("/resolve/main/", 1)[1]
    path = path.split("?", 1)[0]
    return urllib.parse.unquote(path)


def ffprobe_video(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return None, f"ffprobe_failed: {proc.stderr.strip() or proc.stdout.strip()}"
    try:
        data = json.loads(proc.stdout)
        streams = data.get("streams", [])
        duration = data.get("format", {}).get("duration", "")
        if not streams:
            return None, "ffprobe_no_streams"
        return float(duration) if duration else None, "valid"
    except Exception as exc:
        return None, f"ffprobe_parse_error: {exc}"


def download_url(url, dst_path):
    ensure_dir(dst_path.parent)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    context = ssl._create_unverified_context() if "aslsignbank.haskins.yale.edu" in url else None
    with urllib.request.urlopen(req, timeout=180, context=context) as resp:
        with dst_path.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)


def load_round1_existing_counts():
    counts = {}
    with ROUND1_SUMMARY.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["gloss"] in TARGET_SET:
                counts[row["gloss"]] = int(row["total_valid_count_after_merge"])
    return counts


def load_round1_hf_paths():
    paths = defaultdict(set)
    with ROUND1_DOWNLOAD_STATUS.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["gloss"] not in TARGET_SET:
                continue
            if row["source_name"] != SOURCE_HF:
                continue
            path = parse_hf_path_from_url(row["url"])
            if path:
                paths[row["gloss"]].add(path)
    return paths


def load_asllvd_rows():
    wb = load_workbook(ASLLVD_XLSX, read_only=True, data_only=False)
    ws = wb["Sheet1"]

    exact_rows = defaultdict(list)
    mirror_counts = Counter()

    for row in ws.iter_rows(values_only=False):
        values = [cell.value for cell in row]
        if len(values) < 18:
            continue
        consultant = values[2]
        if not consultant or consultant == "============":
            continue

        main_gloss = canonical_asllvd_gloss(values[3])
        if main_gloss not in TARGET_SET:
            continue

        bu_combined = parse_hyperlink(values[10])
        bu_separate = parse_hyperlink(values[11])
        rutgers_combined = parse_hyperlink(values[16])
        rutgers_separate = parse_hyperlink(values[17]) if len(values) > 17 else None

        chosen = bu_separate or bu_combined
        if chosen:
            exact_rows[main_gloss].append(chosen)
        if rutgers_combined or rutgers_separate:
            mirror_counts[main_gloss] += 1

    return exact_rows, mirror_counts


def find_asllvd_related_notes():
    wb = load_workbook(ASLLVD_XLSX, read_only=True, data_only=False)
    ws = wb["Sheet1"]
    candidates = {
        "GOOD": ["(2H)THUMBS-UP/GOOD", "(1H)GOOD/THANK-YOU"],
        "STUDENT": ["STUDY", "STUDY_2+", "STUDY++AGENT"],
        "CHAIR": ["RECLINE/ROCKING-CHAIR", "WHEELCHAIR"],
        "TEACHER": ["TEACH", "TEACH+AGENT", "TEACH++AGENT"],
    }
    found = {k: [] for k in candidates}
    for row in ws.iter_rows(values_only=True):
        if len(row) < 18 or not row[2] or row[2] == "============":
            continue
        joined = f"{str(row[3] or '').strip().upper()} | {str(row[4] or '').strip().upper()}"
        for gloss, patterns in candidates.items():
            for pattern in patterns:
                if pattern in joined and pattern not in found[gloss]:
                    found[gloss].append(pattern)
    notes = {}
    for gloss, items in found.items():
        if items:
            notes[gloss] = "possible related ASLLVD glosses: " + ", ".join(items)
    return notes


def load_hf_metadata_rows():
    ensure_dir(TMP_DIR)
    csv_path = TMP_DIR / "hf_aslense_dataset.csv"
    if not csv_path.exists():
        urllib.request.urlretrieve(HF_METADATA_CSV_URL, csv_path)

    rows = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gloss = (row.get("word") or "").strip().upper()
            video_name = (row.get("videos") or "").strip()
            if gloss in TARGET_SET and video_name:
                rows[gloss].append(video_name)
    return rows


def load_hf_siblings():
    req = urllib.request.Request(HF_DATASET_API, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.load(resp)
    by_basename = {}
    for item in data.get("siblings", []):
        path = item.get("rfilename", "")
        if path.lower().endswith(".mp4"):
            by_basename[path.split("/")[-1]] = path
    return by_basename


def resolve_hf_paths(hf_metadata_rows, siblings_by_basename):
    resolved = defaultdict(list)
    unresolved = defaultdict(list)
    for gloss, basenames in hf_metadata_rows.items():
        seen = set()
        for basename in basenames:
            path = siblings_by_basename.get(basename)
            if path:
                if path not in seen:
                    resolved[gloss].append(path)
                    seen.add(path)
            else:
                unresolved[gloss].append(basename)
    return resolved, unresolved


def build_lookup_rows(round1_counts, asllvd_rows, rutgers_counts, asllvd_notes, hf_rows, hf_resolved, hf_unresolved):
    rows = []
    for gloss in TARGET_WORDS:
        asllvd_count = len(asllvd_rows.get(gloss, []))
        rows.append(
            {
                "gloss": gloss,
                "source_name": SOURCE_ASLLVD,
                "found": "yes" if asllvd_count else "no",
                "dataset_gloss": gloss if asllvd_count else "unavailable",
                "access_status": "direct" if asllvd_count else "unknown",
                "raw_count_if_known": str(asllvd_count) if asllvd_count else "0",
                "notes": "official BU direct MOV URLs from ASLLVD spreadsheet" if asllvd_count else asllvd_notes.get(gloss, "no exact ASLLVD main-gloss match found"),
            }
        )

        mirror_count = rutgers_counts.get(gloss, 0)
        rows.append(
            {
                "gloss": gloss,
                "source_name": SOURCE_RUTGERS,
                "found": "yes" if mirror_count else "no",
                "dataset_gloss": gloss if mirror_count else "unavailable",
                "access_status": "broken" if mirror_count else "unknown",
                "raw_count_if_known": str(mirror_count) if mirror_count else "0",
                "notes": "mirror links present in spreadsheet, but direct probe timed out" if mirror_count else "no mirror URL recorded for exact-match rows",
            }
        )

        rows.append(
            {
                "gloss": gloss,
                "source_name": SOURCE_RIT,
                "found": "unknown",
                "dataset_gloss": "unavailable",
                "access_status": "restricted",
                "raw_count_if_known": "unavailable",
                "notes": "RIT/NTID dictionary is subscription-based; per-gloss verification was not performed in this round",
            }
        )

        rows.append(
            {
                "gloss": gloss,
                "source_name": SOURCE_ASL_CITIZEN,
                "found": "unknown",
                "dataset_gloss": "unavailable",
                "access_status": "manual",
                "raw_count_if_known": "unavailable",
                "notes": "official isolated-word dataset exists, but the public release is a ~45.9 GB full zip with no repo-exposed per-gloss manifest for targeted partial download",
            }
        )

        hf_count = len(hf_rows.get(gloss, []))
        hf_resolved_count = len(hf_resolved.get(gloss, []))
        unresolved_count = len(hf_unresolved.get(gloss, []))
        if hf_count and hf_resolved_count == hf_count:
            access = "direct"
            note = f"HF metadata rows: {hf_count}; all were resolved to direct file paths via metadata basename -> siblings join"
        elif hf_count and hf_resolved_count:
            access = "direct"
            note = f"HF metadata rows: {hf_count}; resolved direct paths: {hf_resolved_count}; unresolved basenames: {unresolved_count}"
        elif hf_count:
            access = "unknown"
            note = f"HF metadata rows: {hf_count}; no direct file paths resolved from siblings"
        else:
            access = "unknown"
            note = "no exact target gloss rows found in downloaded HF metadata csv"
        rows.append(
            {
                "gloss": gloss,
                "source_name": SOURCE_HF,
                "found": "yes" if hf_count else "no",
                "dataset_gloss": gloss if hf_count else "unavailable",
                "access_status": access,
                "raw_count_if_known": str(hf_count) if hf_count else "0",
                "notes": note + "; community-scraped dataset, overlap / label-noise risk is non-trivial",
            }
        )
    return rows


def download_round2_hf(hf_resolved, round1_hf_paths):
    rows = []
    summary = {}
    for gloss in TARGET_WORDS:
        already = round1_hf_paths.get(gloss, set())
        targets = [path for path in hf_resolved.get(gloss, []) if path not in already]
        downloaded = 0
        valid = 0
        for path in targets:
            url = build_hf_download_url(path)
            ext = Path(path).suffix or ".mp4"
            filename = Path(path).name
            dst_path = HF_DL / gloss / filename
            download_status = "downloaded"
            valid_status = "unknown"
            duration_seconds = ""
            error = ""
            try:
                download_url(url, dst_path)
                downloaded += 1
                duration, valid_status = ffprobe_video(dst_path)
                if valid_status == "valid":
                    valid += 1
                    duration_seconds = f"{duration:.3f}" if duration is not None else ""
                else:
                    error = valid_status
            except Exception as exc:
                download_status = "failed"
                valid_status = "invalid"
                error = str(exc)
                if dst_path.exists():
                    try:
                        dst_path.unlink()
                    except OSError:
                        pass
            rows.append(
                {
                    "gloss": gloss,
                    "source_name": SOURCE_HF,
                    "dataset_gloss": gloss,
                    "url": url,
                    "local_path": str(dst_path),
                    "download_status": download_status,
                    "valid_status": valid_status,
                    "file_size_bytes": str(dst_path.stat().st_size) if dst_path.exists() else "0",
                    "duration_seconds": duration_seconds,
                    "error": error,
                    "notes": "resolved from HF metadata videos column against siblings list",
                }
            )
        summary[gloss] = {
            "newly_downloaded_count_round2": downloaded,
            "newly_valid_count_round2": valid,
        }
    return rows, summary


def write_csv(path, rows, fieldnames):
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary_rows(round1_counts, round2_summary):
    rows = []
    for gloss in TARGET_WORDS:
        before = round1_counts[gloss]
        new_dl = round2_summary.get(gloss, {}).get("newly_downloaded_count_round2", 0)
        new_valid = round2_summary.get(gloss, {}).get("newly_valid_count_round2", 0)
        total = before + new_valid
        gap = max(0, 50 - total)
        rows.append(
            {
                "gloss": gloss,
                "existing_valid_count_before_round2": str(before),
                "newly_downloaded_count_round2": str(new_dl),
                "newly_valid_count_round2": str(new_valid),
                "total_valid_count_after_round2": str(total),
                "gap_to_target_50": str(gap),
            }
        )
    return rows


def write_report(summary_rows, lookup_rows, download_rows):
    summary_by_gloss = {row["gloss"]: row for row in summary_rows}
    newly_valid_total = sum(int(row["newly_valid_count_round2"]) for row in summary_rows)
    lines = [
        "# Core6 Round2 Expansion Report",
        "",
        "## 摘要",
        "",
        f"- 這一輪成功新增並通過基本驗證的新樣本數：`{newly_valid_total}`",
        f"- 主要新增來源：`{SOURCE_HF}`",
        f"- `WANT` 已確認可程式化取得：前一輪卡在檔名規則，這一輪改用 HF metadata `videos` 欄位對 `siblings` 做 basename join 後，成功解析到 direct file paths。",
        "- `total_valid_count_after_round2` 仍為 provisional merged count，尚未做跨資料集去重；HF 來源仍有重複與 label noise 風險。",
        "",
        "## 已成功新增的樣本",
        "",
    ]

    for row in summary_rows:
        new_valid = int(row["newly_valid_count_round2"])
        if new_valid > 0:
            lines.append(f"- `{row['gloss']}`: `+{new_valid}` -> `{row['total_valid_count_after_round2']}`")

    lines.extend(
        [
            "",
            "## 找得到但需人工處理",
            "",
            f"- `{SOURCE_RIT}`: subscription / restricted，這一輪沒有自動取得樣本。",
            f"- `{SOURCE_ASL_CITIZEN}`: 官方 isolated-word 資料，但公開發布是約 `45.9 GB` 全量 zip，repo 未提供可直接按 gloss 局部下載的 manifest。",
            "",
            "## 找得到但不適合目前主線",
            "",
            f"- `{SOURCE_RUTGERS}`: spreadsheet 中可看到 mirror 欄位，但 direct probe 仍 timeout，不適合作為這一輪主要增量來源。",
            "",
            "## 這 6 個詞補完後的判斷",
            "",
        ]
    )

    for row in sorted(summary_rows, key=lambda x: int(x["total_valid_count_after_round2"]), reverse=True):
        total = int(row["total_valid_count_after_round2"])
        gap = int(row["gap_to_target_50"])
        if total >= 40:
            status = "暫時夠用"
        elif total >= 25:
            status = "中度可用，但仍可再補"
        else:
            status = "仍應繼續補"
        lines.append(f"- `{row['gloss']}`: `{status}`，目前 `{total}`，距離 50 還差 `{gap}`")

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ensure_dir(HF_DL)

    round1_counts = load_round1_existing_counts()
    round1_hf_paths = load_round1_hf_paths()

    asllvd_rows, rutgers_counts = load_asllvd_rows()
    asllvd_notes = find_asllvd_related_notes()

    hf_metadata_rows = load_hf_metadata_rows()
    hf_siblings = load_hf_siblings()
    hf_resolved, hf_unresolved = resolve_hf_paths(hf_metadata_rows, hf_siblings)

    lookup_rows = build_lookup_rows(
        round1_counts=round1_counts,
        asllvd_rows=asllvd_rows,
        rutgers_counts=rutgers_counts,
        asllvd_notes=asllvd_notes,
        hf_rows=hf_metadata_rows,
        hf_resolved=hf_resolved,
        hf_unresolved=hf_unresolved,
    )

    download_rows, round2_summary = download_round2_hf(hf_resolved, round1_hf_paths)
    summary_rows = build_summary_rows(round1_counts, round2_summary)

    write_csv(
        LOOKUP_CSV,
        lookup_rows,
        ["gloss", "source_name", "found", "dataset_gloss", "access_status", "raw_count_if_known", "notes"],
    )
    write_csv(
        DOWNLOAD_STATUS_CSV,
        download_rows,
        ["gloss", "source_name", "dataset_gloss", "url", "local_path", "download_status", "valid_status", "file_size_bytes", "duration_seconds", "error", "notes"],
    )
    write_csv(
        VALID_SUMMARY_CSV,
        summary_rows,
        ["gloss", "existing_valid_count_before_round2", "newly_downloaded_count_round2", "newly_valid_count_round2", "total_valid_count_after_round2", "gap_to_target_50"],
    )
    write_report(summary_rows, lookup_rows, download_rows)

    print(LOOKUP_CSV)
    print(DOWNLOAD_STATUS_CSV)
    print(VALID_SUMMARY_CSV)
    print(REPORT_MD)


if __name__ == "__main__":
    main()
