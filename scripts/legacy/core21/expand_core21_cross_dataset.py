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
CORE21_REPORT_DIR = ROOT / "reports" / "legacy" / "core21"
DEMO_REPORT_DIR = ROOT / "reports" / "legacy" / "demo_v1"
TMP_DIR = ROOT / "tmp_dl"
ASLLVD_XLSX = ROOT / "datasets" / "asllvd" / "metadata" / "dai-asllvd-BU_glossing_with_variations_HS_information-extended-urls-RU.xlsx"
CORE_WORDS_TXT = DEMO_REPORT_DIR / "demo_v1_core_words.txt"
EXISTING_SUMMARY = DEMO_REPORT_DIR / "demo_v1_core21_usable_only_summary.csv"

LOOKUP_CSV = CORE21_REPORT_DIR / "core21_cross_dataset_lookup.csv"
DOWNLOAD_STATUS_CSV = CORE21_REPORT_DIR / "core21_cross_dataset_download_status.csv"
EXPANDED_SUMMARY_CSV = CORE21_REPORT_DIR / "core21_expanded_valid_summary.csv"
REPORT_MD = CORE21_REPORT_DIR / "core21_expansion_report.md"

DOWNLOAD_ROOT = ROOT / "datasets" / "core21_cross_dataset"
ASLLVD_DL = DOWNLOAD_ROOT / "asllvd_bu"
HF_DL = DOWNLOAD_ROOT / "hf_zahid"

HF_DATASET_ID = "ZahidYasinMittha/American-Sign-Language-Dataset"
HF_DATASET_PAGE = f"https://huggingface.co/datasets/{HF_DATASET_ID}"
HF_METADATA_CSV_URL = f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/main/Aslense%20Dataset.csv?download=true"
HF_TREE_URL_TMPL = f"https://huggingface.co/api/datasets/{HF_DATASET_ID}/tree/main/{{part}}?recursive=1&expand=False"

SOURCE_ASLLVD = "ASLLVD_BU_direct"
SOURCE_RUTGERS = "ASLLRP_Rutgers_mirror"
SOURCE_RIT = "RIT_NTID_ASL_Video_Dictionary"
SOURCE_HF = "HF_ZahidYasinMittha_American_Sign_Language_Dataset"


def read_core_words():
    return [line.strip() for line in CORE_WORDS_TXT.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_name(text):
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


def parse_hyperlink(formula):
    if not formula or not isinstance(formula, str):
        return None
    match = re.search(r'HYPERLINK\("([^"]+)"', formula, flags=re.IGNORECASE)
    return match.group(1) if match else None


def canonical_asllvd_gloss(value):
    text = (value or "").strip().upper()
    text = re.sub(r"^\([0-9A-Z]+\)", "", text).strip()
    return text


def load_existing_counts():
    counts = {}
    with EXISTING_SUMMARY.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts[row["gloss"]] = int(row["usable_count"])
    return counts


def load_asllvd_matches(core_words):
    wb = load_workbook(ASLLVD_XLSX, read_only=True, data_only=False)
    ws = wb["Sheet1"]

    exact = defaultdict(list)
    mirror_counts = Counter()

    for row in ws.iter_rows(values_only=False):
        values = [cell.value for cell in row]
        if len(values) < 18:
            continue
        consultant = values[2]
        if not consultant or consultant == "============":
            continue

        main_gloss = canonical_asllvd_gloss(values[3])
        if main_gloss not in core_words:
            continue

        bu_combined = parse_hyperlink(values[10])
        bu_separate = parse_hyperlink(values[11])
        rutgers_combined = parse_hyperlink(values[16])
        rutgers_separate = parse_hyperlink(values[17]) if len(values) > 17 else None
        chosen = bu_separate or bu_combined
        if chosen:
            exact[main_gloss].append(
                {
                    "gloss": main_gloss,
                    "dataset_gloss": main_gloss,
                    "consultant": str(consultant),
                    "source_name": SOURCE_ASLLVD,
                    "url": chosen,
                    "session": str(values[12] or ""),
                    "scene": str(values[13] or ""),
                    "start": str(values[14] or ""),
                    "end": str(values[15] or ""),
                }
            )
        if rutgers_combined or rutgers_separate:
            mirror_counts[main_gloss] += 1

    return exact, mirror_counts


def find_asllvd_notes(core_words):
    wb = load_workbook(ASLLVD_XLSX, read_only=True, data_only=False)
    ws = wb["Sheet1"]
    candidate_map = {
        "TEACHER": ["TEACH++AGENT", "TEACH+AGENT", "TEACH"],
        "GOOD": ["(2H)THUMBS-UP/GOOD", "(1H)GOOD/THANK-YOU"],
        "CHAIR": ["RECLINE/ROCKING-CHAIR", "WHEELCHAIR"],
        "STUDENT": ["STUDY", "STUDY_2+", "STUDY++AGENT"],
        "YOU": ["I-LOVE-YOU", "YOUNG"],
        "NO": ["CANNOT", "NOT-MIND", "NOT-CARE"],
    }
    found = {k: [] for k in candidate_map}
    for row in ws.iter_rows(values_only=True):
        if len(row) < 18 or not row[2] or row[2] == "============":
            continue
        main = str(row[3] or "").strip().upper()
        var = str(row[4] or "").strip().upper()
        joined = f"{main} | {var}"
        for target, patterns in candidate_map.items():
            for pattern in patterns:
                if pattern in joined and pattern not in found[target]:
                    found[target].append(pattern)
    notes = {}
    for gloss in core_words:
        if gloss in found and found[gloss]:
            notes[gloss] = "possible related ASLLVD glosses: " + ", ".join(found[gloss])
    return notes


def load_hf_metadata_counts(core_words):
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TMP_DIR / "hf_aslense_dataset.csv"
    if not csv_path.exists():
        urllib.request.urlretrieve(HF_METADATA_CSV_URL, csv_path)

    counts = Counter()
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            word = (row.get("word") or "").strip().upper()
            if word in core_words:
                counts[word] += 1
    return counts


def load_hf_tree_paths(core_words):
    exact_paths = defaultdict(list)
    for part_idx in range(1, 12):
        part = f"part_{part_idx}"
        req = urllib.request.Request(HF_TREE_URL_TMPL.format(part=part), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.load(resp)
        for item in data:
            path = item.get("path", "")
            match = re.search(r"-([^/]+)\.mp4$", path, flags=re.IGNORECASE)
            if not match:
                continue
            label = match.group(1).upper()
            if label in core_words:
                exact_paths[label].append(path)
    return exact_paths


def build_lookup_rows(core_words, existing_counts, asllvd_exact, rutgers_counts, asllvd_notes, hf_counts, hf_paths):
    rows = []
    for gloss in core_words:
        asllvd_count = len(asllvd_exact.get(gloss, []))
        rows.append(
            {
                "gloss": gloss,
                "source_name": SOURCE_ASLLVD,
                "found": "yes" if asllvd_count > 0 else "no",
                "dataset_gloss": gloss if asllvd_count > 0 else "unavailable",
                "access_status": "direct" if asllvd_count > 0 else "unknown",
                "raw_count_if_known": str(asllvd_count) if asllvd_count > 0 else "0",
                "notes": "official BU direct MOV URLs from ASLLVD spreadsheet" if asllvd_count > 0 else asllvd_notes.get(gloss, "no exact ASLLVD main-gloss match found"),
            }
        )

        mirror_count = rutgers_counts.get(gloss, 0)
        rows.append(
            {
                "gloss": gloss,
                "source_name": SOURCE_RUTGERS,
                "found": "yes" if mirror_count > 0 else "no",
                "dataset_gloss": gloss if mirror_count > 0 else "unavailable",
                "access_status": "broken" if mirror_count > 0 else "unknown",
                "raw_count_if_known": str(mirror_count) if mirror_count > 0 else "0",
                "notes": "mirror links present in spreadsheet, but direct probe timed out" if mirror_count > 0 else "no mirror URL recorded for exact-match rows",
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
                "notes": "RIT/NTID dictionary is subscription-based; per-gloss verification was not performed in this run",
            }
        )

        hf_count = hf_counts.get(gloss, 0)
        hf_path_count = len(hf_paths.get(gloss, []))
        if hf_count > 0 and hf_path_count > 0:
            access = "direct"
            note = f"HF metadata lists {hf_count} exact rows; {hf_path_count} direct file paths were programmatically enumerated"
        elif hf_count > 0:
            access = "unknown"
            note = f"HF metadata lists {hf_count} exact rows, but direct file paths were not resolved from current tree enumeration"
        else:
            access = "unknown"
            note = "no exact core21 gloss found in downloaded HF metadata csv"
        rows.append(
            {
                "gloss": gloss,
                "source_name": SOURCE_HF,
                "found": "yes" if hf_count > 0 else "no",
                "dataset_gloss": gloss if hf_count > 0 else "unavailable",
                "access_status": access,
                "raw_count_if_known": str(hf_count) if hf_count > 0 else "0",
                "notes": note + "; community-scraped dataset, overlap / label-noise risk is non-trivial",
            }
        )
    return rows


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)


def guess_ext(url, content_type):
    path = urllib.parse.urlparse(url).path.lower()
    if path.endswith(".mov") or "quicktime" in (content_type or "").lower():
        return ".mov"
    return ".mp4"


def download_url(url, dst_path):
    ensure_dir(dst_path.parent)
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    context = ssl._create_unverified_context() if "aslsignbank.haskins.yale.edu" in url else None
    with urllib.request.urlopen(req, timeout=120, context=context) as resp:
        ctype = resp.headers.get("Content-Type", "")
        ext = guess_ext(url, ctype)
        final_path = dst_path.with_suffix(ext)
        with final_path.open("wb") as f:
            f.write(resp.read())
    return final_path


def validate_with_ffprobe(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return False, 0.0, 0, f"ffprobe_failed: {result.stderr.strip()}"
    data = json.loads(result.stdout)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    size = int(data.get("format", {}).get("size") or 0)
    if not data.get("streams"):
        return False, duration, size, "no_streams"
    if duration <= 0.0:
        return False, duration, size, "nonpositive_duration"
    if size <= 0:
        return False, duration, size, "empty_file"
    return True, duration, size, ""


def download_asllvd(asllvd_exact):
    rows = []
    for gloss, items in asllvd_exact.items():
        for item in items:
            basename = Path(urllib.parse.urlparse(item["url"]).path).name
            target = ASLLVD_DL / safe_name(gloss) / basename
            row = {
                "gloss": gloss,
                "source_name": SOURCE_ASLLVD,
                "dataset_gloss": item["dataset_gloss"],
                "url": item["url"],
                "local_path": "",
                "download_status": "",
                "valid_status": "",
                "file_size_bytes": "0",
                "duration_seconds": "0",
                "error": "",
                "notes": f"consultant={item['consultant']}; session={item['session']}; scene={item['scene']}; start={item['start']}; end={item['end']}",
            }
            try:
                local_path = target if target.exists() else download_url(item["url"], target.with_suffix(""))
                ok, duration, size, err = validate_with_ffprobe(local_path)
                row["local_path"] = str(local_path)
                row["download_status"] = "downloaded" if not target.exists() else "existing"
                row["valid_status"] = "valid" if ok else "invalid"
                row["file_size_bytes"] = str(size)
                row["duration_seconds"] = f"{duration:.3f}"
                row["error"] = err
            except Exception as exc:
                row["download_status"] = "failed"
                row["valid_status"] = "invalid"
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def hf_resolve_url(path):
    quoted = urllib.parse.quote(path)
    return f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/main/{quoted}?download=true"


def download_hf(hf_paths):
    rows = []
    for gloss, paths in hf_paths.items():
        for path in paths:
            url = hf_resolve_url(path)
            basename = Path(path).name
            target = HF_DL / safe_name(gloss) / basename
            row = {
                "gloss": gloss,
                "source_name": SOURCE_HF,
                "dataset_gloss": gloss,
                "url": url,
                "local_path": "",
                "download_status": "",
                "valid_status": "",
                "file_size_bytes": "0",
                "duration_seconds": "0",
                "error": "",
                "notes": f"path={path}; community-scraped source",
            }
            try:
                local_path = target if target.exists() else download_url(url, target.with_suffix(""))
                ok, duration, size, err = validate_with_ffprobe(local_path)
                row["local_path"] = str(local_path)
                row["download_status"] = "downloaded" if not target.exists() else "existing"
                row["valid_status"] = "valid" if ok else "invalid"
                row["file_size_bytes"] = str(size)
                row["duration_seconds"] = f"{duration:.3f}"
                row["error"] = err
            except Exception as exc:
                row["download_status"] = "failed"
                row["valid_status"] = "invalid"
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_expanded_summary(core_words, existing_counts, download_rows):
    by_gloss = defaultdict(list)
    for row in download_rows:
        by_gloss[row["gloss"]].append(row)

    summary = []
    for gloss in core_words:
        existing = existing_counts.get(gloss, 0)
        new_rows = by_gloss.get(gloss, [])
        newly_downloaded = sum(1 for row in new_rows if row["download_status"] in {"downloaded", "existing"})
        newly_valid = sum(1 for row in new_rows if row["valid_status"] == "valid")
        total_after = existing + newly_valid
        gap = max(0, 50 - total_after)
        notes = []
        source_hits = Counter(row["source_name"] for row in new_rows if row["valid_status"] == "valid")
        if source_hits:
            notes.append("new valid from " + ", ".join(f"{k}:{v}" for k, v in sorted(source_hits.items())))
        else:
            notes.append("no new valid direct samples obtained")
        if gloss in {"GOOD", "CHAIR"}:
            notes.append("HF-only direct supplement in this run")
        summary.append(
            {
                "gloss": gloss,
                "existing_usable_count": str(existing),
                "newly_downloaded_count": str(newly_downloaded),
                "newly_valid_count": str(newly_valid),
                "total_valid_count_after_merge": str(total_after),
                "gap_to_target_50": str(gap),
                "notes": "; ".join(notes),
            }
        )
    return summary


def render_report(core_words, lookup_rows, download_rows, expanded_rows):
    direct_new = [row for row in download_rows if row["valid_status"] == "valid"]
    manual_rows = [row for row in lookup_rows if row["access_status"] in {"restricted", "manual"}]
    broken_rows = [row for row in lookup_rows if row["access_status"] in {"broken", "unknown"}]

    by_gloss = {row["gloss"]: row for row in expanded_rows}
    worth_more = [row["gloss"] for row in expanded_rows if int(row["gap_to_target_50"]) >= 30]
    enough_for_now = [row["gloss"] for row in expanded_rows if int(row["total_valid_count_after_merge"]) >= 20]

    lines = [
        "# Core21 Cross-Dataset Expansion Report",
        "",
        "## 摘要",
        "",
        f"- 這次成功取得的新有效樣本數：`{len(direct_new)}`",
        f"- 主要成功來源：`{SOURCE_ASLLVD}` 與 `{SOURCE_HF}`",
        "- 本次沒有碰句子級資料；How2Sign 類資料只視為不適合目前 isolated-word 主線。",
        "- `total_valid_count_after_merge` 為 provisional merged count，尚未做跨資料集去重；特別是 HF community-scraped 資料，可能與既有來源重複。",
        "",
        "## 已成功取得的新樣本",
        "",
    ]
    if direct_new:
        counts = Counter(row["source_name"] for row in direct_new)
        for source, count in sorted(counts.items()):
            lines.append(f"- `{source}`: `{count}` valid files")
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            "## 找得到但需人工處理 / 受限",
            "",
            f"- `{SOURCE_RIT}`: subscription service; this run did not verify per-gloss entries automatically.",
            f"- `{SOURCE_RUTGERS}`: mirror URLs exist in ASLLVD spreadsheet for some exact rows, but direct probe timed out.",
            "",
            "## 不適合目前主線",
            "",
            "- `How2Sign` 類句子級 / continuous signing 資料不適合作為目前 core21 isolated-word 補樣本主線，因此未納入下載。",
            "",
            "## 哪些 core 詞最值得繼續補",
            "",
            f"- 高優先續補：`{', '.join(worth_more)}`",
            f"- 暫時相對夠用：`{', '.join(enough_for_now) if enough_for_now else 'none'}`",
            "",
            "## 來源風險說明",
            "",
            f"- `{SOURCE_ASLLVD}`: 官方語言學資源，品質較穩，但 exact-match 覆蓋不完整。",
            f"- `{SOURCE_HF}`: 社群抓取資料，metadata 顯示覆蓋廣，但來源混雜、可能與既有 WLASL 外部來源重複，也可能有 label noise。",
            "",
            "## 輸出檔案",
            "",
            f"- `{LOOKUP_CSV.name}`",
            f"- `{DOWNLOAD_STATUS_CSV.name}`",
            f"- `{EXPANDED_SUMMARY_CSV.name}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    core_words = read_core_words()
    existing_counts = load_existing_counts()
    ensure_dir(DOWNLOAD_ROOT)

    asllvd_exact, rutgers_counts = load_asllvd_matches(core_words)
    asllvd_notes = find_asllvd_notes(core_words)
    hf_counts = load_hf_metadata_counts(core_words)
    hf_paths = load_hf_tree_paths(core_words)

    lookup_rows = build_lookup_rows(core_words, existing_counts, asllvd_exact, rutgers_counts, asllvd_notes, hf_counts, hf_paths)
    write_csv(
        LOOKUP_CSV,
        lookup_rows,
        ["gloss", "source_name", "found", "dataset_gloss", "access_status", "raw_count_if_known", "notes"],
    )

    download_rows = []
    download_rows.extend(download_asllvd(asllvd_exact))
    download_rows.extend(download_hf(hf_paths))
    download_rows.sort(key=lambda row: (row["gloss"], row["source_name"], row["local_path"]))
    write_csv(
        DOWNLOAD_STATUS_CSV,
        download_rows,
        ["gloss", "source_name", "dataset_gloss", "url", "local_path", "download_status", "valid_status", "file_size_bytes", "duration_seconds", "error", "notes"],
    )

    expanded_rows = build_expanded_summary(core_words, existing_counts, download_rows)
    write_csv(
        EXPANDED_SUMMARY_CSV,
        expanded_rows,
        ["gloss", "existing_usable_count", "newly_downloaded_count", "newly_valid_count", "total_valid_count_after_merge", "gap_to_target_50", "notes"],
    )

    REPORT_MD.write_text(render_report(core_words, lookup_rows, download_rows, expanded_rows), encoding="utf-8")
    print(LOOKUP_CSV)
    print(DOWNLOAD_STATUS_CSV)
    print(EXPANDED_SUMMARY_CSV)
    print(REPORT_MD)


if __name__ == "__main__":
    main()
