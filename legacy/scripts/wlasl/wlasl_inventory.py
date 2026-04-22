"""Quick inventory of WLASL videos for all 9 core classes."""
import csv
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
VIDEOS_ROOT = ROOT.parent / "videos" / "TKU_ASL_test"

instances_path = ROOT / "datasets" / "wlasl" / "raw" / "final30" / "manifests" / "wlasl_final30_instances.csv"
with open(instances_path, "r", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

core9 = ["FAMILY", "GO", "LEARN", "SCHOOL", "STUDENT", "STUDY", "TEACHER", "WANT", "WORK"]
per_gloss = defaultdict(list)
for r in rows:
    per_gloss[r["requested_gloss"].upper()].append(r)

print(f"Total WLASL rows: {len(rows)}")
print()
for gloss in sorted(core9):
    items = per_gloss.get(gloss, [])
    video_dir = VIDEOS_ROOT / "datasets" / "wlasl" / "videos" / "final30" / gloss.lower()
    existing = set()
    tiny_files = set()
    if video_dir.exists():
        for p in video_dir.glob("*.mp4"):
            if p.stat().st_size > 200:
                existing.add(p.stem)
            else:
                tiny_files.add(p.stem)
    on_disk_full = [r for r in items if r["video_id"] in existing and r.get("frame_start", "1") == "1" and r.get("frame_end", "-1") == "-1"]
    on_disk_bounded = [r for r in items if r["video_id"] in existing and (r.get("frame_start", "1") != "1" or r.get("frame_end", "-1") != "-1")]
    splits = Counter(r["split"] for r in items)
    print(f"{gloss:10s} manifest={len(items):2d}  disk_ok={len(existing):2d}  full={len(on_disk_full):2d}  bounded={len(on_disk_bounded):2d}  tiny={len(tiny_files):2d}  {dict(splits)}")
    for r in on_disk_full:
        vid = r["video_id"]
        src = r["source"]
        sgn = r["signer_id"]
        spl = r["split"]
        fpath = video_dir / f"{vid}.mp4"
        fsize = fpath.stat().st_size if fpath.exists() else 0
        print(f"  full: vid={vid:>6s}  src={src:>15s}  signer={sgn:>4s}  split={spl:>5s}  size={fsize}")
    for r in on_disk_bounded:
        vid = r["video_id"]
        src = r["source"]
        fs = r["frame_start"]
        fe = r["frame_end"]
        spl = r["split"]
        print(f"  bnd:  vid={vid:>6s}  src={src:>15s}  f={fs}-{fe}  split={spl:>5s}")
