"""
Phase 2 Handspeak Collection Guide

Handspeak (handspeak.com) is a free, comprehensive ASL video dictionary with:
- Clear single-signer videos (usually 5-30 seconds)
- Consistent lighting and background
- Multiple example usages
- No licensing restrictions for personal/academic use

Target: 10-15 clips for URGENT glosses (HELLO, THANK-YOU) + select HIGH-priority glosses
Strategy: Systematic manual curation with quality verification

Reference URLs:
- https://www.handspeak.com (main site, searchable)
- Search format: https://www.handspeak.com/word/search/?q={GLOSS}
"""

import csv
import json
from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"


@dataclass
class HandspeakCandidate:
    """Handspeak video candidate for curation."""
    gloss: str
    handspeak_url: str
    video_description: str
    quality_notes: str
    recommended_download: bool
    priority: str  # "urgent" or "high"


def generate_handspeak_curation_guide() -> str:
    """Generate interactive curation guide for manual Handspeak collection."""
    
    guide = """# Handspeak Manual Curation Guide

**Target**: Collect 10-15 high-quality clips for low-resource glosses  
**Source**: https://www.handspeak.com  
**Estimated Time**: 90 minutes (10-15 clips @ ~6-8 min/clip including verification)

---

## Priority 1: URGENT GLOSSES (highest priority)

### 🔴 GLOSS: HELLO
**Current Count**: 6 clips  
**Need**: +9 clips (target 15)  
**Handspeak URL**: https://www.handspeak.com/word/search/?q=hello

**What to Download**:
- Main "hello" entry (clearest sign)
- Alternative variations if available (casual greeting vs formal)
- Target: 3-4 different Handspeak examples

**Quality Checklist**:
- [ ] Video is at least 3 seconds long
- [ ] Hand shapes clearly visible (not blurry)
- [ ] Signer's face/body clearly visible for context
- [ ] Background is plain (white/neutral preferred)
- [ ] Lighting is consistent (no shadows on hands)
- [ ] Audio is clear (if needed for reference)

**Download Instructions**:
1. Visit Handspeak URL above
2. For each candidate video:
   - Right-click video → "Save video as..." OR
   - Use browser extension (e.g., Video DownloadHelper) OR
   - Note the URL and use `ffmpeg`:
     ```bash
     ffmpeg -i "https://cdn.handspeak.com/hello_vid.mp4" \\
       -q:v 5 dataset/phase2_supplementary/phase2_handspeak/HELLO/hello_handspeak_01.mp4
     ```
3. Verify file downloaded (not 0 bytes)
4. Update collection log (see below)

---

### 🔴 GLOSS: THANK-YOU
**Current Count**: 7 clips  
**Need**: +8 clips (target 15)  
**Handspeak URL**: https://www.handspeak.com/word/search/?q=thank+you

**What to Download**:
- Main "thank you" (most common)
- Variations: "thanks", "thank-you very much" if distinct
- Target: 3-4 different examples

**Same quality checklist as above**

---

## Priority 2: HIGH-PRIORITY GLOSSES (secondary targets)

Select 2-4 of these based on availability and quality:

### 🟠 GLOSS: FOOD
**Current Count**: 8 | **Need**: +7 | **URL**: https://www.handspeak.com/word/search/?q=food
**Candidates**: Usually has main sign + "eat food" phrase variant
**Target**: 2 clips

### 🟠 GLOSS: CAR
**Current Count**: 8 | **Need**: +7 | **URL**: https://www.handspeak.com/word/search/?q=car
**Candidates**: Main sign + variants
**Target**: 2 clips

### 🟠 GLOSS: SORRY
**Current Count**: 8 | **Need**: +7 | **URL**: https://www.handspeak.com/word/search/?q=sorry
**Candidates**: Usually well-covered
**Target**: 2 clips

### 🟠 GLOSS: PLEASE
**Current Count**: 8 | **Need**: +7 | **URL**: https://www.handspeak.com/word/search/?q=please
**Candidates**: Common politeness marker
**Target**: 2 clips

Select others (EAT, HELP, FATHER, FRIEND, HOME) if time permits.

---

## Collection Log Template

Create `reports/phase2/handspeak_collection_log.csv` as you download:

```csv
gloss,handspeak_url,filename,signer_name,duration_sec,quality_rating,notes
HELLO,https://www.handspeak.com/word/search/?q=hello,hello_handspeak_01.mp4,Unknown,4.5,5,Clear formation
HELLO,https://www.handspeak.com/word/search/?q=hello,hello_handspeak_02.mp4,Unknown,4.2,5,Standard greeting
...
```

**Quality Rating Scale**:
- 5 = Excellent (clear hands, good lighting, no blur)
- 4 = Good (minor issues like slight angle or lighting)
- 3 = Acceptable (usable but not ideal)
- 2 = Poor (visible blur or unclear formation)
- 1 = Reject (cannot use)

---

## Step-by-Step Workflow

### Before You Start
```bash
# Create phase2_handspeak directories
mkdir -p dataset/phase2_supplementary/phase2_handspeak/HELLO
mkdir -p dataset/phase2_supplementary/phase2_handspeak/THANK-YOU
mkdir -p dataset/phase2_supplementary/phase2_handspeak/{FOOD,CAR,SORRY,PLEASE,EAT,HELP,FATHER,FRIEND,HOME}

# Create collection log
touch reports/phase2/handspeak_collection_log.csv
```

### During Collection
1. Open Handspeak URL for each gloss
2. For each candidate video:
   - View preview (check quality)
   - Download using method above
   - Save to `dataset/phase2_supplementary/phase2_handspeak/[GLOSS]/[gloss]_handspeak_##.mp4`
   - Add row to collection log
3. Spot-check 5 random files (verify not corrupted)

### After Collection
```bash
# Verify all files exist and are non-zero size
ls -lh dataset/phase2_supplementary/phase2_handspeak/HELLO/
ls -lh dataset/phase2_supplementary/phase2_handspeak/THANK-YOU/

# Count total files
find dataset/phase2_supplementary/phase2_handspeak -name "*.mp4" | wc -l

# Expected: 10-15 total
```

---

## Deduplication Check

After downloading all Handspeak clips, check against existing manifest:

```bash
# Generate MD5 hashes of new clips
for file in dataset/phase2_supplementary/phase2_handspeak/*/*.mp4; do
  md5sum "$file" >> /tmp/handspeak_md5s.txt
done

# Compare against existing (optional Python script can do this)
# If duplicates found: remove the duplicate copy
rm dataset/phase2_supplementary/phase2_handspeak/[GLOSS]/[duplicate_file]
```

---

## Quality Verification (Sample)

After all downloads, spot-check:
```bash
# Play 5 random clips to verify quality
# Windows: Use Windows Media Player / VLC
# Mac: Use QuickTime
# Linux: Use vlc or mpv

vlc dataset/phase2_supplementary/phase2_handspeak/HELLO/hello_handspeak_01.mp4
```

Expected observations:
- ✅ Clear hand formations (no blur)
- ✅ Full arm/hand visible in frame
- ✅ Face/head visible for reference (ASL uses face grammar)
- ✅ Plain background
- ✅ Duration 3-8 seconds (typical for dictionary entries)

If any clip fails quality check: remove it and replace with alternative.

---

## Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| Video won't download | Try different download method (browser extension vs manual copy) |
| Downloaded file is 0 bytes | URL may be invalid or require authentication; skip this clip |
| Handspeak site blocked/slow | Use VPN or try again later |
| Too many variants (e.g., 10+ versions of same gloss) | Pickup 2-3 best quality ones; skip rest |
| Unsure about gloss (looks similar to another) | Check multiple Handspeak entries or reference sign language dictionary |

---

## Handspeak vs. Other Sources

**Advantages of Handspeak**:
- ✅ Consistent lighting & background
- ✅ Clear, educational videos
- ✅ No licensing issues (public domain equivalent)
- ✅ Easy to browse and spot-check

**Limitations**:
- ❌ Limited to main signs (not all inflections)
- ❌ May have fewer diverse signers than ASLLVD
- ❌ Some glosses may have only 1 entry

**Strategy if gloss not available on Handspeak**: Fall back to ASL-LEX (second priority source)

---

## Expected Outcome

After Handspeak collection:
- **HELLO**: 6 → ~10 clips (4 from Handspeak)
- **THANK-YOU**: 7 → ~11 clips (4 from Handspeak)
- **Others**: +2 each from Handspeak = ~10-15 total new clips

**Next step after completion**:
1. Combine with ASLLVD clips (~10 clips)
2. Total new clips: ~20-25
3. Still need: ~50-55 from ASL-LEX + YouTube fallback

---

## Estimated Timeline

- 🔴 HELLO: 8 min (quality check + 3-4 clips)
- 🔴 THANK-YOU: 8 min (quality check + 3-4 clips)
- 🟠 4 HIGH glosses × 5 min each: 20 min (2 clips each)
- 📋 Collection log entry: 1 min per clip (~15 clips × 1 min) = 15 min
- 🔍 Verification & dedup check: 10 min
- **Total: ~60 minutes** (allows buffer for network slowdowns, searching for alternatives)

---

**Status**: ✅ **Guide ready | Awaiting manual Handspeak curation**  
**Priority**: 🔴 Complete URGENT (HELLO, THANK-YOU) first
"""
    
    return guide


def generate_collection_tracking_template() -> str:
    """Generate collection log CSV template."""
    
    header = "gloss,source,local_filename,handspeak_url,duration_sec,signer_desc,quality_rating,notes\n"
    
    # Pre-filled template rows for URGENT glosses
    templates = [
        "HELLO,handspeak,,https://www.handspeak.com/word/search/?q=hello,,unknown,TBD,\n",
        "HELLO,handspeak,,https://www.handspeak.com/word/search/?q=hello,,unknown,TBD,\n",
        "HELLO,handspeak,,https://www.handspeak.com/word/search/?q=hello,,unknown,TBD,\n",
        "THANK-YOU,handspeak,,https://www.handspeak.com/word/search/?q=thank+you,,unknown,TBD,\n",
        "THANK-YOU,handspeak,,https://www.handspeak.com/word/search/?q=thank+you,,unknown,TBD,\n",
        "THANK-YOU,handspeak,,https://www.handspeak.com/word/search/?q=thank+you,,unknown,TBD,\n",
    ]
    
    return header + "".join(templates)


def main():
    """Generate Handspeak curation guide and templates."""
    print("\n" + "=" * 70)
    print("HANDSPEAK MANUAL CURATION GUIDE GENERATION")
    print("=" * 70)
    
    # Generate and save guide
    print("\n📋 Generating Handspeak curation guide...")
    guide = generate_handspeak_curation_guide()
    
    guide_path = REPORT_DIR / "handspeak_curation_guide.md"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(guide_path, "w", encoding="utf-8") as f:
        f.write(guide)
    print(f"✅ Guide saved: {guide_path}")
    
    # Generate collection template
    print("\n📋 Generating collection log template...")
    template = generate_collection_tracking_template()
    
    template_path = REPORT_DIR / "handspeak_collection_log_template.csv"
    with open(template_path, "w", encoding="utf-8") as f:
        f.write(template)
    print(f"✅ Template saved: {template_path}")
    
    print("\n" + "=" * 70)
    print("HANDSPEAK CURATION GUIDE READY")
    print("=" * 70)
    print(f"\n📖 Full guide: {guide_path}")
    print(f"📋 Log template: {template_path}")
    print("\n🚀 Next: Follow the guide to manually collect Handspeak clips")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
