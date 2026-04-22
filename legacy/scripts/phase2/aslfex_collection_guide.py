"""
Phase 2 ASL-LEX (aslfex) Supplementary Collection

ASL-LEX is an open-source ASL Lexicon database with:
- Diverse signers and regional variations
- Academic-quality video
- Citation-able sources
- Free download via GitHub

Target: 5-10 clips for remaining gaps
Reference: https://github.com/aslex/aslex.github.io
"""

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"


def generate_aslfex_collection_guide() -> str:
    """Generate guide for ASL-LEX collection."""
    
    guide = """# ASL-LEX (aslfex) Collection Guide

**Source**: ASL Lexicon (ASL-LEX) - Open Academic Database  
**URL**: https://github.com/aslex/aslex.github.io  
**Estimated Time**: 30 minutes (5-10 clips)

---

## What is ASL-LEX?

ASL-LEX is an **open-source database** of ASL videos maintained by academic researchers. Advantages:
- ✅ High quality (peer-reviewed)
- ✅ Diverse signers and regional variations
- ✅ Free to download
- ✅ Citable (includes authorship info)
- ✅ No copyright/licensing issues

Database structure:
- Videos organized by lexeme (ASL word)
- Each lexeme may have 1-5+ signer variations
- Searchable via JSON manifest

---

## Target Glosses (ASL-LEX Available)

Based on analysis, ASL-LEX likely has these from your desired list:

| Gloss | Priority | Target | Expected from ASL-LEX |
|-------|----------|--------|----------------------|
| FATHER | HIGH | 2 | Likely (kinship terms well-covered) |
| FRIEND | HIGH | 2 | Likely (common social relation) |
| HOME | HIGH | 2 | Likely (location/property concept) |
| EAT | HIGH | 1 | Possible (action verb) |
| HELP | HIGH | 1 | Possible (action verb) |
| CAR | HIGH | 1 | Possible (object/vehicle) |

**Total target**: 5-10 clips covering 2-4 glosses

---

## Collection Steps

### Step 1: Clone or Download ASL-LEX Database

Option A (Recommended - via Git):
```bash
cd dataset/
git clone https://github.com/aslex/aslex.github.io.git aslex_database
cd aslex_database
# Browse the videos directory
ls -la videos/
```

Option B (via Browser):
1. Visit https://github.com/aslex/aslex.github.io
2. Click "Code" → "Download ZIP"
3. Extract to `dataset/aslex_database/`

### Step 2: Browse Available Lexemes

The videos are organized by directory. Search for your glosses:

```bash
# Find all FATHER variants
find dataset/aslex_database/videos -iname "*father*" -type f

# Find all FRIEND variants
find dataset/aslex_database/videos -iname "*friend*" -type f

# Find all HOME variants
find dataset/aslex_database/videos -iname "*home*" -type f

# List available glosses (approximate)
ls dataset/aslex_database/videos/ | head -20
```

### Step 3: Download Target Clips

For each target gloss found:

```bash
# Copy FATHER variants
cp dataset/aslex_database/videos/father_v1.mp4 \\
   dataset/phase2_supplementary/phase2_aslfex/FATHER/father_aslfex_01.mp4

cp dataset/aslex_database/videos/father_v2.mp4 \\
   dataset/phase2_supplementary/phase2_aslfex/FATHER/father_aslfex_02.mp4

# Copy FRIEND variants (if available)
cp dataset/aslex_database/videos/friend_v1.mp4 \\
   dataset/phase2_supplementary/phase2_aslfex/FRIEND/friend_aslfex_01.mp4

# etc for other glosses...
```

### Step 4: Verify Copy Success

```bash
# Check all files copied (non-zero size)
du -h dataset/phase2_supplementary/phase2_aslfex/*/*

# Expected: 5-10 files, each 2-10 MB
```

---

## Coverage Expected from ASL-LEX

**High Confidence** (usually in ASL-LEX):
- FATHER, FRIEND, HOME (kinship, social, location terms)

**Medium Confidence** (may be in ASL-LEX):
- EAT, HELP, CAR (common nouns/verbs)

**Low Confidence** (may not be in ASL-LEX):
- HELLO, THANK-YOU (interjections; not primary lexicon focus)
- Please, SORRY (politeness markers; less likely)

**Strategy if gloss not found**:
→ Fall back to YouTube (Priority 4)

---

## Collection Log

After copying, create collection log:

```csv
gloss,source,local_filename,aslfex_original_url,quality_notes
FATHER,aslfex,father_aslfex_01.mp4,aslex.github.io/videos/father_v1.mp4,Diverse signer
FATHER,aslfex,father_aslfex_02.mp4,aslex.github.io/videos/father_v2.mp4,Casual variant
FRIEND,aslfex,friend_aslfex_01.mp4,aslex.github.io/videos/friend_v1.mp4,Standard form
...
```

---

## Citation

If using ASL-LEX clips in published work:

```
ASL-LEX Contributors. ASL Lexicon. Retrieved from 
https://github.com/aslex/aslex.github.io
```

Full citation details available at: https://github.com/aslex/aslex.github.io#citation

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Git clone too slow | Use Option B (browser download) instead |
| Videos directory not found | Check extraction location; should be `aslex_database/videos/` |
| Gloss not found in database | Expected for some glosses; use YouTube fallback |
| Video file corrupted after copy | Verify source file exists and re-copy |

---

## Timeline

- Clone/download database: 5 min
- Browse & identify targets: 5 min
- Copy files (5-10 clips): 5 min
- Verify & log: 5 min
- **Total: ~20 minutes**

---

**Expected Outcome**:
- FATHER: +1-2 clips
- FRIEND: +1-2 clips
- HOME: +1-2 clips
- Others: +0-2 clips
- **Total: 5-10 clips from ASL-LEX**

**Next if glosses not found**: Proceed to Priority 4 (YouTube fallback)
"""
    
    return guide


def main():
    """Generate ASL-LEX collection guide."""
    print("\n" + "=" * 70)
    print("ASL-LEX COLLECTION GUIDE GENERATION")
    print("=" * 70)
    
    guide = generate_aslfex_collection_guide()
    
    guide_path = REPORT_DIR / "aslfex_collection_guide.md"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(guide_path, "w", encoding="utf-8") as f:
        f.write(guide)
    
    print(f"\n✅ ASL-LEX guide saved: {guide_path}")
    print("\n" + "=" * 70)
    print("ASL-LEX COLLECTION GUIDE READY")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
