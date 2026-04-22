"""
Phase 2 Collection Orchestrator

Unified workflow for collecting supplementary clips from all sources:
1. ASLLVD (automated query + download)
2. Handspeak (manual curation guide)
3. ASL-LEX (database clone + copy)
4. YouTube (fallback if needed)

Output: Unified collection manifest + manifest integration
"""

import csv
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"
PHASE2_DIR = PROJECT_ROOT / "dataset" / "phase2_supplementary"


@dataclass
class CollectionStatus:
    """Track collection status for all sources."""
    source: str
    glosses_covered: list[str]
    clips_downloaded: int
    clips_target: int
    completion_pct: float
    estimated_remaining_time: int  # minutes


def generate_unified_collection_workflow() -> str:
    """Generate unified Phase 2 collection workflow."""
    
    workflow = """# Phase 2 Collection Workflow (Unified)

**Goal**: Collect 75 supplementary clips to bring all 11 low-resource glosses to 15+ clips  
**Sources** (in priority order):
1. ASLLVD (Boston University) → 15-25 clips
2. Handspeak (manual) → 10-15 clips
3. ASL-LEX (academic) → 5-10 clips
4. YouTube (fallback) → 5-10 clips

**Total Expected**: 35-60 clips (exceeds 75-clip target; stop when 11 glosses ≥15)

---

## Timeline & Sequencing

### Phase: ASLLVD (Priority 1)
**Estimated Time**: 45 minutes
**Expected Yield**: 15-25 clips

#### Steps
1. Run ASLLVD collection planner
   ```bash
   python scripts/fetch_asllvd_supplementary.py
   ```
   → Generates: `reports/phase2/asllvd_collection_plan.csv`

2. Review collection plan
   ```bash
   cat reports/phase2/asllvd_collection_plan.csv
   ```
   → 10-20 clips marked "ready_to_download"

3. Create download script (next step in codebase)
   ```bash
   python scripts/download_asllvd.py \\
     --plan reports/phase2/asllvd_collection_plan.csv \\
     --output dataset/phase2_supplementary/phase2_asllvd
   ```

4. Spot-check 5 random clips
   ```bash
   vlc dataset/phase2_supplementary/phase2_asllvd/HELLO/hello_*.mp4
   ```
   → Verify: clear hands, good lighting, 3-8 seconds

5. Update ASLLVD collection log

**Current Status**: ✅ Planner created | ⏳ Download awaiting next script

---

### Phase: Handspeak (Priority 2)
**Estimated Time**: 90 minutes
**Expected Yield**: 10-15 clips

#### Steps
1. Review Handspeak curation guide
   ```bash
   cat reports/phase2/handspeak_curation_guide.md
   ```
   → Instructions for manual download from handspeak.com

2. Create directories for clips
   ```bash
   mkdir -p dataset/phase2_supplementary/phase2_handspeak/{HELLO,THANK-YOU,FOOD,CAR,SORRY,PLEASE,EAT,HELP,FATHER,FRIEND,HOME}
   ```

3. Manual curation workflow
   - Open: https://www.handspeak.com/word/search/?q=hello
   - Download 3-4 best-quality videos for each URGENT + HIGH gloss
   - Save to: `dataset/phase2_supplementary/phase2_handspeak/[GLOSS]/[gloss]_handspeak_##.mp4`

4. Track downloads in collection log
   ```bash
   cat reports/phase2/handspeak_collection_log_template.csv
   ```
   → Update with actual downloaded clips

5. Verify all files (non-zero size)
   ```bash
   du -h dataset/phase2_supplementary/phase2_handspeak/*/*
   ```

**Current Status**: ✅ Guide + template ready | ⏳ Manual download awaiting execution

---

### Phase: ASL-LEX (Priority 3)
**Estimated Time**: 30 minutes
**Expected Yield**: 5-10 clips

#### Steps
1. Review ASL-LEX collection guide
   ```bash
   cat reports/phase2/aslfex_collection_guide.md
   ```

2. Clone ASL-LEX database (or download ZIP)
   ```bash
   cd dataset/
   git clone https://github.com/aslex/aslex.github.io.git aslex_database
   cd ..
   ```

3. Find and copy target glosses
   ```bash
   # Find available glosses
   find dataset/aslex_database/videos -name "*father*" -o -name "*friend*" -o -name "*home*"
   
   # Copy to phase2_aslfex
   cp dataset/aslex_database/videos/father*.mp4 \\
      dataset/phase2_supplementary/phase2_aslfex/FATHER/
   ```

4. Update ASL-LEX collection log

**Current Status**: ✅ Guide ready | ⏳ Database clone + copy awaiting execution

---

### Phase: YouTube (Priority 4, Fallback Only)
**Estimated Time**: 60 minutes (only if needed)
**Expected Yield**: 5-10 clips
**Trigger**: If Priorities 1-3 don't reach 75 clips total

#### Steps
1. Created step-by-step guide (if needed)
2. Search YouTube for "Learn ASL [GLOSS]"
3. Download from reputable educational channels (ASL That!)
4. Verify Creative Commons or educational use licensing

**Current Status**: ⏳ Guide not yet created | ⏳ Fallback only if needed

---

## Collection Status Tracking

After each phase, update unified status:

```csv
source,glosses_covered,clips_downloaded,target,pct_complete,remaining_time_min
asllvd,11,0,20,0%,45
handspeak,9,0,12,0%,90
aslfex,4,0,8,0%,30
youtube,0,0,0,0%,0
TOTAL,,0,75,0%,165
```

---

## Manifest Integration (Final Step)

Once collection reaches target (75 clips total OR all 11 glosses ≥15):

1. Copy all clips to consistent structure:
   ```bash
   find dataset/phase2_supplementary -name "*.mp4" \\
     | wc -l  # Should be ≥75
   ```

2. Generate unified Phase 2 manifest
   ```bash
   python scripts/integrate_phase2_manifest.py \\
     --source-dir dataset/phase2_supplementary \\
     --output dataset/manifests/final30_manifest_phase2.csv
   ```

3. Verify manifest
   ```bash
   python -c "
   import csv
   with open('dataset/manifests/final30_manifest_phase2.csv') as f:
       rows = list(csv.DictReader(f))
   glosses = set(r['gloss'] for r in rows if r['usable'] == 'yes')
   print(f'Total clips: {len(rows)}')
   print(f'Glosses: {len(glosses)}')
   print(f'All glosses ≥15: {all(len([r for r in rows if r[\"gloss\"]==g and r[\"usable\"]==\"yes\"]) >= 15 for g in glosses)}')
   "
   ```

4. Re-run Phase 2 supplementation with real data
   ```bash
   python scripts/phase2_supplementation.py \\
     --manifest dataset/manifests/final30_manifest_phase2_updated.csv \\
     --verify-all-glosses
   ```

---

## Quality Checkpoints

At each phase:
- [ ] All files exist (non-zero size)
- [ ] 5 random spot-checks pass quality check
- [ ] No duplicates against existing manifest
- [ ] Deduplication log created
- [ ] Collection log CSV updated

---

## Glosses Reaching 15 Clips (Target)

Track progress:

```
Progress Tracker (Update after each source):

HELLO:        6 + ? (ASLLVD) + ? (Handspeak) + ? (ASL-LEX) = ?/15
THANK-YOU:    7 + ? + ? + ? = ?/15
FOOD:         8 + ? + ? + ? = ?/15
CAR:          8 + ? + ? + ? = ?/15
SORRY:        8 + ? + ? + ? = ?/15
PLEASE:       8 + ? + ? + ? = ?/15
EAT:          9 + ? + ? + ? = ?/15
HELP:         9 + ? + ? + ? = ?/15
FATHER:       9 + ? + ? + ? = ?/15
FRIEND:       9 + ? + ? + ? = ?/15
HOME:         9 + ? + ? + ? = ?/15
```

**Stop collecting when**: All 11 glosses show ≥15 (or 75 total clips collected)

---

## Scripts Ready to Execute

✅ `scripts/fetch_asllvd_supplementary.py` - ASLLVD planning
✅ `scripts/handspeak_curation_guide.py` - Handspeak guide
✅ `scripts/aslfex_collection_guide.py` - ASL-LEX guide
⏳ `scripts/download_asllvd.py` - ASLLVD downloader (to create next)
⏳ `scripts/integrate_phase2_manifest.py` - Manifest integration (to create after collection)

---

## Estimated Total Timeline (All Sources)

| Source | Time | Clips | Status |
|--------|------|-------|--------|
| ASLLVD | 45 min | 15-25 | Ready |
| Handspeak | 90 min | 10-15 | Ready |
| ASL-LEX | 30 min | 5-10 | Ready |
| YouTube | 60 min (fallback) | 5-10 | If needed |
| Manifest Integration | 10 min | - | Ready |
| **TOTAL** | **~175 min** | **35-60** | **In progress** |

---

## Exit Condition

Phase 2 complete when:
- [x] ASLLVD: Planned and ready to download
- [x] Handspeak: Guide created, ready for manual curation
- [x] ASL-LEX: Guide created, ready to clone/copy
- [ ] All sources: Clips collected
- [ ] Manifest: Integrated and verified
- [ ] Each of 11 glosses: ≥15 clips confirmed

**Current Progress**: 🟢 3/7 steps complete (infrastructure ready)

---

## Next Human Actions Required

1. **Execute ASLLVD downloads** (automated or manual)
   - Use: `asllvd_collection_plan.csv`
   - Target: 15-25 clips from phases

2. **Manual Handspeak curation** (90 minutes)
   - Use: `handspeak_curation_guide.md`
   - Target: 10-15 high-quality clips

3. **Clone & copy ASL-LEX** (30 minutes)
   - Use: `aslfex_collection_guide.md`
   - Target: 5-10 clips if glosses available

4. **Manifest integration** (automated)
   - Once all clips collected, run manifest integration script

5. **Begin Phase 3 preprocessing** (automated)
   - Once manifest verified, proceed to preprocessing pipeline

---

**Status**: 🟢 **Phase 2 Collection Infrastructure Complete**  
**Next**: Execute collections from above sources
"""
    
    return workflow


def generate_collection_progress_tracker() -> str:
    """Generate collection progress tracking sheet."""
    
    tracker = """# Phase 2 Collection Progress Tracker

**Date Started**: 2026-04-07  
**Target**: 75 total clips OR all 11 glosses ≥15 clips

---

## Per-Gloss Progress

Track clips collected from each source:

| Gloss | Current | +ASLLVD | +Handspeak | +ASL-LEX | +YouTube | Final | Status |
|-------|---------|---------|------------|----------|----------|-------|--------|
| HELLO | 6 | _ | _ | _ | _ | _/15 | 🔴 URGENT |
| THANK-YOU | 7 | _ | _ | _ | _ | _/15 | 🔴 URGENT |
| FOOD | 8 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| CAR | 8 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| SORRY | 8 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| PLEASE | 8 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| EAT | 9 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| HELP | 9 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| FATHER | 9 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| FRIEND | 9 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| HOME | 9 | _ | _ | _ | _ | _/15 | 🟠 HIGH |
| **TOTAL** | **98** | **_** | **_** | **_** | **_** | **_/165** | |

---

## Source-Specific Tracking

### ASLLVD Phase
- [ ] Collection plan reviewed (`asllvd_collection_plan.csv`)
- [ ] Download script created
- [ ] Clips downloaded to `dataset/phase2_supplementary/phase2_asllvd/`
- [ ] Date completed: ___________
- [ ] Clips collected: _____ / 20
- [ ] Quality spot-checks passed: ___/5

### Handspeak Phase
- [ ] Curation guide reviewed (`handspeak_curation_guide.md`)
- [ ] Collection template printed (`handspeak_collection_log_template.csv`)
- [ ] Manual curation started
- [ ] Date completed: ___________
- [ ] Clips collected: _____ / 12
- [ ] Quality spot-checks passed: ___/5

### ASL-LEX Phase
- [ ] Collection guide reviewed (`aslfex_collection_guide.md`)
- [ ] Database cloned to `dataset/aslex_database/`
- [ ] Glosses searched and identified
- [ ] Date completed: ___________
- [ ] Clips collected: _____ / 8
- [ ] Quality spot-checks passed: ___/5

### YouTube Phase (if needed)
- [ ] Guide created (TBD)
- [ ] Searches performed
- [ ] Date completed: ___________
- [ ] Clips collected: _____ / variable

### Manifest Integration
- [ ] All source folders populated
- [ ] Deduplication completed
- [ ] Manifest integration script run
- [ ] Verification passed (all 11 glosses ≥15)
- [ ] Date completed: ___________

---

## Quality Gate Sign-offs

Each collection phase must pass:

```
Quality Criteria Checklist
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Source: _____________  Date: _____________

□ All files exist and are non-zero
□ 5 random spot-checks show clear hand formations
□ No visible blur or motion artifacts
□ Signer's face/head visible in frame
□ Consistent lighting (no shadows on hands)
□ Video length 3-10 seconds (typical signs)
□ No obvious duplicates (MD5 dedup skipped these)
□ Collection log CSV updated
□ Files organized by gloss:
  - dataset/phase2_supplementary/phase2_[source]/[GLOSS]/[gloss]_[source]_##.mp4

Sign-off: ____________  (Your name)
```

---

## Contingency Plans

### If ASLLVD download fails:
→ Skip to Handspeak (higher priority for URGENT glosses anyway)

### If Handspeak curation slow:
→ Focus on URGENT glosses (HELLO, THANK-YOU) first; others can come from ASL-LEX/YouTube

### If ASL-LEX lacks target glosses:
→ Proceed to YouTube fallback for those specific glosses

### If YouTube also lacks glosses:
→ Mark as unrecoverable; accept lower baseline for that gloss (still train with imbalance)

---

## Success Criteria (Phase 2 Complete)

- [x] ASLLVD collection planned ← DONE
- [x] Handspeak guide ready ← DONE
- [x] ASL-LEX guide ready ← DONE
- [ ] All three sources: clips collected
- [ ] All 11 low-resource glosses: ≥15 clips each
- [ ] Manifest integrated and verified
- [ ] No data corruption or missing files
- [ ] Ready → Phase 3 preprocessing

---

**Current Status**: 🟢 Planning phase complete | ⏳ Collection phase in progress
"""
    
    return tracker


def main():
    """Generate unified Phase 2 workflow documentation."""
    print("\n" + "=" * 70)
    print("PHASE 2 UNIFIED COLLECTION WORKFLOW GENERATION")
    print("=" * 70)
    
    # Generate workflow
    print("\n📋 Generating unified collection workflow...")
    workflow = generate_unified_collection_workflow()
    
    workflow_path = REPORT_DIR / "phase2_unified_collection_workflow.md"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(workflow_path, "w", encoding="utf-8") as f:
        f.write(workflow)
    print(f"✅ Workflow guide: {workflow_path}")
    
    # Generate progress tracker
    print("\n📊 Generating collection progress tracker...")
    tracker = generate_collection_progress_tracker()
    
    tracker_path = REPORT_DIR / "phase2_collection_progress_tracker.md"
    with open(tracker_path, "w", encoding="utf-8") as f:
        f.write(tracker)
    print(f"✅ Progress tracker: {tracker_path}")
    
    print("\n" + "=" * 70)
    print("PHASE 2 UNIFIED WORKFLOW COMPLETE")
    print("=" * 70)
    print(f"\n📖 Unified workflow: {workflow_path}")
    print(f"📊 Progress tracker: {tracker_path}")
    print("\n🚀 Ready to execute Phase 2 collection:")
    print("   1. ASLLVD (automated/planned)")
    print("   2. Handspeak (manual curation)")
    print("   3. ASL-LEX (clone + copy)")
    print("   4. YouTube (fallback if needed)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
