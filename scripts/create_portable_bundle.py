from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class CopyItem:
    source: str
    target: str | None = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_NAME = f"TKU_ASL_portable_bundle_{datetime.now().strftime('%Y%m%d')}"

ACTIVE_ITEMS: list[CopyItem] = [
    CopyItem("AGENTS.md"),
    CopyItem(".gitignore"),
    CopyItem("README_DEMO.md"),
    CopyItem("README.md"),
    CopyItem("README_UI_INFERENCE.md"),
    CopyItem("README_LLM_UI.md"),
    CopyItem("README_PORTABLE_BUNDLE.md"),
    CopyItem("requirements_portable.txt"),
    CopyItem("run_demo_showcase.bat"),
    CopyItem("run_ui_inference_diagnosis.bat"),
    CopyItem(".github"),
    CopyItem("configs"),
    CopyItem("scripts"),
    CopyItem("llm"),
    CopyItem("stitch"),
    CopyItem("checkpoints/final29"),
    CopyItem("dataset/manifests/final29_manifest.csv"),
    CopyItem("dataset/manifests/phase2/final29_manifest_phase2_latest.csv"),
    CopyItem("dataset/processed/final29"),
    CopyItem("demo_outputs/final29_showcase"),
    CopyItem("docs/project_execution_master.md"),
    CopyItem("docs/project_verification_matrix.md"),
    CopyItem("docs/project_inventory.md"),
    CopyItem("docs/project_runtime_surface.md"),
    CopyItem("docs/project_isolated_surface.md"),
    CopyItem("docs/report_inventory.md"),
    CopyItem("docs/system_reference_from_pdf.md"),
    CopyItem("docs/portable_bundle_inventory.md"),
    CopyItem("docs/github_upload_strategy.md"),
    CopyItem("reports/phase4"),
    CopyItem("reports/phase5"),
    CopyItem("reports/phase6"),
    CopyItem("reports/phase7"),
    CopyItem("reports/ui_interactive_validation"),
    CopyItem("reports/ui_snapshots"),
    CopyItem("reports/hard_negative_pairs"),
    CopyItem("reports/self_recorded_eval"),
]

LEGACY_ITEMS: list[CopyItem] = [
    CopyItem("src", "legacy/src"),
    CopyItem("scripts/legacy", "legacy/scripts"),
    CopyItem("train_core9_baseline.py", "legacy/root_scripts/train_core9_baseline.py"),
    CopyItem("train_core9_enhanced.py", "legacy/root_scripts/train_core9_enhanced.py"),
    CopyItem("train_core9_stage2.py", "legacy/root_scripts/train_core9_stage2.py"),
    CopyItem("train_core9_stage3.py", "legacy/root_scripts/train_core9_stage3.py"),
    CopyItem("train_core9_strategy_reset.py", "legacy/root_scripts/train_core9_strategy_reset.py"),
    CopyItem("audit_dataset.py", "legacy/root_scripts/audit_dataset.py"),
    CopyItem("build_manifest.py", "legacy/root_scripts/build_manifest.py"),
    CopyItem("demo_llm_sentence.py", "legacy/root_scripts/demo_llm_sentence.py"),
]

SKIP_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
}
SKIP_FILE_SUFFIXES = {
    ".pyc",
    ".pyo",
}


def should_skip(path: Path) -> bool:
    if any(part in SKIP_DIR_NAMES for part in path.parts):
        return True
    if path.suffix.lower() in SKIP_FILE_SUFFIXES:
        return True
    return False


def copy_path(src: Path, dst: Path) -> None:
    if should_skip(src):
        return
    if src.is_dir():
        for child in src.rglob("*"):
            if should_skip(child):
                continue
            rel = child.relative_to(src)
            target = dst / rel
            if child.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(child, target)
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def bundle_manifest(bundle_root: Path, copied_items: list[dict[str, str]]) -> dict:
    return {
        "bundle_name": bundle_root.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "bundle_root": str(bundle_root),
        "active_items": [item.source for item in ACTIVE_ITEMS],
        "legacy_items": [item.source for item in LEGACY_ITEMS],
        "copied_items": copied_items,
        "notes": [
            "Active runtime keeps original relative paths so scripts continue to work.",
            "Historical code is preserved under legacy/ for GitHub handoff without polluting the runnable mainline.",
            "Use scripts/verify_portable_bundle.py inside the bundle to re-run the machine validation set.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a portable ASL handoff bundle outside the repo root.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT.parent / DEFAULT_BUNDLE_NAME,
        help="Portable bundle destination directory",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete the destination first if it already exists",
    )
    args = parser.parse_args()

    bundle_root = args.output.resolve()
    if PROJECT_ROOT in bundle_root.parents or bundle_root == PROJECT_ROOT:
        raise SystemExit("Bundle output must be outside the current repository root.")

    if bundle_root.exists():
        if not args.force:
            raise SystemExit(f"Bundle destination already exists: {bundle_root}")
        shutil.rmtree(bundle_root)

    copied_items: list[dict[str, str]] = []

    for item in ACTIVE_ITEMS + LEGACY_ITEMS:
        src = PROJECT_ROOT / item.source
        if not src.exists():
            continue
        target_rel = Path(item.target or item.source)
        dst = bundle_root / target_rel
        copy_path(src, dst)
        copied_items.append({"source": str(src), "target": str(dst)})

    manifest_path = bundle_root / "bundle_manifest.json"
    manifest_path.write_text(
        json.dumps(bundle_manifest(bundle_root, copied_items), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(bundle_root)
    print(manifest_path)
    print(f"copied_items={len(copied_items)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
