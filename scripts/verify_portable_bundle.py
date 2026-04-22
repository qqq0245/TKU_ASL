from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports" / "portable_bundle_validation"


def run_step(name: str, cmd: list[str], *, env: dict[str, str] | None = None) -> dict:
    start = time.time()
    completed = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    duration = round(time.time() - start, 2)
    return {
        "name": name,
        "command": cmd,
        "returncode": completed.returncode,
        "duration_sec": duration,
        "stdout": completed.stdout[-8000:],
        "stderr": completed.stderr[-8000:],
        "ok": completed.returncode == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the portable-bundle validation suite.")
    parser.add_argument("--tag", default=f"portable_verify_{time.strftime('%Y%m%d_%H%M%S')}")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")

    py_compile_targets = [
        "stitch/app/main.py",
        "stitch/app/ui/main_window.py",
        "stitch/app/ui/pages/video_page.py",
        "stitch/app/services/inference_bridge.py",
        "stitch/app/services/inference_service.py",
        "scripts/infer_sentence_demo.py",
        "scripts/run_demo_showcase.py",
        "scripts/stitch_smoke_test.py",
        "scripts/capture_ui_interactive_validation.py",
        "scripts/eval_skeleton.py",
        "scripts/eval_rgb.py",
        "scripts/eval_fusion.py",
    ]

    steps = [
        run_step("py_compile_active_surface", [sys.executable, "-m", "py_compile", *py_compile_targets], env=env),
        run_step("ui_smoke_test", [sys.executable, "scripts/stitch_smoke_test.py"], env=env),
        run_step("eval_skeleton_smoke", [sys.executable, "scripts/eval_skeleton.py", "--smoke"], env=env),
        run_step("eval_rgb_smoke", [sys.executable, "scripts/eval_rgb.py", "--smoke"], env=env),
        run_step("eval_fusion_smoke", [sys.executable, "scripts/eval_fusion.py", "--smoke"], env=env),
        run_step("run_demo_showcase", [sys.executable, "scripts/run_demo_showcase.py", "--tag", args.tag], env=env),
        run_step("ui_interactive_validation", [sys.executable, "scripts/capture_ui_interactive_validation.py"], env=env),
    ]

    summary = {
        "bundle_root": str(PROJECT_ROOT),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tag": args.tag,
        "steps": steps,
        "all_passed": all(step["ok"] for step in steps),
    }

    json_path = REPORT_DIR / f"portable_bundle_validation_{args.tag}.json"
    md_path = REPORT_DIR / f"portable_bundle_validation_{args.tag}.md"
    latest_json_path = REPORT_DIR / "portable_bundle_validation_latest.json"
    latest_md_path = REPORT_DIR / "portable_bundle_validation_latest.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    latest_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Portable Bundle Validation",
        "",
        f"- tag: `{args.tag}`",
        f"- bundle_root: `{PROJECT_ROOT}`",
        f"- all_passed: `{summary['all_passed']}`",
        "",
        "## Steps",
        "",
    ]
    for step in steps:
        lines.extend(
            [
                f"### {step['name']}",
                "",
                f"- ok: `{step['ok']}`",
                f"- returncode: `{step['returncode']}`",
                f"- duration_sec: `{step['duration_sec']}`",
                f"- command: `{ ' '.join(step['command']) }`",
                "",
                "```text",
                (step["stdout"] or step["stderr"] or "").strip(),
                "```",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    latest_md_path.write_text("\n".join(lines), encoding="utf-8")

    print(json_path)
    print(md_path)
    print(latest_json_path)
    print(latest_md_path)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
