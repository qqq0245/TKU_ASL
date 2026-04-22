from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "stitch"))

from PyQt6.QtWidgets import QApplication

from app.models.app_state import CandidateResult, RecognitionResult, UncertainSegment
from app.services.profile_loader import set_project_root
from app.ui.main_window import MainWindow

set_project_root(ROOT)


def build_demo_result(candidate_count: int) -> RecognitionResult:
    candidates = []
    for idx in range(candidate_count):
        candidates.append(
            CandidateResult(
                label=f"CANDIDATE {idx + 1} STUDENT STUDY BOOK",
                score=max(8.0, 94.0 - idx * 3.5),
                source="constrained template" if idx < 3 else "alternate ranking",
                detail="avg token score=0.785 | matched windows=18/24",
            )
        )
    return RecognitionResult(
        main_result="STUDENT STUDY BOOK",
        confidence_level="高",
        raw_model_confidence=31.4,
        final_decision_confidence=78.5,
        time_range="0.0s - 2.8s",
        status_text="辨識完成",
        model_used="fusion",
        decode_mode="constrained_demo",
        fallback_used=False,
        llm_enabled=True,
        llm_model="fallback-demo",
        raw_tokens=["STUDENT", "STUDY", "BOOK"],
        llm_final_text="The student is studying from a book.",
        llm_notes=["template candidates visible", "manual correction available"],
        quality_tip="候選句與單字修正區已載入。",
        candidate_results=candidates,
        uncertain_segments=[
            UncertainSegment(segment_index=0, current_choice="STUDENT", options=["STUDENT", "LEARN"], reason="low top1-top2 margin"),
            UncertainSegment(segment_index=1, current_choice="STUDY", options=["STUDY", "SCHOOL"], reason="template ambiguity"),
            UncertainSegment(segment_index=2, current_choice="BOOK", options=["BOOK", "WORK"], reason="low confidence"),
        ],
        confidence_notes=["final decision uses sentence-level heuristic confidence"],
    )


def build_result_from_summary(summary_path: Path) -> RecognitionResult:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    candidates = [
        CandidateResult(
            label=str(item.get("label", "")),
            score=float(item.get("score", 0.0) or 0.0),
            source=str(item.get("source", "")),
            detail=str(item.get("detail", "")),
        )
        for item in payload.get("template_candidates", [])
    ]
    segments = [
        UncertainSegment(
            segment_index=int(item.get("segment_index", idx)),
            current_choice=str(item.get("current_choice", "")),
            options=[str(option) for option in item.get("options", [])[:3]],
            reason=str(item.get("reason", "")),
            start_sec=float(item.get("start_sec", 0.0) or 0.0),
            end_sec=float(item.get("end_sec", 0.0) or 0.0),
        )
        for idx, item in enumerate(payload.get("uncertain_segments", []))
    ]
    conf = payload.get("confidence_summary", {}) or {}
    summary_name = summary_path.parent.name
    llm_note = "runtime evidence snapshot"
    if payload.get("fallback_used"):
        llm_note = "runtime fallback accepted"
    elif payload.get("fallback_attempted"):
        llm_note = "runtime fallback attempted"
    return RecognitionResult(
        main_result=str(payload.get("output_text", "")) or "尚未辨識",
        confidence_level="高" if float(conf.get("final_decision_confidence", 0.0) or 0.0) >= 0.75 else "中",
        raw_model_confidence=round(float(conf.get("raw_model_confidence", 0.0) or 0.0) * 100.0, 1),
        final_decision_confidence=round(float(conf.get("final_decision_confidence", 0.0) or 0.0) * 100.0, 1),
        time_range=Path(str(payload.get("input_path", ""))).name,
        status_text="辨識完成" if payload.get("success", False) else "辨識失敗",
        model_used=str(payload.get("model_used", "")),
        decode_mode=str(payload.get("decode_mode", "")),
        fallback_used=bool(payload.get("fallback_used", False)),
        fallback_attempted=bool(payload.get("fallback_attempted", False)),
        fallback_reason=str(payload.get("fallback_reason", "")),
        llm_enabled=False,
        raw_tokens=[str(token) for token in payload.get("raw_tokens", [])],
        llm_final_text=str(payload.get("output_text", "")),
        llm_notes=[llm_note, summary_name],
        quality_tip=f"Snapshot from {summary_name}",
        candidate_results=candidates,
        uncertain_segments=segments,
        confidence_notes=[str(note) for note in payload.get("confidence_notes", [])],
        summary_path=str(summary_path),
        log_path=str(payload.get("log_path", "")),
        sequence_path=str(payload.get("raw_sequence_path", "")),
        window_path=str(payload.get("raw_window_path", "")),
    )


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    output_dir = ROOT / "reports" / "ui_snapshots"
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        ("normal_1280x720", 1280, 720, 4),
        ("maximized_1600x900", 1600, 900, 8),
        ("fullscreen_1920x1080", 1920, 1080, 14),
    ]

    for tag, width, height, candidate_count in cases:
        window = MainWindow()
        window.navigation.navigate("video")
        page = window.video_page
        window.resize(width, height)
        page.update_result(build_demo_result(candidate_count))
        window.show()
        app.processEvents()
        image_path = output_dir / f"{tag}.png"
        window.grab().save(str(image_path))
        window.close()

    runtime_cases = [
        (
            "real_attempted_fallback_1600x900",
            1600,
            900,
            ROOT / "demo_outputs" / "final29_showcase" / "ui_runs" / "20260420_144136_629996" / "run_summary.json",
        ),
        (
            "real_adopted_fallback_1600x900",
            1600,
            900,
            ROOT / "demo_outputs" / "final29_showcase" / "ui_runs" / "20260420_145554_831714" / "run_summary.json",
        ),
    ]

    for tag, width, height, summary_path in runtime_cases:
        if not summary_path.is_file():
            continue
        window = MainWindow()
        window.navigation.navigate("video")
        page = window.video_page
        window.resize(width, height)
        page.update_result(build_result_from_summary(summary_path))
        window.show()
        app.processEvents()
        image_path = output_dir / f"{tag}.png"
        window.grab().save(str(image_path))
        window.close()

    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
