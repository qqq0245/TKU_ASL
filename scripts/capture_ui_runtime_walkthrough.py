from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "stitch"))

from PyQt6.QtWidgets import QApplication

from app.services.inference_service import InferenceService
from app.services.profile_loader import set_project_root
from app.ui.main_window import MainWindow
from app.ui.pages.video_page import _FIXED_DECODE_MODE

set_project_root(ROOT)


def _capture(window: MainWindow, output_path: Path) -> None:
    QApplication.processEvents()
    window.grab().save(str(output_path))


def _run_case(
    *,
    app: QApplication,
    output_dir: Path,
    video_path: Path,
    tag: str,
    model_name: str,
    decode_mode: str,
    allow_fallback: bool,
    enable_llm: bool,
) -> dict[str, object]:
    window = MainWindow()
    window.resize(1600, 900)
    window.navigation.navigate("video")
    page = window.video_page
    page._on_file_selected(str(video_path))
    page.model_combo.setCurrentIndex(0 if model_name == "fusion" else 1)
    page.fallback_check.setChecked(bool(allow_fallback))
    page.llm_check.setChecked(bool(enable_llm))
    window.show()

    before_path = output_dir / f"{tag}_01_selected.png"
    _capture(window, before_path)

    page.set_progress("實際推論中")
    progress_path = output_dir / f"{tag}_02_in_progress.png"
    _capture(window, progress_path)

    service = InferenceService()
    result = service.predict_sentence_demo_video(
        str(video_path),
        model_name=model_name,
        decode_mode=decode_mode,
        allow_fallback=allow_fallback,
        enable_llm=enable_llm,
    )
    page.update_result(result)
    result_path = output_dir / f"{tag}_03_result.png"
    _capture(window, result_path)

    case_summary = {
        "tag": tag,
        "video_path": str(video_path),
        "artifacts": [
            str(before_path),
            str(progress_path),
            str(result_path),
        ],
        "request": {
            "model_name": model_name,
            "decode_mode": _FIXED_DECODE_MODE,
            "allow_fallback": allow_fallback,
            "enable_llm": enable_llm,
        },
        "result": {
            "main_result": result.main_result,
            "model_used": result.model_used,
            "decode_mode": result.decode_mode,
            "fallback_used": result.fallback_used,
            "fallback_attempted": result.fallback_attempted,
            "fallback_reason": result.fallback_reason,
            "final_decision_confidence": result.final_decision_confidence,
            "summary_path": result.summary_path,
            "log_path": result.log_path,
        },
    }

    window.close()
    return case_summary


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    output_dir = ROOT / "reports" / "ui_walkthrough"
    output_dir.mkdir(parents=True, exist_ok=True)

    normal_video = ROOT / "dataset" / "processed" / "final29" / "demo_inputs_v2" / "sentence2_STUDENT_STUDY_BOOK_v2_pause.mp4"
    if not normal_video.is_file():
        raise FileNotFoundError(normal_video)
    fallback_video = ROOT / "連續" / "STUDENT STUDY BOOK_2.mp4"
    if not fallback_video.is_file():
        raise FileNotFoundError(fallback_video)

    cases = [
        _run_case(
            app=app,
            output_dir=output_dir,
            video_path=normal_video,
            tag="normal_demo",
            model_name="fusion",
            decode_mode="constrained_demo",
            allow_fallback=True,
            enable_llm=False,
        ),
        _run_case(
            app=app,
            output_dir=output_dir,
            video_path=fallback_video,
            tag="fallback_adopted_demo",
            model_name="rgb",
            decode_mode="constrained_demo",
            allow_fallback=True,
            enable_llm=False,
        ),
    ]

    summary_path = output_dir / "walkthrough_summary.json"
    summary_path.write_text(json.dumps({"cases": cases}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(output_dir)
    app.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
