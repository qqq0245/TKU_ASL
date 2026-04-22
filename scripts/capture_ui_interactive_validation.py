from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "stitch"))

from PyQt6.QtWidgets import QApplication, QPushButton

from app.models.app_state import RecognitionResult
from app.services.profile_loader import set_project_root
from app.ui.main_window import MainWindow
from app.ui.pages.video_page import _FIXED_DECODE_MODE

set_project_root(ROOT)


def _capture(window: MainWindow, output_path: Path) -> None:
    QApplication.processEvents()
    window.grab().save(str(output_path))


def _wait_until(predicate, *, timeout_s: float = 30.0, interval_s: float = 0.05) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        QApplication.processEvents()
        if predicate():
            return True
        time.sleep(interval_s)
    QApplication.processEvents()
    return False


def _run_inference(window: MainWindow, *, timeout_s: float = 120.0) -> RecognitionResult:
    page = window.video_page
    page.start_button.click()
    ok = _wait_until(
        lambda: window.video_controller._worker is None and window.state.video_result.status_text.startswith("辨識完成"),
        timeout_s=timeout_s,
    )
    if not ok:
        raise TimeoutError("Timed out waiting for video inference to finish.")
    return window.state.video_result


def _select_alternative(page, *, preferred_segment: int | None = None, fallback_to_current: bool = False) -> tuple[int, str]:
    segments = list(page.uncertainty_panel._segments)
    if not segments:
        raise RuntimeError("No uncertain segments available for correction validation.")
    ordered = segments
    if preferred_segment is not None:
        ordered = sorted(segments, key=lambda seg: 0 if seg.segment_index == preferred_segment else 1)
    for segment in ordered:
        unique_options: list[str] = []
        for option in segment.options:
            if option not in unique_options:
                unique_options.append(option)
        alternatives = [option for option in unique_options if option != segment.current_choice]
        if alternatives:
            return segment.segment_index, alternatives[0]
        if fallback_to_current and unique_options:
            return segment.segment_index, unique_options[0]
    raise RuntimeError("Could not find a usable correction option.")


def _select_second_choice(page, segment_index: int, first_choice: str, current_choice: str) -> str:
    for segment in page.uncertainty_panel._segments:
        if segment.segment_index != segment_index:
            continue
        unique_options: list[str] = []
        for option in segment.options:
            if option not in unique_options:
                unique_options.append(option)
        for option in unique_options:
            if option != first_choice and option != current_choice:
                return option
        return current_choice
    raise RuntimeError(f"Segment {segment_index} not found.")


def _click_segment_option(page, *, segment_index: int, option_text: str) -> None:
    panel = page.uncertainty_panel
    for idx in range(panel.body_layout.count()):
        card = panel.body_layout.itemAt(idx).widget()
        if card is None:
            continue
        labels = [label.text() for label in card.findChildren(type(panel.title))]
        if not any(f"片段 {segment_index} |" in text for text in labels):
            continue
        for button in card.findChildren(QPushButton):
            if button.text() == option_text:
                button.click()
                QApplication.processEvents()
                return
    raise RuntimeError(f"Could not find button for segment={segment_index}, option={option_text}")


def _load_quick_demo(window: MainWindow, label: str) -> None:
    button = next(button for button in window.video_page.quick_buttons if button.text() == label)
    button.click()
    QApplication.processEvents()


def _route_default_case(app: QApplication, output_dir: Path) -> dict[str, object]:
    window = MainWindow()
    window.resize(1600, 900)
    window.navigation.navigate("video")
    window.show()
    _load_quick_demo(window, "MOTHER DRINK WATER")
    selected_path = output_dir / "route_default_01_selected.png"
    _capture(window, selected_path)

    requested = {
        "model_name": window.video_page.model_combo.currentData(),
        "decode_mode": _FIXED_DECODE_MODE,
        "allow_fallback": window.video_page.fallback_check.isChecked(),
        "enable_llm": window.video_page.llm_check.isChecked(),
    }
    result = _run_inference(window)
    result_path = output_dir / "route_default_02_result.png"
    _capture(window, result_path)

    payload = {
        "case": "route_default_ui_alignment",
        "artifacts": [str(selected_path), str(result_path)],
        "request": requested,
        "result": {
            "main_result": result.main_result,
            "model_used": result.model_used,
            "decode_mode": result.decode_mode,
            "fallback_used": result.fallback_used,
            "fallback_attempted": result.fallback_attempted,
            "summary_path": result.summary_path,
            "run_dir": result.run_dir,
        },
    }
    window.close()
    return payload


def _slow_correction_case(app: QApplication, output_dir: Path) -> dict[str, object]:
    window = MainWindow()
    window.resize(1600, 900)
    window.navigation.navigate("video")
    window.show()
    _load_quick_demo(window, "STUDENT STUDY BOOK")
    base_result = _run_inference(window)
    before_path = output_dir / "correction_slow_01_result.png"
    _capture(window, before_path)

    original = window.inference_service.re_run_llm_postprocess_with_tokens

    def slow_wrapper(*, corrected_tokens, last_result):
        time.sleep(1.2)
        return original(corrected_tokens=corrected_tokens, last_result=last_result)

    window.inference_service.re_run_llm_postprocess_with_tokens = slow_wrapper
    segment_index, choice = _select_alternative(window.video_page)
    _click_segment_option(window.video_page, segment_index=segment_index, option_text=choice)
    _wait_until(lambda: window.video_controller._correction_worker is not None, timeout_s=3.0)
    progress_path = output_dir / "correction_slow_02_in_progress.png"
    _capture(window, progress_path)
    ok = _wait_until(lambda: window.video_controller._correction_worker is None, timeout_s=20.0)
    if not ok:
        raise TimeoutError("Timed out waiting for slow correction to finish.")
    completed_path = output_dir / "correction_slow_03_completed.png"
    _capture(window, completed_path)

    corrected_path = Path(base_result.run_dir) / "llm" / "corrected_result.json"
    final_result_path = Path(base_result.run_dir) / "llm" / "final_result.txt"
    corrected_payload = json.loads(corrected_path.read_text(encoding="utf-8"))

    payload = {
        "case": "slow_correction_success",
        "artifacts": [str(before_path), str(progress_path), str(completed_path)],
        "selection": {
            "segment_index": segment_index,
            "choice": choice,
        },
        "ui_state": {
            "main_result_label": window.video_page.result_card.main_result_label.text(),
            "runtime_status": window.video_page.runtime_status_label.text(),
            "llm_note": window.video_page.llm_note_label.text(),
        },
        "artifact_checks": {
            "corrected_result_path": str(corrected_path),
            "final_result_path": str(final_result_path),
            "corrected_status": corrected_payload.get("status", ""),
            "final_tokens": corrected_payload.get("final_tokens", []),
            "natural_text": corrected_payload.get("natural_text", ""),
        },
    }
    window.close()
    return payload


def _timeout_correction_case(app: QApplication, output_dir: Path) -> dict[str, object]:
    window = MainWindow()
    window.resize(1600, 900)
    window.navigation.navigate("video")
    window.show()
    _load_quick_demo(window, "STUDENT STUDY BOOK")
    base_result = _run_inference(window)
    before_path = output_dir / "correction_timeout_01_result.png"
    _capture(window, before_path)

    def timeout_wrapper(*, corrected_tokens, last_result):
        time.sleep(0.8)
        raise TimeoutError("simulated timeout")

    window.inference_service.re_run_llm_postprocess_with_tokens = timeout_wrapper
    segment_index, choice = _select_alternative(window.video_page)
    _click_segment_option(window.video_page, segment_index=segment_index, option_text=choice)
    _wait_until(lambda: window.video_controller._correction_worker is not None, timeout_s=3.0)
    progress_path = output_dir / "correction_timeout_02_in_progress.png"
    _capture(window, progress_path)
    ok = _wait_until(lambda: window.video_controller._correction_worker is None, timeout_s=10.0)
    if not ok:
        raise TimeoutError("Timed out waiting for timeout correction case to finish.")
    error_path = output_dir / "correction_timeout_03_error.png"
    _capture(window, error_path)

    corrected_path = Path(base_result.run_dir) / "llm" / "corrected_result.json"
    corrected_payload = json.loads(corrected_path.read_text(encoding="utf-8"))

    payload = {
        "case": "timeout_correction_failure",
        "artifacts": [str(before_path), str(progress_path), str(error_path)],
        "selection": {
            "segment_index": segment_index,
            "choice": choice,
        },
        "ui_state": {
            "main_result_label": window.video_page.result_card.main_result_label.text(),
            "runtime_status": window.video_page.runtime_status_label.text(),
            "llm_note": window.video_page.llm_note_label.text(),
        },
        "artifact_checks": {
            "corrected_result_path": str(corrected_path),
            "corrected_status": corrected_payload.get("status", ""),
            "llm_error_message": corrected_payload.get("llm_error_message", ""),
            "final_tokens": corrected_payload.get("final_tokens", []),
        },
    }
    window.close()
    return payload


def _rapid_reclick_case(app: QApplication) -> dict[str, object]:
    window = MainWindow()
    window.resize(1600, 900)
    window.navigation.navigate("video")
    window.show()
    _load_quick_demo(window, "STUDENT STUDY BOOK")
    base_result = _run_inference(window)

    original = window.inference_service.re_run_llm_postprocess_with_tokens
    segment_index, first_choice = _select_alternative(window.video_page)
    current_choice = next(
        segment.current_choice
        for segment in window.video_page.uncertainty_panel._segments
        if segment.segment_index == segment_index
    )
    second_choice = _select_second_choice(window.video_page, segment_index, first_choice, current_choice)

    def staggered_wrapper(*, corrected_tokens, last_result):
        chosen = corrected_tokens[segment_index] if segment_index < len(corrected_tokens) else ""
        if chosen == first_choice:
            time.sleep(1.5)
        else:
            time.sleep(0.2)
        return original(corrected_tokens=corrected_tokens, last_result=last_result)

    window.inference_service.re_run_llm_postprocess_with_tokens = staggered_wrapper
    _click_segment_option(window.video_page, segment_index=segment_index, option_text=first_choice)
    _wait_until(lambda: window.video_controller._correction_worker is not None, timeout_s=3.0)
    _click_segment_option(window.video_page, segment_index=segment_index, option_text=second_choice)
    ok = _wait_until(lambda: window.video_controller._correction_worker is None, timeout_s=20.0)
    if not ok:
        raise TimeoutError("Timed out waiting for rapid re-click validation.")
    time.sleep(1.7)
    QApplication.processEvents()

    corrected_path = Path(base_result.run_dir) / "llm" / "corrected_result.json"
    corrected_payload = json.loads(corrected_path.read_text(encoding="utf-8"))

    payload = {
        "case": "rapid_reclick_last_choice_wins",
        "selection": {
            "segment_index": segment_index,
            "first_choice": first_choice,
            "second_choice": second_choice,
            "current_choice": current_choice,
        },
        "final_ui": {
            "main_result_label": window.video_page.result_card.main_result_label.text(),
            "runtime_status": window.video_page.runtime_status_label.text(),
        },
        "artifact_checks": {
            "corrected_result_path": str(corrected_path),
            "final_tokens": corrected_payload.get("final_tokens", []),
            "natural_text": corrected_payload.get("natural_text", ""),
        },
    }
    window.close()
    return payload


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    output_dir = ROOT / "reports" / "ui_interactive_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        _route_default_case(app, output_dir),
        _slow_correction_case(app, output_dir),
        _timeout_correction_case(app, output_dir),
        _rapid_reclick_case(app),
    ]

    summary_path = output_dir / "interactive_validation_summary.json"
    summary_path.write_text(
        json.dumps({"cases": cases}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(summary_path)
    app.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
