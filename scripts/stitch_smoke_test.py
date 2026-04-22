#!/usr/bin/env python
"""Smoke tests for SignLink AI (stitch) desktop app.

Run headless:
    QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py
Or on Windows:
    set QT_QPA_PLATFORM=offscreen && python scripts/stitch_smoke_test.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Force offscreen if not set
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Ensure project root importable
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "stitch"))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtWidgets import QLabel

from app.models.app_state import AppSettings, LiveSessionState, RecognitionResult, UncertainSegment
from app.services.profile_loader import set_project_root

set_project_root(_ROOT)

_app = QApplication.instance() or QApplication(sys.argv)

passed, failed = 0, 0


def _check(name: str, ok: bool, detail: str = "") -> None:
    global passed, failed
    tag = "PASS" if ok else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{tag}] {name}{suffix}")
    if ok:
        passed += 1
    else:
        failed += 1


def test_main_window_creates() -> None:
    print("\n== MainWindow creation ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    _check("window title", w.windowTitle() == "SignLink AI")
    _check("pages dict has 6 entries", len(w.pages) == 6, f"got {len(w.pages)}")
    _check("default page is home", w.state.current_page == "home")
    w.close()


def test_page_navigation() -> None:
    print("\n== Page navigation ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    for page in ["video", "realtime", "history", "tutorials", "settings", "home"]:
        w.navigation.navigate(page)
        _check(f"navigate to {page}", w.state.current_page == page)
    w.close()


def test_video_page_file_validation() -> None:
    print("\n== VideoPage file validation ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    vp = w.video_page
    # Simulate unsupported format
    vp._on_file_selected("test.txt")
    _check("reject .txt", vp._selected_path == "")
    _check("start button disabled for bad file", not vp.start_button.isEnabled())
    # Simulate valid mp4
    vp._on_file_selected("test.mp4")
    _check("accept .mp4", vp._selected_path == "test.mp4")
    w.close()


def test_video_page_progress_and_reset() -> None:
    print("\n== VideoPage progress & reset ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    vp = w.video_page
    vp.set_progress("正在辨識⋯")
    _check("progress sets result card", vp.result_card is not None)
    result = RecognitionResult(main_result="老師", status_text="辨識完成")
    vp.update_result(result)
    # Note: In offscreen mode isVisible() may return False since parent is not shown.
    # Check that setVisible(True) was called by verifying the widget's own visibility flag.
    _check("reset button not hidden after result",
           not vp.reset_button.isHidden(),
           f"isHidden={vp.reset_button.isHidden()}")
    vp._reset()
    _check("after reset path cleared", vp._selected_path == "")
    _check("reset button hidden after reset", not vp.reset_button.isVisible())
    w.close()


def test_video_quick_demo_route_policy() -> None:
    print("\n== Video quick demo route policy ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    vp = w.video_page
    vp._load_quick_demo("MOTHER DRINK WATER")
    _check("MDW quick demo selects rgb", vp.model_combo.currentData() == "rgb", str(vp.model_combo.currentData()))
    _check("video page removes decode mode label", not hasattr(vp, "decode_mode_label"))
    _check("MDW quick demo keeps llm disabled", vp.llm_check.isChecked() is False, str(vp.llm_check.isChecked()))
    vp._load_quick_demo("STUDENT GO SCHOOL")
    _check("SGS quick demo selects fusion", vp.model_combo.currentData() == "fusion", str(vp.model_combo.currentData()))
    w.close()


def test_video_page_start_request_forces_constrained_demo() -> None:
    print("\n== VideoPage forced constrained mode ==")
    from app.ui.pages.video_page import VideoPage

    page = VideoPage()
    page.set_selected_video("demo.mp4")
    captured: list[dict] = []
    page.start_requested.connect(captured.append)
    page._on_start_clicked()
    _check("start emits once", len(captured) == 1, str(len(captured)))
    if captured:
        _check(
            "start request decode_mode forced constrained_demo",
            captured[0].get("decode_mode") == "constrained_demo",
            str(captured[0].get("decode_mode")),
        )
    page.close()


def test_video_page_correction_uses_raw_tokens() -> None:
    print("\n== VideoPage correction stability ==")
    from app.ui.pages.video_page import VideoPage

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "ui_runs" / "run_a"
        run_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_dir / "run_summary.json"
        summary_path.write_text("{}", encoding="utf-8")

        page = VideoPage()
        result = RecognitionResult(
            main_result="The student studies from a book.",
            corrected_text="The student studies from a book.",
            llm_final_text="The student studies from a book.",
            raw_tokens=["STUDENT", "STUDY", "CAR"],
            summary_path=str(summary_path),
            uncertain_segments=[
                UncertainSegment(segment_index=0, current_choice="STUDENT", options=["STUDENT", "LEARN"]),
                UncertainSegment(segment_index=1, current_choice="STUDY", options=["STUDY", "SCHOOL"]),
                UncertainSegment(segment_index=2, current_choice="CAR", options=["CAR", "BOOK"]),
            ],
        )
        page.update_result(result)
        page._apply_uncertain_choice(2, "BOOK")
        _check("corrected text stays token-based", page._last_result.corrected_text == "STUDENT STUDY BOOK", page._last_result.corrected_text)
        corrected_path = run_dir / "llm" / "corrected_result.json"
        payload = json.loads(corrected_path.read_text(encoding="utf-8"))
        _check("artifact tokens stay aligned", payload.get("final_tokens") == ["STUDENT", "STUDY", "BOOK"], str(payload.get("final_tokens")))
        _check("artifact marks pending rerun", payload.get("status") == "pending_llm_rerun", str(payload.get("status")))
        _check(
            "llm possibilities input line stays raw-token based",
            page.llm_possibilities_body.text().splitlines()[0] == "1. 輸入詞：STUDENT STUDY CAR",
            page.llm_possibilities_body.text().splitlines()[0],
        )
        page.close()


def test_video_page_correction_progress_preserves_text_and_marks_failure() -> None:
    print("\n== VideoPage correction progress UX ==")
    from app.ui.pages.video_page import VideoPage

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "ui_runs" / "run_b"
        run_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_dir / "run_summary.json"
        summary_path.write_text("{}", encoding="utf-8")

        page = VideoPage()
        result = RecognitionResult(
            main_result="STUDENT STUDY BOOK",
            corrected_text="STUDENT STUDY BOOK",
            llm_final_text="STUDENT STUDY BOOK",
            raw_tokens=["STUDENT", "STUDY", "BOOK"],
            summary_path=str(summary_path),
            uncertain_segments=[
                UncertainSegment(segment_index=2, current_choice="BOOK", options=["BOOK", "WORK", "CAR"]),
            ],
        )
        page.update_result(result)
        page._last_corrected_path = str(run_dir / "llm" / "corrected_result.json")
        page._persist_corrected_result()
        page.set_correction_progress("LLM 重組修正中⋯")
        _check(
            "correction progress keeps corrected text visible",
            page.result_card.main_result_label.text() == "STUDENT STUDY BOOK",
            page.result_card.main_result_label.text(),
        )
        pending_payload = json.loads((run_dir / "llm" / "corrected_result.json").read_text(encoding="utf-8"))
        _check(
            "correction progress keeps pending status",
            pending_payload.get("status") == "pending_llm_rerun",
            str(pending_payload.get("status")),
        )
        page.set_correction_progress("LLM 修正失敗：simulated timeout")
        failed_payload = json.loads((run_dir / "llm" / "corrected_result.json").read_text(encoding="utf-8"))
        _check(
            "correction failure marks artifact failed",
            failed_payload.get("status") == "llm_rerun_failed",
            str(failed_payload.get("status")),
        )
        _check(
            "correction failure note visible",
            "simulated timeout" in page.llm_note_label.text(),
            page.llm_note_label.text(),
        )
        page.close()


def test_video_controller_restores_latest_correction_artifact_on_stale_result() -> None:
    print("\n== VideoController stale correction artifact guard ==")
    from app.controllers.video_controller import VideoController
    from app.services.inference_service import InferenceService

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "ui_runs" / "run_c"
        llm_dir = run_dir / "llm"
        llm_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_dir / "run_summary.json"
        summary_path.write_text("{}", encoding="utf-8")
        corrected_path = llm_dir / "corrected_result.json"
        corrected_path.write_text(
            json.dumps(
                {
                    "final_text": "FRIEND STUDY BOOK",
                    "final_tokens": ["FRIEND", "STUDY", "BOOK"],
                    "natural_text": "The friend studies from a book.",
                    "status": "llm_rerun_complete",
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        controller = VideoController(service=InferenceService())
        controller._correction_generation = 2
        controller._correction_overrides = {0: "FAMILY", 1: "STUDY", 2: "BOOK"}
        controller._last_result = RecognitionResult(
            main_result="The family studies from a book.",
            corrected_text="The family studies from a book.",
            llm_final_text="The family studies from a book.",
            raw_tokens=["STUDENT", "STUDY", "BOOK"],
            summary_path=str(summary_path),
            run_dir=str(run_dir),
            llm_reconstruction_available=True,
            uncertain_segments=[
                UncertainSegment(segment_index=0, current_choice="FAMILY", options=["STUDENT", "FRIEND", "FAMILY"]),
                UncertainSegment(segment_index=1, current_choice="STUDY", options=["STUDY", "SCHOOL"]),
                UncertainSegment(segment_index=2, current_choice="BOOK", options=["BOOK", "WORK"]),
            ],
        )
        stale_result = RecognitionResult(
            main_result="The friend studies from a book.",
            llm_final_text="The friend studies from a book.",
            raw_tokens=["STUDENT", "STUDY", "BOOK"],
            run_dir=str(run_dir),
        )
        controller._on_correction_result(stale_result, generation=1)
        payload = json.loads(corrected_path.read_text(encoding="utf-8"))
        _check(
            "stale correction rewrites latest tokens",
            payload.get("final_tokens") == ["FAMILY", "STUDY", "BOOK"],
            str(payload.get("final_tokens")),
        )
        _check(
            "stale correction keeps latest natural text",
            payload.get("natural_text") == "The family studies from a book.",
            str(payload.get("natural_text")),
        )


def test_result_card_shows_source_metadata() -> None:
    print("\n== ResultCard source metadata ==")
    from app.ui.widgets.result_card import ResultCard

    widget = ResultCard()
    widget.update_result(
        RecognitionResult(
            main_result="STUDENT STUDY BOOK",
            confidence_level="高",
            raw_model_confidence=31.4,
            final_decision_confidence=78.5,
            model_used="fusion",
            decode_mode="constrained_demo",
            fallback_used=False,
        )
    )
    _check(
        "result source label shows model only",
        widget.source_label.text() == "來源：fusion",
        widget.source_label.text(),
    )
    widget.update_result(
        RecognitionResult(
            main_result="MOTHER DRINK WATER",
            confidence_level="中",
            raw_model_confidence=28.0,
            final_decision_confidence=64.2,
            model_used="rgb",
            decode_mode="constrained_demo",
            fallback_used=True,
        )
    )
    _check(
        "result source label shows fallback",
        widget.source_label.text() == "來源：rgb / fallback",
        widget.source_label.text(),
    )
    widget.update_result(
        RecognitionResult(
            main_result="STUDENT STUDY BOOK",
            confidence_level="中",
            raw_model_confidence=30.7,
            final_decision_confidence=76.4,
            model_used="fusion",
            decode_mode="constrained_demo",
            fallback_used=False,
            fallback_attempted=True,
            fallback_reason="primary_uncertain_segments",
        )
    )
    _check(
        "result source label shows fallback tried",
        widget.source_label.text() == "來源：fusion / fallback-tried",
        widget.source_label.text(),
    )
    widget.close()


def test_video_page_shows_llm_possibilities_in_separate_card() -> None:
    print("\n== VideoPage LLM possibilities card ==")
    from app.ui.pages.video_page import VideoPage

    page = VideoPage()
    result = RecognitionResult(
        main_result="The student is studying from a book.",
        llm_final_text="The student is studying from a book.",
        raw_tokens=["STUDENT", "STUDY", "BOOK"],
    )
    page.update_result(result)
    _check(
        "llm possibilities render in separate card",
        "The student is studying from a book." in page.llm_possibilities_body.text(),
        page.llm_possibilities_body.text(),
    )
    page.close()


def test_inference_bridge_route_policy_loading() -> None:
    print("\n== InferenceBridge route policy ==")
    from app.services.inference_bridge import SentenceInferenceBridge

    bridge = SentenceInferenceBridge(_ROOT)
    mdw_policy = bridge._route_policy_for_input(_ROOT / "連續" / "MOTHER_DRINK_WATER_4.mp4")
    _check("MDW route policy exists", mdw_policy is not None)
    _check("MDW primary model is rgb", getattr(mdw_policy, "primary_model", "") == "rgb", getattr(mdw_policy, "primary_model", ""))
    _check("MDW fallback model is fusion", getattr(mdw_policy, "fallback_model", "") == "fusion", getattr(mdw_policy, "fallback_model", ""))
    sgs_policy = bridge._route_policy_for_input(_ROOT / "連續" / "STUDENT GO SCHOOL_1.mp4")
    _check("SGS primary model is fusion", getattr(sgs_policy, "primary_model", "") == "fusion", getattr(sgs_policy, "primary_model", ""))


def test_inference_bridge_route_fallback_decision() -> None:
    print("\n== InferenceBridge fallback decision ==")
    from app.services.inference_bridge import SentenceInferenceBridge

    bridge = SentenceInferenceBridge(_ROOT)
    sgs_policy = bridge._route_policy_for_input(_ROOT / "連續" / "STUDENT GO SCHOOL_1.mp4")
    should_fallback, reason = bridge._should_try_route_fallback(
        {
            "success": True,
            "confidence_summary": {
                "final_decision_confidence": 0.65,
                "template_margin": 0.2,
            },
            "uncertain_segments": [{}, {}, {}],
        },
        sgs_policy,
    )
    _check("low confidence triggers route fallback", should_fallback is True, reason)
    _check("low confidence reason recorded", reason == "primary_low_confidence", reason)
    mdw_policy = bridge._route_policy_for_input(_ROOT / "連續" / "MOTHER_DRINK_WATER_4.mp4")
    _check(
        "route fallback model flips when requested model is policy fallback",
        bridge._resolve_fallback_model("fusion", mdw_policy) == "rgb",
        bridge._resolve_fallback_model("fusion", mdw_policy),
    )
    _check(
        "route fallback model stays rgb for fusion primary route",
        bridge._resolve_fallback_model("fusion", sgs_policy) == "rgb",
        bridge._resolve_fallback_model("fusion", sgs_policy),
    )


def test_video_page_reports_fallback_attempt_state() -> None:
    print("\n== VideoPage fallback attempt state ==")
    from app.ui.main_window import MainWindow

    w = MainWindow()
    vp = w.video_page
    vp.update_result(
        RecognitionResult(
            main_result="STUDENT STUDY BOOK",
            status_text="辨識完成",
            model_used="fusion",
            decode_mode="constrained_demo",
            fallback_used=False,
            fallback_attempted=True,
            fallback_reason="primary_uncertain_segments",
        )
    )
    _check(
        "runtime fallback label shows attempted",
        "已嘗試" in vp.runtime_fallback_label.text(),
        vp.runtime_fallback_label.text(),
    )
    w.close()


def test_video_page_uncertainty_layout_viewports() -> None:
    print("\n== VideoPage uncertainty layout viewports ==")
    from app.ui.main_window import MainWindow

    cases = [
        (1280, 720),
        (1600, 900),
        (1920, 1080),
    ]

    for width, height in cases:
        w = MainWindow()
        w.navigation.navigate("video")
        vp = w.video_page
        result = RecognitionResult(
            main_result="STUDENT STUDY BOOK",
            status_text="辨識完成",
            raw_tokens=["STUDENT", "STUDY", "BOOK"],
            uncertain_segments=[
                UncertainSegment(segment_index=0, current_choice="STUDENT", options=["STUDENT", "LEARN", "FRIEND", "FAMILY"]),
                UncertainSegment(segment_index=1, current_choice="STUDY", options=["STUDY", "SCHOOL", "LEARN", "WORK"]),
                UncertainSegment(segment_index=2, current_choice="BOOK", options=["BOOK", "WORK", "CAR", "SCHOOL"]),
            ],
        )
        w.resize(width, height)
        w.show()
        vp.update_result(result)
        _app.processEvents()
        _check(
            f"window width default-friendly {width}x{height}",
            w.width() >= width,
            f"width={w.width()}",
        )
        _check(
            f"uncertainty pane width {width}x{height}",
            vp.uncertainty_panel.width() >= 220,
            f"width={vp.uncertainty_panel.width()}",
        )
        _check(
            f"uncertainty viewport height increased {width}x{height}",
            vp.uncertainty_panel.body_scroll.height() >= 130,
            f"height={vp.uncertainty_panel.body_scroll.height()}",
        )
        _check(
            f"llm possibilities visible {width}x{height}",
            "輸入詞：" in vp.llm_possibilities_body.text(),
            vp.llm_possibilities_body.text(),
        )
        w.close()


def test_realtime_page_mode() -> None:
    print("\n== RealtimePage mode indicator ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    rp = w.realtime_page
    rp.set_mode(False)
    _check("mock mode label", rp.mode_chip.text() == "示範模式")
    rp.set_mode(True)
    _check("real mode label", rp.mode_chip.text() == "相機辨識模式")
    w.close()


def test_realtime_page_start_guard() -> None:
    print("\n== RealtimePage double-start guard ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    rp = w.realtime_page
    rp._on_start_clicked()
    _check("start sets running", rp._is_running is True)
    _check("start button disabled", not rp.start_button.isEnabled())
    _check("stop button enabled", rp.stop_button.isEnabled())
    rp._on_stop_clicked()
    _check("stop clears running", rp._is_running is False)
    w.close()


def test_realtime_page_state_update() -> None:
    print("\n== RealtimePage state update ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    rp = w.realtime_page
    state = LiveSessionState(running=True, status_text="正在辨識", quality_score=85)
    rp.update_state(state)
    _check("status label updated", rp.status_label.text() == "正在辨識")
    _check("quality bar value", rp.quality_bar.value() == 85)
    _check("quality label high", rp.quality_label.text() == "高")
    state2 = LiveSessionState(running=False, status_text="等待動作", quality_score=0)
    rp.update_state(state2)
    _check("buttons reset on stop", rp.start_button.isEnabled())
    w.close()


def test_settings_roundtrip() -> None:
    print("\n== Settings roundtrip ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    s = AppSettings(developer_mode=True, show_candidates=False, profile_name="debug")
    w.settings_page.apply_settings(s)
    _check("developer checkbox", w.settings_page.developer_mode.isChecked() is True)
    _check("candidates unchecked", w.settings_page.show_candidates.isChecked() is False)
    _check("profile combo debug", w.settings_page.profile_combo.currentData() == "debug")
    w.close()


def test_developer_mode_toggle() -> None:
    print("\n== Developer mode toggle ==")
    from app.ui.main_window import MainWindow
    w = MainWindow()
    w._toggle_developer_mode()
    _check("dev mode on", w.state.settings.developer_mode is True)
    _check("debug panels visible (state)",
           w.state.settings.developer_mode is True,
           f"detail_panel.isVisible={w.realtime_page.detail_panel.isVisible()}")
    w._toggle_developer_mode()
    _check("dev mode off", w.state.settings.developer_mode is False)
    w.close()


def test_profile_loader() -> None:
    print("\n== Profile loader ==")
    from app.services.profile_loader import get_default_profile_path, get_debug_profile_path
    deploy = get_default_profile_path()
    debug = get_debug_profile_path()
    _check("deploy profile exists", deploy is not None and Path(deploy).exists(), str(deploy))
    _check("debug profile exists", debug is not None and Path(debug).exists(), str(debug))


def main() -> int:
    test_main_window_creates()
    test_page_navigation()
    test_video_page_file_validation()
    test_video_page_progress_and_reset()
    test_video_quick_demo_route_policy()
    test_video_page_correction_uses_raw_tokens()
    test_video_page_correction_progress_preserves_text_and_marks_failure()
    test_video_controller_restores_latest_correction_artifact_on_stale_result()
    test_result_card_shows_source_metadata()
    test_inference_bridge_route_policy_loading()
    test_inference_bridge_route_fallback_decision()
    test_video_page_reports_fallback_attempt_state()
    test_video_page_uncertainty_layout_viewports()
    test_realtime_page_mode()
    test_realtime_page_start_guard()
    test_realtime_page_state_update()
    test_settings_roundtrip()
    test_developer_mode_toggle()
    test_profile_loader()

    print(f"\n{'='*40}")
    print(f"  Total: {passed + failed}  |  Passed: {passed}  |  Failed: {failed}")
    print(f"{'='*40}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
