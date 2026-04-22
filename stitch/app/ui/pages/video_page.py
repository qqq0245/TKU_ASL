from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QGuiApplication
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.models.app_state import RecognitionResult, UncertainSegment
from app.ui.widgets.collapsible_panel import CollapsiblePanel, DebugTextPanel
from app.ui.widgets.quality_tip_card import QualityTipCard
from app.ui.widgets.result_card import ResultCard
from app.ui.widgets.uncertainty_panel import UncertaintyPanel
from app.ui.widgets.upload_dropzone import UploadDropzone
from app.ui.widgets.video_preview_widget import VideoPreviewWidget

try:
    from llm.postprocess_sentence import (
        fallback_natural_text as _fallback_natural_text,
        generate_natural_text_variants as _generate_natural_text_variants,
    )
except Exception:
    _fallback_natural_text = None
    _generate_natural_text_variants = None

_SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_DEMO_INPUTS_V2 = _PROJECT_ROOT / "dataset" / "processed" / "final29" / "demo_inputs_v2"
_DEMO_ROUTE_CONFIG = _PROJECT_ROOT / "configs" / "final29_demo_route_config.json"
_FIXED_DECODE_MODE = "constrained_demo"
_DEMO_QUICK_FILES = {
    "STUDENT GO SCHOOL": _DEMO_INPUTS_V2 / "sentence1_STUDENT_GO_SCHOOL_v2_pause.mp4",
    "STUDENT STUDY BOOK": _DEMO_INPUTS_V2 / "sentence2_STUDENT_STUDY_BOOK_v2_pause.mp4",
    "MOTHER DRINK WATER": _DEMO_INPUTS_V2 / "sentence3_MOTHER_DRINK_WATER_v2_pause.mp4",
}


def _load_demo_route_policies() -> dict[str, dict[str, str | bool]]:
    if not _DEMO_ROUTE_CONFIG.is_file():
        return {}
    try:
        payload = json.loads(_DEMO_ROUTE_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}
    global_policy = payload.get("global_policy", {})
    default_model = str(global_policy.get("primary_model", "fusion")).lower()
    default_decode = str(global_policy.get("decode_mode", "constrained_demo"))
    default_enable_llm = bool(global_policy.get("enable_llm", False))
    routes: dict[str, dict[str, str | bool]] = {}
    for route in payload.get("sentence_routes", []):
        sentence_group = str(route.get("sentence_group", "")).strip()
        if not sentence_group:
            continue
        routes[sentence_group] = {
            "model_name": str(route.get("primary_model", default_model)).lower(),
            "decode_mode": str(route.get("decode_mode", default_decode)),
            "enable_llm": bool(route.get("enable_llm", default_enable_llm)),
            "allow_fallback": True,
        }
    return routes


_DEMO_ROUTE_POLICIES = _load_demo_route_policies()


class VideoPage(QWidget):
    video_selected = pyqtSignal(str)
    start_requested = pyqtSignal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("VideoPageRoot")
        self.setAutoFillBackground(True)
        self._selected_path = ""
        self._is_running = False
        self._last_result = RecognitionResult()
        self._last_log_path = ""
        self._last_summary_path = ""
        self._last_sequence_path = ""
        self._last_window_path = ""
        self._last_corrected_path = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 16)
        layout.setSpacing(10)

        title = QLabel("影片辨識")
        title.setObjectName("PageTitle")
        subtitle = QLabel("上傳一段手語影片，系統將使用 final29 模型輸出句子辨識結果，並可用本地 LLM 做句子重組。")
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(0, 6)
        grid.setColumnStretch(1, 6)
        layout.addLayout(grid)

        left_column = QVBoxLayout()
        left_column.setSpacing(8)
        self.dropzone = UploadDropzone()
        self.dropzone.file_dropped.connect(self._on_file_selected)
        self.preview = VideoPreviewWidget()

        controls = QWidget()
        controls_layout = QGridLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setHorizontalSpacing(8)
        controls_layout.setVerticalSpacing(6)
        controls_layout.addWidget(QLabel("模型"), 0, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItem("fusion（預設）", "fusion")
        self.model_combo.addItem("rgb（備援）", "rgb")
        controls_layout.addWidget(self.model_combo, 0, 1)
        self.fallback_check = QCheckBox("fusion 失敗時自動 fallback 到 rgb")
        self.fallback_check.setChecked(True)
        self.llm_check = QCheckBox("啟用 LLM 重組（Ollama）")
        self.llm_check.setChecked(True)
        controls_layout.addWidget(self.fallback_check, 1, 0, 1, 2)
        controls_layout.addWidget(self.llm_check, 2, 0, 1, 2)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)
        self.quick_buttons: list[QPushButton] = []
        for label in _DEMO_QUICK_FILES:
            button = QPushButton(label)
            button.setObjectName("SecondaryButton")
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _checked=False, name=label: self._load_quick_demo(name))
            self.quick_buttons.append(button)
            quick_row.addWidget(button)

        source_panel = QWidget()
        source_layout = QVBoxLayout(source_panel)
        source_layout.setContentsMargins(8, 6, 8, 6)
        source_layout.setSpacing(3)
        self.selected_path_label = QLabel("目前影片：尚未選擇")
        self.selected_path_label.setObjectName("MutedBody")
        self.selected_path_label.setWordWrap(True)
        source_buttons = QHBoxLayout()
        self.open_input_button = QPushButton("開啟影片位置")
        self.open_input_button.setObjectName("SecondaryButton")
        self.open_input_button.clicked.connect(lambda: self._open_containing_folder(self._selected_path))
        self.copy_input_button = QPushButton("複製影片路徑")
        self.copy_input_button.setObjectName("SecondaryButton")
        self.copy_input_button.clicked.connect(lambda: self._copy_text(self._selected_path, "已複製影片路徑。"))
        source_buttons.addWidget(self.open_input_button)
        source_buttons.addWidget(self.copy_input_button)
        source_layout.addWidget(self.selected_path_label)
        source_layout.addLayout(source_buttons)

        action_row = QHBoxLayout()
        self.start_button = QPushButton("開始辨識")
        self.start_button.setObjectName("PrimaryButton")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self._on_start_clicked)
        self.reset_button = QPushButton("重設")
        self.reset_button.setObjectName("SecondaryButton")
        self.reset_button.setVisible(False)
        self.reset_button.clicked.connect(self._reset)
        action_row.addWidget(self.start_button)
        action_row.addWidget(self.reset_button)

        left_column.addWidget(self.dropzone)
        left_column.addLayout(quick_row)
        left_column.addWidget(self.preview)
        left_column.addWidget(controls)
        left_column.addWidget(source_panel)
        left_column.addLayout(action_row)

        right_column = QVBoxLayout()
        right_column.setSpacing(8)
        self.result_card = ResultCard("主辨識結果")
        self.llm_possibilities_card = QFrame()
        self.llm_possibilities_card.setObjectName("ResultCard")
        llm_possibilities_layout = QVBoxLayout(self.llm_possibilities_card)
        llm_possibilities_layout.setContentsMargins(14, 14, 14, 14)
        llm_possibilities_layout.setSpacing(8)
        self.llm_possibilities_title = QLabel("LLM 重組可能性")
        self.llm_possibilities_title.setObjectName("CardKicker")
        self.llm_possibilities_body = QLabel("目前沒有可展開的重組可能性。")
        self.llm_possibilities_body.setObjectName("MutedBody")
        self.llm_possibilities_body.setWordWrap(True)
        llm_possibilities_layout.addWidget(self.llm_possibilities_title)
        llm_possibilities_layout.addWidget(self.llm_possibilities_body)

        runtime_panel = QWidget()
        runtime_layout = QVBoxLayout(runtime_panel)
        runtime_layout.setContentsMargins(8, 6, 8, 6)
        self.runtime_status_label = QLabel("狀態：等待動作")
        self.runtime_model_label = QLabel("模型：fusion")
        self.runtime_fallback_label = QLabel("fallback：無")
        self.runtime_llm_label = QLabel("LLM：啟用")
        for label in [
            self.runtime_status_label,
            self.runtime_model_label,
            self.runtime_fallback_label,
            self.runtime_llm_label,
        ]:
            label.setObjectName("MutedBody")
            label.setWordWrap(True)
            runtime_layout.addWidget(label)

        llm_panel = QWidget()
        llm_layout = QVBoxLayout(llm_panel)
        llm_layout.setContentsMargins(8, 6, 8, 6)
        self.raw_tokens_label = QLabel("原始 tokens：-")
        self.raw_tokens_label.setObjectName("MutedBody")
        self.raw_tokens_label.setWordWrap(True)
        self.llm_final_label = QLabel("LLM 重組結果：-")
        self.llm_final_label.setObjectName("MutedBody")
        self.llm_final_label.setWordWrap(True)
        self.llm_note_label = QLabel("LLM 備註：-")
        self.llm_note_label.setObjectName("MutedBody")
        self.llm_note_label.setWordWrap(True)
        llm_layout.addWidget(self.raw_tokens_label)
        llm_layout.addWidget(self.llm_final_label)
        llm_layout.addWidget(self.llm_note_label)

        copy_row = QHBoxLayout()
        self.copy_result_btn = QPushButton("複製辨識文字")
        self.copy_result_btn.setObjectName("SecondaryButton")
        self.copy_result_btn.clicked.connect(self._copy_result_text)
        self.copy_corrected_btn = QPushButton("複製修正後句子")
        self.copy_corrected_btn.setObjectName("SecondaryButton")
        self.copy_corrected_btn.clicked.connect(lambda: self._copy_text(self._resolved_text(), "已複製修正後句子。"))
        copy_row.addWidget(self.copy_result_btn)
        copy_row.addWidget(self.copy_corrected_btn)

        outputs_panel = QWidget()
        outputs_layout = QVBoxLayout(outputs_panel)
        outputs_layout.setContentsMargins(8, 6, 8, 6)
        self.output_summary_label = QLabel("結果摘要：尚未執行")
        self.output_summary_label.setObjectName("MutedBody")
        self.output_summary_label.setWordWrap(True)
        self.output_log_label = QLabel("log：-")
        self.output_log_label.setObjectName("MutedBody")
        self.output_log_label.setWordWrap(True)
        self.output_paths_label = QLabel("結果檔：-")
        self.output_paths_label.setObjectName("MutedBody")
        self.output_paths_label.setWordWrap(True)
        outputs_buttons = QHBoxLayout()
        self.open_summary_button = QPushButton("開啟結果摘要")
        self.open_summary_button.setObjectName("SecondaryButton")
        self.open_summary_button.clicked.connect(lambda: self._open_file(self._last_summary_path))
        self.open_log_button = QPushButton("開啟 log")
        self.open_log_button.setObjectName("SecondaryButton")
        self.open_log_button.clicked.connect(lambda: self._open_file(self._last_log_path))
        self.open_output_folder_button = QPushButton("開啟輸出資料夾")
        self.open_output_folder_button.setObjectName("SecondaryButton")
        self.open_output_folder_button.clicked.connect(lambda: self._open_containing_folder(self._last_summary_path))
        self.run_diagnosis_button = QPushButton("執行環境診斷")
        self.run_diagnosis_button.setObjectName("SecondaryButton")
        self.run_diagnosis_button.clicked.connect(self._run_diagnosis)
        outputs_buttons.addWidget(self.open_summary_button)
        outputs_buttons.addWidget(self.open_log_button)
        outputs_buttons.addWidget(self.open_output_folder_button)
        outputs_buttons.addWidget(self.run_diagnosis_button)
        outputs_layout.addWidget(self.output_summary_label)
        outputs_layout.addWidget(self.output_log_label)
        outputs_layout.addWidget(self.output_paths_label)
        outputs_layout.addLayout(outputs_buttons)

        self.uncertainty_panel = UncertaintyPanel()
        self.uncertainty_panel.selection_changed.connect(self._apply_uncertain_choice)
        self.uncertainty_panel.setMinimumHeight(220)
        self.uncertainty_panel.setMaximumHeight(360)
        self.quality_tip = QualityTipCard()
        self.debug_panel = DebugTextPanel()
        self.detail_panel = CollapsiblePanel("詳細資訊")
        self.detail_panel.set_content_widget(self.debug_panel)

        right_column.addWidget(self.result_card)
        right_column.addWidget(self.llm_possibilities_card)
        right_column.addWidget(runtime_panel)
        right_column.addWidget(llm_panel)
        right_column.addLayout(copy_row)
        right_column.addWidget(self.uncertainty_panel)
        right_column.addWidget(outputs_panel)
        right_column.addWidget(self.quality_tip)
        right_column.addWidget(self.detail_panel)
        right_column.addStretch(1)

        left_widget = QWidget()
        left_widget.setObjectName("VideoLeftPane")
        left_widget.setAutoFillBackground(True)
        left_widget.setLayout(left_column)
        left_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        right_widget = QWidget()
        right_widget.setObjectName("VideoRightPane")
        right_widget.setAutoFillBackground(True)
        right_widget.setLayout(right_column)
        right_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        right_scroll = QScrollArea()
        right_scroll.setObjectName("VideoRightScroll")
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.viewport().setObjectName("VideoRightScrollViewport")
        right_scroll.viewport().setAutoFillBackground(True)
        right_scroll.setWidget(right_widget)

        grid.addWidget(left_widget, 0, 0, 1, 1)
        grid.addWidget(right_scroll, 0, 1, 1, 1)

        self.update_result(RecognitionResult())

    def _on_file_selected(self, path: str) -> None:
        ext = Path(path).suffix.lower() if path else ""
        if ext not in _SUPPORTED_EXTENSIONS:
            self.quality_tip.set_text(f"不支援的檔案格式「{ext}」。請選擇 MP4、MOV、WEBM、AVI 或 MKV。")
            self.start_button.setEnabled(False)
            self._selected_path = ""
            self.selected_path_label.setText("目前影片：尚未選擇")
            return
        self._selected_path = path
        self.selected_path_label.setText(f"目前影片：{path}")
        self.video_selected.emit(path)

    def set_selected_video(self, path: str) -> None:
        self._selected_path = path
        self.dropzone.set_selected_file(path)
        self.preview.set_video_path(path)
        self.selected_path_label.setText(f"目前影片：{path if path else '尚未選擇'}")
        self.start_button.setEnabled(bool(path) and not self._is_running)
        self.reset_button.setVisible(bool(path))

    def _load_quick_demo(self, label: str) -> None:
        quick_path = _DEMO_QUICK_FILES.get(label)
        if not quick_path or not quick_path.is_file():
            self.quality_tip.set_text(f"找不到快速測試影片：{label}")
            return
        self.set_selected_video(str(quick_path))
        self.video_selected.emit(str(quick_path))
        self._apply_demo_route_policy(label)

    def _apply_demo_route_policy(self, label: str) -> None:
        policy = _DEMO_ROUTE_POLICIES.get(label)
        if not policy:
            return
        model_name = str(policy.get("model_name", "fusion"))
        enable_llm = bool(policy.get("enable_llm", False))
        model_index = self.model_combo.findData(model_name)
        if model_index >= 0:
            self.model_combo.setCurrentIndex(model_index)
        self.fallback_check.setChecked(bool(policy.get("allow_fallback", True)))
        self.llm_check.setChecked(enable_llm)
        self.quality_tip.set_text(
            f"已套用展示路線：{label} -> {model_name} / {_FIXED_DECODE_MODE}"
        )

    def _on_start_clicked(self) -> None:
        if self._is_running or not self._selected_path:
            return
        self._set_running(True)
        self.start_requested.emit(
            {
                "model_name": self.model_combo.currentData() or "fusion",
                "decode_mode": _FIXED_DECODE_MODE,
                "allow_fallback": bool(self.fallback_check.isChecked()),
                "enable_llm": bool(self.llm_check.isChecked()),
            }
        )

    def set_progress(self, msg: str) -> None:
        self.runtime_status_label.setText(f"狀態：{msg}")
        self.result_card.update_result(RecognitionResult(main_result="⏳", status_text=msg, quality_tip=msg, input_path=self._selected_path))

    def update_result(self, result: RecognitionResult) -> None:
        self._set_running(False)
        self._last_result = result
        self._last_log_path = result.log_path
        self._last_summary_path = result.summary_path
        self._last_sequence_path = result.sequence_path
        self._last_window_path = result.window_path
        self.result_card.update_result(result)
        self.quality_tip.set_text(result.quality_tip)
        self.debug_panel.set_lines(result.debug_lines)
        self.runtime_status_label.setText(f"狀態：{result.status_text}")
        self.runtime_model_label.setText(f"模型：{result.model_used or (self.model_combo.currentData() or 'fusion')}")
        if result.fallback_used:
            fallback_label = "fallback：已採用"
        elif result.fallback_attempted:
            fallback_label = "fallback：已嘗試，保留主結果"
        else:
            fallback_label = "fallback：無"
        self.runtime_fallback_label.setText(fallback_label)
        llm_label = "啟用" if result.llm_enabled else "停用"
        if result.llm_model:
            llm_label += f" | {result.llm_model}"
        self.runtime_llm_label.setText(f"LLM：{llm_label}")
        self.raw_tokens_label.setText(f"原始 tokens：{' '.join(result.raw_tokens) if result.raw_tokens else '-'}")
        self.llm_final_label.setText(f"LLM 重組結果：{result.llm_final_text or result.main_result or '-'}")
        note_parts = []
        if result.llm_notes:
            note_parts.append(" | ".join(result.llm_notes))
        if result.confidence_notes:
            note_parts.append("Confidence: " + " | ".join(result.confidence_notes))
        self.llm_note_label.setText(f"LLM 備註：{' || '.join(note_parts) if note_parts else '-'}")
        self.uncertainty_panel.set_segments(result.uncertain_segments)
        self.output_summary_label.setText(f"結果摘要：{result.summary_path if result.summary_path else '尚未產生'}")
        self.output_log_label.setText(f"log：{result.log_path if result.log_path else '尚未產生'}")
        file_parts = [p for p in [result.sequence_path, result.window_path] if p]
        self.output_paths_label.setText(f"結果檔：{' | '.join(file_parts) if file_parts else '尚未產生'}")
        self.open_summary_button.setEnabled(bool(result.summary_path))
        self.open_log_button.setEnabled(bool(result.log_path))
        self.open_output_folder_button.setEnabled(bool(result.summary_path))
        self.copy_corrected_btn.setEnabled(bool(self._resolved_text()))
        self._refresh_llm_possibilities()
        if result.status_text not in ("等待動作", ""):
            self.reset_button.setVisible(True)

    def _resolved_text(self) -> str:
        return (self._last_result.corrected_text or self._last_result.llm_final_text or self._last_result.main_result).strip()

    def _apply_uncertain_choice(self, segment_index: int, choice: str) -> None:
        if not self._last_result.uncertain_segments:
            return
        current_tokens = self._build_corrected_tokens(segment_index, choice)
        for segment in self._last_result.uncertain_segments:
            if segment.segment_index == segment_index:
                segment.current_choice = choice
        corrected = " ".join(current_tokens).strip()
        self._last_result.corrected_text = corrected
        self.result_card.main_result_label.setText(corrected)
        self.llm_final_label.setText(f"LLM 重組結果：{corrected}")
        self.llm_note_label.setText("LLM 備註：已套用人工修正，背景重新生成自然句中。")
        self.quality_tip.set_text("已套用人工修正，背景重新生成自然句。")
        self._refresh_llm_possibilities()
        self._persist_corrected_result()

    def _build_corrected_tokens(self, segment_index: int | None = None, choice: str | None = None) -> list[str]:
        current_tokens = list(self._last_result.raw_tokens)
        if not current_tokens:
            current_tokens = list(self._last_result.corrected_text.split()) if self._last_result.corrected_text else []
        if not current_tokens:
            return []
        ordered_segments = sorted(self._last_result.uncertain_segments, key=lambda item: item.segment_index)
        for segment in ordered_segments:
            replacement = choice if segment.segment_index == segment_index and choice is not None else segment.current_choice
            if segment.segment_index < len(current_tokens) and replacement:
                current_tokens[segment.segment_index] = replacement
        return current_tokens

    def _persist_corrected_result(self) -> None:
        if not self._last_summary_path:
            return
        llm_dir = Path(self._last_summary_path).parent / "llm"
        llm_dir.mkdir(parents=True, exist_ok=True)
        corrected_path = llm_dir / "corrected_result.json"
        corrected_tokens = self._build_corrected_tokens()
        payload = {
            "final_text": " ".join(corrected_tokens).strip(),
            "final_tokens": corrected_tokens,
            "natural_text": "",
            "llm_reconstruction_available": False,
            "status": "pending_llm_rerun",
            "uncertain_segments": [
                {
                    "segment_index": segment.segment_index,
                    "current_choice": segment.current_choice,
                    "options": segment.options,
                    "reason": segment.reason,
                }
                for segment in self._last_result.uncertain_segments
            ],
        }
        corrected_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self._last_corrected_path = str(corrected_path)

    def _update_corrected_result_artifact(self, **updates: object) -> None:
        target_path = ""
        if self._last_corrected_path:
            target_path = self._last_corrected_path
        elif self._last_summary_path:
            candidate = Path(self._last_summary_path).parent / "llm" / "corrected_result.json"
            if candidate.is_file():
                target_path = str(candidate)
        if not target_path:
            return
        corrected_path = Path(target_path)
        if not corrected_path.is_file():
            return
        try:
            payload = json.loads(corrected_path.read_text(encoding="utf-8"))
        except Exception:
            return
        payload.update(updates)
        corrected_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def set_correction_progress(self, msg: str) -> None:
        self.runtime_status_label.setText(f"狀態：{msg}")
        self.llm_note_label.setText(f"LLM 備註：{msg}")
        self.quality_tip.set_text(msg)
        resolved_text = self._resolved_text()
        if resolved_text:
            self.result_card.main_result_label.setText(resolved_text)
            self.llm_final_label.setText(f"LLM 重組結果：{resolved_text}")
        if msg.startswith("LLM 修正失敗："):
            error_message = msg.split("：", 1)[1].strip() if "：" in msg else msg
            self._last_result.llm_reconstruction_available = False
            self._last_result.llm_error_message = error_message
            self._last_result.llm_notes = [msg]
            self._update_corrected_result_artifact(
                status="llm_rerun_failed",
                llm_reconstruction_available=False,
                llm_error_message=error_message,
            )
        else:
            self._update_corrected_result_artifact(status="pending_llm_rerun")

    def _refresh_llm_possibilities(self) -> None:
        possibilities = self._build_llm_possibilities()
        if not possibilities:
            self.llm_possibilities_body.setText("目前沒有可展開的重組可能性。")
            return
        lines = [f"{idx + 1}. {text}" for idx, text in enumerate(possibilities)]
        self.llm_possibilities_body.setText("\n".join(lines))

    def _tokens_to_natural_text(self, tokens: list[str]) -> str:
        cleaned = [token.strip().upper() for token in tokens if token.strip()]
        if not cleaned:
            return ""
        if _fallback_natural_text is not None:
            natural_text = _fallback_natural_text(cleaned).strip()
            if natural_text:
                return natural_text
        return " ".join(cleaned)

    def _build_llm_possibilities(self) -> list[str]:
        raw_tokens = [token.strip() for token in self._last_result.raw_tokens if token.strip()]
        base_tokens = list(raw_tokens)
        if not base_tokens:
            base_tokens = self._build_corrected_tokens()
        if not base_tokens:
            return []
        token_text = " ".join(base_tokens).strip()
        variants: list[str] = [f"輸入詞：{token_text}"]
        if self._last_result.llm_final_text and self._last_result.llm_final_text.strip():
            llm_text = self._last_result.llm_final_text.strip()
            if llm_text not in variants:
                variants.append(f"目前主結果：{llm_text}")
        generated = []
        if _generate_natural_text_variants is not None:
            generated = _generate_natural_text_variants(base_tokens)
        if not generated:
            fallback_text = self._tokens_to_natural_text(base_tokens)
            if fallback_text:
                generated = [fallback_text]
        for text in generated[:6]:
            variants.append(text)
        return variants

    def _copy_result_text(self) -> None:
        self._copy_text(self._resolved_text(), "已複製辨識文字到剪貼簿。")

    def _reset(self) -> None:
        self._selected_path = ""
        self._last_result = RecognitionResult()
        self._last_log_path = ""
        self._last_summary_path = ""
        self._last_sequence_path = ""
        self._last_window_path = ""
        self._last_corrected_path = ""
        self.dropzone.set_selected_file("")
        self.preview.set_video_path("")
        self.selected_path_label.setText("目前影片：尚未選擇")
        self.start_button.setEnabled(False)
        self.reset_button.setVisible(False)
        self.update_result(RecognitionResult())

    def _set_running(self, running: bool) -> None:
        self._is_running = running
        self.start_button.setEnabled(not running and bool(self._selected_path))
        self.start_button.setText("辨識中⋯" if running else "開始辨識")
        self.dropzone.setEnabled(not running)
        self.model_combo.setEnabled(not running)
        self.fallback_check.setEnabled(not running)
        self.llm_check.setEnabled(not running)
        self.copy_result_btn.setEnabled(not running)
        self.copy_corrected_btn.setEnabled(not running and bool(self._resolved_text()))
        self.open_input_button.setEnabled(bool(self._selected_path) and not running)
        self.copy_input_button.setEnabled(bool(self._selected_path) and not running)
        self.run_diagnosis_button.setEnabled(not running)
        for button in self.quick_buttons:
            button.setEnabled(not running)

    def _copy_text(self, text: str, success_message: str) -> None:
        if not text:
            return
        clipboard = QGuiApplication.clipboard()
        clipboard.setText(text)
        self.quality_tip.set_text(success_message)

    def _open_file(self, path: str) -> None:
        if not path:
            self.quality_tip.set_text("目前沒有可開啟的檔案。")
            return
        file_path = Path(path)
        if not file_path.exists():
            self.quality_tip.set_text(f"找不到檔案：{path}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(file_path)))

    def _open_containing_folder(self, path: str) -> None:
        if not path:
            self.quality_tip.set_text("目前沒有可開啟的路徑。")
            return
        target = Path(path)
        folder = target if target.is_dir() else target.parent
        if not folder.exists():
            self.quality_tip.set_text(f"找不到資料夾：{folder}")
            return
        if os.name == "nt":
            os.startfile(str(folder))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _run_diagnosis(self) -> None:
        try:
            subprocess.run([sys.executable, "scripts/diagnose_runtime_env.py"], cwd=_PROJECT_ROOT, check=False)
            report_path = _PROJECT_ROOT / "reports" / "ui_runtime_diagnosis.txt"
            self.quality_tip.set_text(f"診斷完成：{report_path}")
            self._open_file(str(report_path))
        except Exception as exc:
            self.quality_tip.set_text(f"無法執行診斷：{exc}")
