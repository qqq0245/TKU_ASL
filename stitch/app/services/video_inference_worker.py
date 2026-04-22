"""Background QThread worker for video inference.

Runs the (potentially slow) landmark extraction + model inference
in a background thread, emitting signals for progress and results.
"""

from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal

from app.models.app_state import RecognitionResult
from app.services.inference_service import InferenceService


class VideoInferenceWorker(QThread):
    """Worker thread for video inference."""

    progress = pyqtSignal(str)          # status text
    result_ready = pyqtSignal(object)   # RecognitionResult
    error = pyqtSignal(str)             # error message

    def __init__(
        self,
        service: InferenceService,
        video_path: str,
        model_name: str = "fusion",
        decode_mode: str = "constrained_demo",
        allow_fallback: bool = True,
        enable_llm: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._video_path = video_path
        self._model_name = model_name
        self._decode_mode = decode_mode
        self._allow_fallback = allow_fallback
        self._enable_llm = enable_llm

    def run(self) -> None:
        try:
            self.progress.emit("正在準備辨識⋯")
            result = self._service.predict_sentence_demo_video(
                self._video_path,
                model_name=self._model_name,
                decode_mode=self._decode_mode,
                allow_fallback=self._allow_fallback,
                enable_llm=self._enable_llm,
                progress_callback=lambda msg: self.progress.emit(msg),
            )
            self.result_ready.emit(result)
        except Exception as e:
            self.error.emit(str(e))
            self.result_ready.emit(RecognitionResult(
                main_result="錯誤",
                confidence_level="低",
                quality_tip=f"辨識過程發生錯誤：{e}",
                debug_lines=[f"Exception: {e}"],
                status_text="辨識失敗",
            ))
