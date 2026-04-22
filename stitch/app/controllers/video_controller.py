from __future__ import annotations

import json
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

from app.models.app_state import RecognitionResult
from app.services.inference_service import InferenceService
from app.services.llm_correction_worker import LLMCorrectionWorker
from app.services.video_inference_worker import VideoInferenceWorker


class VideoController(QObject):
    video_selected = pyqtSignal(str)
    result_ready = pyqtSignal(object)
    progress = pyqtSignal(str)

    # Emitted when LLM re-reconstruction after manual correction finishes.
    correction_result_ready = pyqtSignal(object)
    correction_progress = pyqtSignal(str)

    def __init__(self, service: InferenceService | None = None) -> None:
        super().__init__()
        self._service = service
        self._worker: VideoInferenceWorker | None = None
        self._correction_worker: LLMCorrectionWorker | None = None

        # Track the last full result so corrections can be applied to it.
        self._last_result: RecognitionResult | None = None
        # Per-segment token overrides accumulated across multiple corrections
        # within the same inference run.
        self._correction_overrides: dict[int, str] = {}
        # Monotonically increasing counter; each new correction increments it.
        # _on_correction_result ignores results tagged with an older generation.
        self._correction_generation: int = 0

    def set_service(self, service: InferenceService) -> None:
        self._service = service

    def select_video(self, path: str) -> None:
        self.video_selected.emit(path)

    def run_recognition(
        self,
        path: str,
        *,
        model_name: str = "fusion",
        decode_mode: str = "constrained_demo",
        allow_fallback: bool = True,
        enable_llm: bool = True,
    ) -> None:
        # Reset all correction state for the new inference run.
        self._correction_overrides.clear()
        self._last_result = None
        self._correction_generation = 0

        if self._service is None:
            self.result_ready.emit(InferenceService._mock_video_result(path))
            return

        if self._worker is not None and self._worker.isRunning():
            self._worker.quit()
            self._worker.wait(2000)

        self._worker = VideoInferenceWorker(
            self._service,
            path,
            model_name=model_name,
            decode_mode=decode_mode,
            allow_fallback=allow_fallback,
            enable_llm=enable_llm,
            parent=self,
        )
        self._worker.progress.connect(self.progress.emit)
        self._worker.error.connect(lambda msg: self.progress.emit(f"失敗：{msg}"))
        self._worker.result_ready.connect(self._on_result)
        self._worker.finished.connect(self._on_worker_finished)
        self.progress.emit("正在準備辨識⋯")
        self._worker.start()

    def apply_correction(self, segment_index: int, choice: str) -> None:
        """Trigger LLM re-reconstruction after the user selects an alternative token.

        The immediate UI update (string substitution) is already handled by VideoPage.
        This method runs the full LLM layer again in a background thread so the
        natural-language sentence is regenerated from the corrected token sequence.

        When Ollama is offline the service skips the HTTP call and returns a
        deterministic fallback sentence immediately, so this path never blocks.
        """
        if self._last_result is None or self._service is None:
            return
        if not hasattr(self._service, "re_run_llm_postprocess_with_tokens"):
            return

        # Accumulate override for this segment.
        self._correction_overrides[segment_index] = choice

        # Build the corrected token sequence.
        # Base = raw_tokens from the vision model (never mutated by corrections).
        # Uncertain segment positions are overridden by the accumulated choices.
        base_tokens = list(self._last_result.raw_tokens)
        if not base_tokens and self._last_result.llm_final_text:
            base_tokens = self._last_result.llm_final_text.split()

        for seg in self._last_result.uncertain_segments:
            idx = seg.segment_index
            # _correction_overrides takes precedence; fall back to the
            # current segment choice (which video_page may have already mutated).
            token = self._correction_overrides.get(idx, seg.current_choice)
            if idx < len(base_tokens):
                base_tokens[idx] = token

        corrected_tokens = [t for t in base_tokens if t]
        if not corrected_tokens:
            return

        # Increment generation before starting the worker so that any result
        # emitted by a previous (still-running) worker is discarded.
        self._correction_generation += 1
        gen = self._correction_generation

        # Stop previous correction worker if still running.
        if self._correction_worker is not None and self._correction_worker.isRunning():
            self._correction_worker.quit()
            self._correction_worker.wait(1000)
            # If the worker did not stop in time it may still emit result_ready,
            # but the generation check in _on_correction_result will discard it.

        self._correction_worker = LLMCorrectionWorker(
            self._service,
            self._last_result,
            corrected_tokens,
            parent=self,
        )
        # Capture the generation number in the lambda so stale results are dropped.
        self._correction_worker.result_ready.connect(
            lambda r, g=gen: self._on_correction_result(r, g)
        )
        self._correction_worker.error.connect(
            lambda msg, g=gen: (
                self.correction_progress.emit(f"LLM 修正失敗：{msg}")
                if g == self._correction_generation else None
            )
        )
        self._correction_worker.finished.connect(self._on_correction_worker_finished)
        self.correction_progress.emit("LLM 重組修正中⋯")
        self._correction_worker.start()

    # ── Private slots ────────────────────────────────────────────────

    def _on_result(self, result: RecognitionResult) -> None:
        self._last_result = result
        self._correction_overrides.clear()
        self._correction_generation = 0
        self.result_ready.emit(result)

    def _on_correction_result(self, result: RecognitionResult, generation: int) -> None:
        # Discard results from superseded workers (rapid re-clicks).
        if generation != self._correction_generation:
            self._restore_latest_correction_artifacts()
            return
        self._last_result = result
        self._restore_latest_correction_artifacts()
        self.correction_result_ready.emit(result)

    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if worker is not None:
            # Only null out self._worker if it is the same object that just finished.
            # If run_recognition() already assigned a new worker, leave it alone.
            if worker is self._worker:
                self._worker = None
            worker.deleteLater()

    def _on_correction_worker_finished(self) -> None:
        worker = self.sender()
        if worker is not None:
            if worker is self._correction_worker:
                self._correction_worker = None
            worker.deleteLater()

    def _current_corrected_tokens(self) -> list[str]:
        if self._last_result is None:
            return []
        base_tokens = list(self._last_result.raw_tokens)
        if not base_tokens and self._last_result.corrected_text:
            base_tokens = self._last_result.corrected_text.split()
        for seg in self._last_result.uncertain_segments:
            idx = seg.segment_index
            token = self._correction_overrides.get(idx, seg.current_choice)
            if idx < len(base_tokens):
                base_tokens[idx] = token
        return [token for token in base_tokens if token]

    def _restore_latest_correction_artifacts(self) -> None:
        if self._last_result is None:
            return
        if self._last_result.run_dir:
            llm_dir = Path(self._last_result.run_dir) / "llm"
        elif self._last_result.summary_path:
            llm_dir = Path(self._last_result.summary_path).parent / "llm"
        else:
            return
        llm_dir.mkdir(parents=True, exist_ok=True)
        corrected_tokens = self._current_corrected_tokens()
        if not corrected_tokens:
            return
        corrected_path = llm_dir / "corrected_result.json"
        natural_text = (self._last_result.llm_final_text or self._last_result.main_result or "").strip()
        if self._last_result.llm_error_message and not self._last_result.llm_reconstruction_available:
            status = "llm_rerun_complete_with_fallback"
        else:
            status = "llm_rerun_complete"
        payload = {
            "final_text": " ".join(corrected_tokens).strip(),
            "final_tokens": corrected_tokens,
            "natural_text": natural_text,
            "llm_reconstruction_available": self._last_result.llm_reconstruction_available,
            "llm_error_message": self._last_result.llm_error_message,
            "correction_applied": True,
            "status": status,
            "uncertain_segments": [
                {
                    "segment_index": segment.segment_index,
                    "current_choice": self._correction_overrides.get(segment.segment_index, segment.current_choice),
                    "options": list(segment.options),
                    "reason": segment.reason,
                }
                for segment in self._last_result.uncertain_segments
            ],
        }
        corrected_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if natural_text:
            (llm_dir / "final_result.txt").write_text(natural_text + "\n", encoding="utf-8")
