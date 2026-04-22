from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal

from app.models.app_state import RecognitionResult


class LLMCorrectionWorker(QThread):
    """Background worker that re-runs LLM post-processing after manual token correction.

    Emits result_ready with an updated RecognitionResult, or error with a message string.
    Does NOT re-run the vision model — only the LLM reconstruction layer.
    """

    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        service,
        last_result: RecognitionResult,
        corrected_tokens: list[str],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._last_result = last_result
        self._corrected_tokens = corrected_tokens

    def run(self) -> None:
        try:
            result = self._service.re_run_llm_postprocess_with_tokens(
                corrected_tokens=self._corrected_tokens,
                last_result=self._last_result,
            )
            self.result_ready.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))
