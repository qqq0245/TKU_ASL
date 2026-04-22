from __future__ import annotations

from itertools import cycle

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from app.models.app_state import CandidateResult, LiveSessionState, RecognitionResult
from app.services.inference_service import InferenceService
from app.services.realtime_inference_worker import RealtimeInferenceWorker


class RealtimeController(QObject):
    state_changed = pyqtSignal(object)

    def __init__(self, service: InferenceService | None = None) -> None:
        super().__init__()
        self._service = service
        self._worker: RealtimeInferenceWorker | None = None
        self._use_real = False
        self._camera_index = 0

        # Mock fallback
        self._timer = QTimer(self)
        self._timer.setInterval(1800)
        self._timer.timeout.connect(self._advance_mock_state)
        self._sequence = cycle(
            [
                ("等待動作", RecognitionResult(debug_lines=["尚未開始即時辨識。"]), 42),
                (
                    "正在辨識",
                    RecognitionResult(
                        main_result="工作",
                        confidence_level="中",
                        confidence_score=82.0,
                        candidate_results=[
                            CandidateResult("你好", 61.0),
                            CandidateResult("朋友", 54.0),
                        ],
                        time_range="即時輸入",
                        quality_tip="手勢已捕捉到，請暫時保持姿勢。",
                        debug_lines=["已偵測到雙手", "正在比對手勢特徵"],
                        status_text="正在辨識",
                    ),
                    72,
                ),
                (
                    "辨識完成",
                    RecognitionResult(
                        main_result="工作",
                        confidence_level="高",
                        confidence_score=98.0,
                        candidate_results=[
                            CandidateResult("謝謝", 74.0),
                            CandidateResult("很好", 58.0),
                        ],
                        time_range="剛剛",
                        quality_tip="辨識成功。可稍候再做下一個動作。",
                        debug_lines=["已產生最終結果", "已更新最近辨識紀錄"],
                        status_text="辨識完成",
                    ),
                    88,
                ),
                (
                    "請稍候下一次辨識",
                    RecognitionResult(
                        main_result="工作",
                        confidence_level="高",
                        confidence_score=98.0,
                        candidate_results=[CandidateResult("謝謝", 74.0)],
                        time_range="剛剛",
                        quality_tip="系統正在準備下一次辨識。",
                        debug_lines=["冷卻中", "即將恢復等待狀態"],
                        status_text="請稍候下一次辨識",
                    ),
                    64,
                ),
            ]
        )
        self._recent_results = ["謝謝", "你好", "朋友", "很好"]

    def set_service(self, service: InferenceService) -> None:
        self._service = service
        self._use_real = service.is_model_loaded()

    def set_camera_index(self, index: int) -> None:
        self._camera_index = index

    def start(self) -> None:
        if self._use_real and self._service is not None:
            self._start_real()
        else:
            self._start_mock()

    def stop(self) -> None:
        # Stop real worker
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()
            self._worker.wait(3000)
            self._worker = None

        # Stop mock timer
        self._timer.stop()

        self.state_changed.emit(
            LiveSessionState(
                running=False,
                status_text="等待動作",
                current_result=RecognitionResult(),
                recent_results=self._recent_results,
                quality_score=0,
                quality_tip="即時辨識已停止。",
            )
        )

    # ── Real inference ──────────────────────────────────────────────

    def _start_real(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._worker = RealtimeInferenceWorker(
            self._service, self._camera_index, parent=self
        )
        self._worker.state_changed.connect(self._on_worker_state)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.start()

    def _on_worker_state(self, state: LiveSessionState) -> None:
        self._recent_results = list(state.recent_results)
        self.state_changed.emit(state)

    # ── Mock fallback ───────────────────────────────────────────────

    def _start_mock(self) -> None:
        if not self._timer.isActive():
            self._timer.start()
        self._advance_mock_state()

    def _advance_mock_state(self) -> None:
        status_text, result, quality_score = next(self._sequence)
        self._recent_results = [result.main_result] + [x for x in self._recent_results if x != result.main_result]
        self.state_changed.emit(
            LiveSessionState(
                running=True,
                status_text=status_text,
                current_result=result,
                recent_results=self._recent_results[:4],
                quality_score=quality_score,
                quality_tip=result.quality_tip,
            )
        )
