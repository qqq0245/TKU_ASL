from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


ConfidenceLevel = Literal["高", "中", "低"]


@dataclass
class CandidateResult:
    label: str
    score: float
    source: str = ""
    detail: str = ""


@dataclass
class UncertainSegment:
    segment_index: int
    current_choice: str
    options: list[str] = field(default_factory=list)
    reason: str = ""
    start_sec: float = 0.0
    end_sec: float = 0.0


@dataclass
class RecognitionResult:
    main_result: str = "尚未辨識"
    confidence_level: ConfidenceLevel = "低"
    confidence_score: float = 0.0
    raw_model_confidence: float = 0.0
    final_decision_confidence: float = 0.0
    candidate_results: list[CandidateResult] = field(default_factory=list)
    time_range: str = "-"
    quality_tip: str = "請讓雙手保持在畫面中央。"
    debug_lines: list[str] = field(default_factory=list)
    status_text: str = "等待動作"
    model_used: str = ""
    decode_mode: str = ""
    fallback_used: bool = False
    fallback_attempted: bool = False
    fallback_reason: str = ""
    input_path: str = ""
    log_path: str = ""
    summary_path: str = ""
    sequence_path: str = ""
    window_path: str = ""
    raw_tokens: list[str] = field(default_factory=list)
    llm_enabled: bool = False
    llm_model: str = ""
    llm_final_text: str = ""
    llm_confidence_level: str = ""
    llm_notes: list[str] = field(default_factory=list)
    uncertain_segments: list[UncertainSegment] = field(default_factory=list)
    corrected_text: str = ""
    confidence_notes: list[str] = field(default_factory=list)
    run_dir: str = ""
    llm_reconstruction_available: bool = True
    llm_error_message: str = ""


@dataclass
class LiveSessionState:
    running: bool = False
    status_text: str = "等待動作"
    current_result: RecognitionResult = field(default_factory=RecognitionResult)
    recent_results: list[str] = field(default_factory=list)
    quality_score: int = 0
    quality_tip: str = "請保持雙手清楚可見。"


@dataclass
class AppSettings:
    camera_name: str = "預設攝影機"
    show_skeleton: bool = False
    show_candidates: bool = True
    developer_mode: bool = False
    profile_name: str = "deploy"


@dataclass
class AppState:
    current_page: str = "home"
    selected_video_path: str = ""
    video_result: RecognitionResult = field(default_factory=RecognitionResult)
    live_state: LiveSessionState = field(default_factory=LiveSessionState)
    settings: AppSettings = field(default_factory=AppSettings)
