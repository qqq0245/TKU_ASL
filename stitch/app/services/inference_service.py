"""Inference service — wraps the UI-facing inference pipeline.

Provides a unified API for both video and real-time recognition.
Falls back to mock results if the real model cannot be loaded (e.g.
missing dependencies, wrong paths, etc.).
"""

from __future__ import annotations

import sys
import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from llm import SentencePostProcessor
    from llm.postprocess_sentence import fallback_natural_text as _llm_fallback_natural_text
except Exception:
    SentencePostProcessor = None
    _llm_fallback_natural_text = None
from app.models.app_state import CandidateResult, RecognitionResult
from app.models.app_state import UncertainSegment
from app.services.inference_bridge import SentenceInferenceBridge
from app.services.profile_loader import (
    get_inference_params,
    get_model_params,
    get_project_root,
    load_profile,
)

# ── Class name mapping ──────────────────────────────────────────────
CLASS_NAMES = [
    "TEACHER", "STUDENT", "FAMILY", "WANT", "GO",
    "LEARN", "STUDY", "WORK", "SCHOOL",
]

CLASS_NAME_ZH: dict[str, str] = {
    "TEACHER": "老師",
    "STUDENT": "學生",
    "FAMILY": "家庭",
    "WANT": "想要",
    "GO": "去",
    "LEARN": "學習",
    "STUDY": "讀書",
    "WORK": "工作",
    "SCHOOL": "學校",
}


def _ensure_src_path() -> None:
    """Add project src/ to sys.path so inference modules can be imported."""
    src = str(get_project_root() / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


# ── Lazy imports (may not be available) ─────────────────────────────
_torch = None
_cv2 = None
_inference_mod = None
_import_attempted = False


def _try_import_inference():
    global _torch, _cv2, _inference_mod, _import_attempted
    if _import_attempted:
        return
    _import_attempted = True
    try:
        _ensure_src_path()
        import torch as _t
        import cv2 as _c
        from inference import core9_video_inference as _m
        _torch = _t
        _cv2 = _c
        _inference_mod = _m
    except Exception:
        pass


class InferenceService:
    """Unified inference service for the desktop application."""

    def __init__(self) -> None:
        self._model = None
        self._device = None
        self._inference_cfg = None
        self._profile: dict[str, Any] = {}
        self._model_loaded = False
        self._pose_model = None
        self._hands_model = None
        self._sentence_bridge: SentenceInferenceBridge | None = None
        self._sentence_postprocessor: SentencePostProcessor | None = None

    # ── Model lifecycle ─────────────────────────────────────────────

    def load_model(self, profile_path: str) -> tuple[bool, str]:
        """Load the model from a profile. Returns (success, message)."""
        _try_import_inference()

        try:
            self._profile = load_profile(profile_path)
        except Exception as e:
            return False, f"無法讀取設定檔：{e}"

        if _torch is None or _inference_mod is None:
            return False, "推論引擎未安裝（需要 PyTorch + MediaPipe）。將使用模擬模式。"

        model_params = get_model_params(self._profile)
        inf_params = get_inference_params(self._profile)

        try:
            device = _torch.device("cpu")
            model, cfg = _inference_mod.load_model_from_run(
                model_params["run_reference"],
                device,
                threshold=inf_params["threshold"],
                stability_ratio_min=inf_params["stability_ratio_min"],
                false_trigger_ratio_max=inf_params["false_trigger_ratio_max"],
                decision_mode=inf_params["decision_mode"],
            )
            self._model = model
            self._device = device
            self._inference_cfg = cfg
            self._model_loaded = True
            return True, f"模型已載入：{model_params['run_reference']}"
        except Exception as e:
            self._model_loaded = False
            return False, f"模型載入失敗：{e}"

    def unload_model(self) -> None:
        self._model = None
        self._device = None
        self._inference_cfg = None
        self._model_loaded = False
        self._close_mediapipe()

    def is_model_loaded(self) -> bool:
        return self._model_loaded

    def is_sentence_demo_ready(self) -> bool:
        root = get_project_root()
        required = [
            root / "configs" / "final29_demo_config.json",
            root / "checkpoints" / "final29" / "fusion" / "best.pt",
            root / "checkpoints" / "final29" / "rgb" / "best.pt",
        ]
        return all(p.is_file() for p in required)

    def get_class_names(self) -> list[str]:
        return list(CLASS_NAMES)

    def get_profile(self) -> dict[str, Any]:
        return self._profile

    # ── MediaPipe lifecycle ─────────────────────────────────────────

    def _ensure_mediapipe(self) -> tuple[Any, Any]:
        if self._pose_model is not None and self._hands_model is not None:
            return self._pose_model, self._hands_model
        _ensure_src_path()
        from landmarks.core19_extractor import open_models
        self._pose_model, self._hands_model = open_models()
        return self._pose_model, self._hands_model

    def _close_mediapipe(self) -> None:
        if self._pose_model is not None:
            try:
                self._pose_model.close()
            except Exception:
                pass
            self._pose_model = None
        if self._hands_model is not None:
            try:
                self._hands_model.close()
            except Exception:
                pass
            self._hands_model = None

    # ── Video inference ─────────────────────────────────────────────

    def predict_video(
        self,
        video_path: str,
        *,
        progress_callback=None,
    ) -> RecognitionResult:
        """Run inference on a video file.  Returns a RecognitionResult."""
        return self._mock_video_result(video_path)

    def predict_sentence_demo_video(
        self,
        video_path: str,
        *,
        model_name: str = "fusion",
        decode_mode: str = "constrained_demo",
        allow_fallback: bool = True,
        enable_llm: bool = True,
        progress_callback=None,
    ) -> RecognitionResult:
        try:
            if self._sentence_bridge is None:
                self._sentence_bridge = SentenceInferenceBridge(get_project_root())
            result = self._sentence_bridge.run(
                video_path,
                model=model_name,
                decode_mode=decode_mode,
                fallback_enabled=allow_fallback,
                progress_callback=progress_callback,
            )
        except Exception as e:
            return RecognitionResult(
                main_result="錯誤",
                confidence_level="低",
                confidence_score=0.0,
                raw_model_confidence=0.0,
                final_decision_confidence=0.0,
                quality_tip=f"UI subprocess bridge 發生錯誤：{e}",
                debug_lines=[f"bridge_exception={e}"],
                status_text="辨識失敗",
                model_used=model_name,
                decode_mode=decode_mode,
                fallback_used=False,
                input_path=video_path,
                llm_enabled=enable_llm,
            )

        conf_summary = result.get("confidence_summary", {}) or {}
        raw_conf = float(conf_summary.get("raw_model_confidence", conf_summary.get("sequence_confidence", 0.0)) or 0.0)
        decision_conf = float(conf_summary.get("final_decision_confidence", raw_conf) or 0.0)
        if decision_conf >= 0.80:
            conf_level = "高"
        elif decision_conf >= 0.55:
            conf_level = "中"
        else:
            conf_level = "低"

        output_text = (result.get("output_text") or "").strip()
        if not result.get("success", False):
            error_message = result.get("error_message", "模型未輸出有效句子。")
            log_path = result.get("log_path", "")
            return RecognitionResult(
                main_result="無法辨識",
                confidence_level=conf_level,
                confidence_score=round(decision_conf * 100.0, 1),
                raw_model_confidence=round(raw_conf * 100.0, 1),
                final_decision_confidence=round(decision_conf * 100.0, 1),
                quality_tip=error_message,
                debug_lines=[
                    f"input={video_path}",
                    f"model_requested={model_name}",
                    f"decode_mode={decode_mode}",
                    f"raw_sequence={result.get('raw_sequence_path', '')}",
                    f"raw_window={result.get('raw_window_path', '')}",
                    f"summary={result.get('summary_json_path', '')}",
                    f"log={log_path}",
                ],
                status_text="辨識失敗",
                model_used=str(result.get("model_used", model_name)),
                decode_mode=decode_mode,
                fallback_used=bool(result.get("fallback_used", False)),
                fallback_attempted=bool(result.get("fallback_attempted", False)),
                fallback_reason=str(result.get("fallback_reason", "")),
                input_path=video_path,
                log_path=log_path,
                summary_path=str(result.get("summary_json_path", "")),
                sequence_path=str(result.get("raw_sequence_path", "")),
                window_path=str(result.get("raw_window_path", "")),
                raw_tokens=list(result.get("raw_tokens", [])),
                uncertain_segments=self._uncertain_segments_from_result(result),
                confidence_notes=list(result.get("confidence_notes", [])),
                llm_enabled=enable_llm,
                run_dir=str(result.get("run_dir", "")),
                llm_reconstruction_available=False,
            )

        template_candidates = list(result.get("template_candidates", []))
        if decode_mode == "constrained_demo" and template_candidates:
            candidates = [
                CandidateResult(
                    label=str(item.get("label", "")),
                    score=float(item.get("score", 0.0) or 0.0),
                    source=str(item.get("source", "constrained template")),
                    detail=str(item.get("detail", "")),
                )
                for item in template_candidates[:3]
            ]
        else:
            token_counts = conf_summary.get("token_counts", {}) or {}
            sorted_tokens = sorted(token_counts.items(), key=lambda kv: kv[1], reverse=True)
            candidates = [
                CandidateResult(
                    label=f"{tok}",
                    score=float(cnt),
                    source="window token vote",
                    detail="raw smoothed token frequency",
                )
                for tok, cnt in sorted_tokens[:3]
            ]
        fallback_used = bool(result.get("fallback_used", False))
        fallback_attempted = bool(result.get("fallback_attempted", fallback_used))
        fallback_reason = str(result.get("fallback_reason", ""))
        quality_tip = "句子辨識完成。"
        if fallback_used:
            quality_tip += f" 已啟用 fallback：{fallback_reason or 'fusion->rgb'}。"
        elif fallback_attempted:
            quality_tip += f" 已嘗試 fallback，但保留原主模型結果：{fallback_reason or 'primary kept'}。"

        raw_tokens = list(result.get("raw_tokens", []))
        run_dir_str = str(result.get("run_dir", ""))
        llm_final_text = output_text
        llm_confidence_level = conf_level
        llm_notes: list[str] = []
        llm_reconstruction_available = True
        llm_error_message = ""
        uncertain_segments = self._uncertain_segments_from_result(result)

        if enable_llm:
            try:
                if progress_callback is not None:
                    progress_callback("LLM 重組中")
                llm_payload, llm_result = self._run_llm_postprocess(
                    result=result,
                    video_path=video_path,
                    decode_mode=decode_mode,
                )
                llm_final_text = (
                    str(llm_result.get("natural_text", "")).strip()
                    or str(llm_result.get("final_text", "")).strip()
                    or output_text
                )
                llm_confidence_level = str(llm_result.get("confidence_level", conf_level))
                llm_notes = [str(note) for note in llm_result.get("notes", [])]
                uncertain_segments = [
                    UncertainSegment(
                        segment_index=int(item.get("segment_index", idx)),
                        current_choice=str(item.get("current_choice", "")),
                        options=[str(option) for option in item.get("options", [])],
                        reason=str(item.get("reason", "")),
                        start_sec=float(item.get("start_sec", 0.0) or 0.0),
                        end_sec=float(item.get("end_sec", 0.0) or 0.0),
                    )
                    for idx, item in enumerate(llm_result.get("uncertain_segments", []))
                ]
                if not uncertain_segments:
                    uncertain_segments = self._uncertain_segments_from_result(result)
                if llm_notes:
                    quality_tip += f" LLM：{' | '.join(llm_notes[:2])}"
            except Exception as exc:
                llm_notes = [f"LLM unavailable: {exc}"]
                llm_reconstruction_available = False
                llm_error_message = str(exc)
                quality_tip += f" LLM 未啟用：{exc}"

        return RecognitionResult(
            main_result=llm_final_text,
            confidence_level=conf_level,
            confidence_score=round(decision_conf * 100.0, 1),
            raw_model_confidence=round(raw_conf * 100.0, 1),
            final_decision_confidence=round(decision_conf * 100.0, 1),
            candidate_results=candidates,
            time_range=Path(video_path).name,
            quality_tip=quality_tip,
            debug_lines=[
                f"input={video_path}",
                f"model_used={result.get('model_used', model_name)}",
                f"decode_mode={decode_mode}",
                f"fallback_used={fallback_used}",
                f"fallback_attempted={fallback_attempted}",
                f"fallback_reason={fallback_reason}",
                f"raw_model_confidence={raw_conf:.4f}",
                f"final_decision_confidence={decision_conf:.4f}",
                f"avg_margin={float(conf_summary.get('avg_margin', 0.0) or 0.0):.4f}",
                f"template_match={float(conf_summary.get('template_match', 0.0) or 0.0):.4f}",
                f"template_margin={float(conf_summary.get('template_margin', 0.0) or 0.0):.4f}",
                f"num_windows={conf_summary.get('num_windows', 0)}",
                f"raw_sequence={result.get('raw_sequence_path', '')}",
                f"raw_window={result.get('raw_window_path', '')}",
                f"summary={result.get('summary_json_path', '')}",
                f"log={result.get('log_path', '')}",
            ],
            status_text="辨識完成",
            model_used=str(result.get("model_used", model_name)),
            decode_mode=decode_mode,
            fallback_used=fallback_used,
            fallback_attempted=fallback_attempted,
            fallback_reason=fallback_reason,
            input_path=video_path,
            log_path=str(result.get("log_path", "")),
            summary_path=str(result.get("summary_json_path", "")),
            sequence_path=str(result.get("raw_sequence_path", "")),
            window_path=str(result.get("raw_window_path", "")),
            raw_tokens=raw_tokens,
            llm_enabled=enable_llm,
            llm_model=self._current_llm_model(),
            llm_final_text=llm_final_text,
            llm_confidence_level=llm_confidence_level,
            llm_notes=llm_notes,
            uncertain_segments=uncertain_segments,
            corrected_text=llm_final_text,
            confidence_notes=list(result.get("confidence_notes", [])),
            run_dir=run_dir_str,
            llm_reconstruction_available=llm_reconstruction_available,
            llm_error_message=llm_error_message,
        )

    def re_run_llm_postprocess_with_tokens(
        self,
        corrected_tokens: list[str],
        last_result: "RecognitionResult",
    ) -> "RecognitionResult":
        """Re-run LLM post-processing with a manually corrected token sequence.

        Does NOT re-run the vision model. Only the LLM layer runs again.
        Saves corrected_result.json and final_result.txt to the same run llm/ dir.
        Returns an updated RecognitionResult with original vision metadata preserved.
        """
        # Determine output directory
        if last_result.run_dir:
            llm_dir = Path(last_result.run_dir) / "llm"
        elif last_result.summary_path:
            llm_dir = Path(last_result.summary_path).parent / "llm"
        else:
            llm_dir = (
                get_project_root()
                / "demo_outputs" / "final29_showcase" / "ui_runs" / "correction_fallback" / "llm"
            )
        llm_dir.mkdir(parents=True, exist_ok=True)

        llm_reconstruction_available = True
        llm_error_message = ""
        llm_notes: list[str] = []

        # Re-read CSV data from original run (same files, different token input)
        window_rows = self._read_csv_rows(last_result.window_path)
        sequence_rows = self._read_csv_rows(last_result.sequence_path)

        # Ensure postprocessor is ready
        if SentencePostProcessor is not None and self._sentence_postprocessor is None:
            self._sentence_postprocessor = SentencePostProcessor(get_project_root())

        # Build payload — corrected_tokens replaces collapsed_tokens
        allowed_vocab: list[str] = []
        expected_templates: list[list[str]] = []
        if self._sentence_postprocessor is not None:
            allowed_vocab = self._sentence_postprocessor.config.get("allowed_demo_vocab", [])
            if last_result.decode_mode == "constrained_demo":
                expected_templates = self._sentence_postprocessor.config.get(
                    "constrained_demo_templates", []
                )

        payload = {
            "model_used": last_result.model_used,
            "decode_mode": last_result.decode_mode,
            "raw_tokens": list(last_result.raw_tokens),
            "collapsed_tokens": corrected_tokens,
            "corrected_tokens": corrected_tokens,
            "correction_applied": True,
            "allowed_vocab": allowed_vocab,
            "expected_templates": expected_templates,
            "segments": self._build_segments(window_rows),
            "fallback_used": last_result.fallback_used,
            "source_video": last_result.input_path,
            "sequence_rows": sequence_rows,
        }
        (llm_dir / "raw_inference.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        # Run LLM — skip Ollama call when the original run already found it offline.
        # This avoids the full 60 s timeout and returns a deterministic result fast.
        llm_natural_text = ""
        llm_final_text = " ".join(corrected_tokens)

        _skip_llm_call = not last_result.llm_reconstruction_available

        if SentencePostProcessor is None or self._sentence_postprocessor is None:
            llm_reconstruction_available = False
            llm_error_message = "LLM postprocessor module unavailable"
            llm_notes = ["LLM unavailable: module not found"]
        elif _skip_llm_call:
            # Carry forward the original error state; do not attempt to reconnect.
            llm_reconstruction_available = False
            llm_error_message = last_result.llm_error_message or "Ollama unavailable"
            llm_notes = [f"LLM skipped (was offline): {llm_error_message}"]
        else:
            try:
                request_payload, raw_response, normalized = self._sentence_postprocessor.process(
                    payload
                )
                (llm_dir / "llm_request.json").write_text(
                    json.dumps(request_payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (llm_dir / "llm_response.json").write_text(
                    json.dumps(raw_response, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                llm_natural_text = (
                    str(normalized.get("natural_text", "")).strip()
                    or str(normalized.get("final_text", "")).strip()
                )
                llm_final_text = str(
                    normalized.get("final_text", " ".join(corrected_tokens))
                ).strip()
                llm_notes = [str(n) for n in normalized.get("notes", [])]
            except Exception as exc:
                llm_reconstruction_available = False
                llm_error_message = str(exc)
                llm_notes = [f"LLM unavailable: {exc}"]

        # Always produce a natural sentence — deterministic fallback when LLM fails
        if not llm_natural_text:
            if _llm_fallback_natural_text is not None:
                llm_natural_text = _llm_fallback_natural_text(corrected_tokens)
            else:
                llm_natural_text = " ".join(corrected_tokens)

        # Update uncertain segments: preserve options/reason, reflect corrected choices
        updated_uncertain: list[UncertainSegment] = []
        for seg in last_result.uncertain_segments:
            idx = seg.segment_index
            choice = (
                corrected_tokens[idx]
                if idx < len(corrected_tokens)
                else seg.current_choice
            )
            updated_uncertain.append(
                UncertainSegment(
                    segment_index=idx,
                    current_choice=choice,
                    options=list(seg.options),
                    reason=seg.reason,
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                )
            )

        # Save corrected artifacts
        artifact_status = (
            "llm_rerun_complete"
            if llm_reconstruction_available
            else "llm_rerun_complete_with_fallback"
        )
        corrected_payload = {
            "final_text": " ".join(corrected_tokens),
            "final_tokens": corrected_tokens,
            "natural_text": llm_natural_text,
            "llm_reconstruction_available": llm_reconstruction_available,
            "llm_error_message": llm_error_message,
            "correction_applied": True,
            "status": artifact_status,
            "uncertain_segments": [
                {
                    "segment_index": s.segment_index,
                    "current_choice": s.current_choice,
                    "options": s.options,
                    "reason": s.reason,
                }
                for s in updated_uncertain
            ],
        }
        (llm_dir / "corrected_result.json").write_text(
            json.dumps(corrected_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (llm_dir / "final_result.txt").write_text(llm_natural_text + "\n", encoding="utf-8")

        quality_tip = (
            "已套用人工修正並完成 LLM 重組。"
            if llm_reconstruction_available
            else "已套用人工修正（LLM 不可用：已使用確定性自然語言）。"
        )

        return replace(
            last_result,
            main_result=llm_natural_text,
            llm_final_text=llm_natural_text,
            corrected_text=llm_natural_text,
            llm_notes=llm_notes,
            uncertain_segments=updated_uncertain,
            llm_reconstruction_available=llm_reconstruction_available,
            llm_error_message=llm_error_message,
            quality_tip=quality_tip,
            status_text="辨識完成（已修正）",
        )

    def _uncertain_segments_from_result(self, result: dict[str, Any]) -> list[UncertainSegment]:
        return [
            UncertainSegment(
                segment_index=int(item.get("segment_index", idx)),
                current_choice=str(item.get("current_choice", "")),
                options=[str(option) for option in item.get("options", [])[:3]],
                reason=str(item.get("reason", "")),
                start_sec=float(item.get("start_sec", 0.0) or 0.0),
                end_sec=float(item.get("end_sec", 0.0) or 0.0),
            )
            for idx, item in enumerate(result.get("uncertain_segments", []))
        ]

    def _current_llm_model(self) -> str:
        if self._sentence_postprocessor is None:
            return ""
        config = getattr(self._sentence_postprocessor, "config", {})
        if not isinstance(config, dict):
            return ""
        return str(config.get("model", ""))

    def _read_csv_rows(self, path_str: str) -> list[dict[str, str]]:
        path = Path(path_str)
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _build_segments(self, window_rows: list[dict[str, str]], fps: float = 30.0) -> list[dict[str, Any]]:
        segments: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for row in window_rows:
            token = str(row.get("top1_smooth", "")).strip()
            if not token or token == "BLANK":
                continue
            topk_items = []
            for part in str(row.get("topk_raw", "")).split("|"):
                if ":" not in part:
                    continue
                gloss, conf = part.split(":", 1)
                topk_items.append({"token": gloss, "confidence": float(conf)})
            start_sec = float(row.get("start_frame", 0) or 0) / fps
            end_sec = float(row.get("end_frame", 0) or 0) / fps
            if current is None or current["top1"] != token:
                if current is not None:
                    segments.append(current)
                current = {
                    "segment_index": len(segments),
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "top1": token,
                    "topk": topk_items,
                    "confidence": float(row.get("top1_conf_smooth", 0.0) or 0.0),
                    "margin": float(row.get("margin_smooth", 0.0) or 0.0),
                }
            else:
                current["end_sec"] = end_sec
                current["confidence"] = max(current["confidence"], float(row.get("top1_conf_smooth", 0.0) or 0.0))
                current["margin"] = min(current["margin"], float(row.get("margin_smooth", 0.0) or 0.0))
        if current is not None:
            segments.append(current)
        return segments

    def _run_llm_postprocess(self, *, result: dict[str, Any], video_path: str, decode_mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if SentencePostProcessor is None:
            raise RuntimeError("LLM postprocessor module unavailable in current runtime")
        if self._sentence_postprocessor is None:
            self._sentence_postprocessor = SentencePostProcessor(get_project_root())

        sequence_rows = self._read_csv_rows(str(result.get("raw_sequence_path", "")))
        window_rows = self._read_csv_rows(str(result.get("raw_window_path", "")))
        run_dir = Path(str(result.get("run_dir", "")))
        llm_dir = run_dir / "llm"
        llm_dir.mkdir(parents=True, exist_ok=True)

        raw_tokens = list(result.get("raw_tokens", []))
        payload = {
            "model_used": result.get("model_used", ""),
            "decode_mode": decode_mode,
            "raw_tokens": raw_tokens,
            "collapsed_tokens": raw_tokens,
            "allowed_vocab": self._sentence_postprocessor.config.get("allowed_demo_vocab", []),
            "expected_templates": self._sentence_postprocessor.config.get("constrained_demo_templates", []) if decode_mode == "constrained_demo" else [],
            "segments": self._build_segments(window_rows),
            "fallback_used": bool(result.get("fallback_used", False)),
            "source_video": video_path,
            "sequence_rows": sequence_rows,
        }
        (llm_dir / "raw_inference.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        request_payload, raw_response, normalized = self._sentence_postprocessor.process(payload)
        (llm_dir / "llm_request.json").write_text(json.dumps(request_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (llm_dir / "llm_response.json").write_text(json.dumps(raw_response, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (llm_dir / "final_result.txt").write_text(str(normalized.get("final_text", "")) + "\n", encoding="utf-8")
        normalized["llm_dir"] = str(llm_dir)
        return payload, normalized

    # ── Single-frame prediction (for real-time) ─────────────────────

    def predict_landmarks(self, landmark_frames: list[np.ndarray]) -> tuple[str, float, np.ndarray]:
        """Predict from a list of landmark frames.  Returns (label, confidence, probs)."""
        if not self._model_loaded or _inference_mod is None:
            return "IDLE", 0.0, np.zeros(len(CLASS_NAMES), dtype=np.float32)
        return _inference_mod._predict(self._model, self._device, landmark_frames)

    # ── Mock fallback ───────────────────────────────────────────────

    @staticmethod
    def _mock_video_result(video_path: str) -> RecognitionResult:
        name = Path(video_path).stem if video_path else "工作"
        return RecognitionResult(
            main_result=name if name and name != "." else "工作",
            confidence_level="高",
            confidence_score=92.0,
            candidate_results=[
                CandidateResult("學習", 78.0),
                CandidateResult("讀書", 64.0),
            ],
            time_range="0.0s — 3.2s",
            quality_tip="（模擬模式）推論引擎未載入，此為模擬結果。",
            debug_lines=[
                "[MOCK] 推論引擎未載入",
                "[MOCK] 使用模擬資料",
                "[MOCK] 若要使用真實模型，請確認 PyTorch 與 MediaPipe 已安裝",
            ],
            status_text="辨識完成（模擬）",
        )
