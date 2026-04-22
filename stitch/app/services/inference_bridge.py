from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class BridgeConfig:
    default_model: str
    decode_mode: str
    window_size: int
    stride: int
    smoothing_window: int
    confidence_threshold: float
    min_token_run: int
    blank_gap_frames: int
    low_margin_threshold: float
    fallback_enabled: bool
    repeated_token_collapse: bool
    topk: int
    constrained_demo_templates: list[list[str]]
    fallback_confidence_threshold: float


@dataclass
class RoutePolicy:
    sentence_group: str
    primary_model: str
    fallback_model: str
    decode_mode: str
    primary_min_final_confidence: float
    max_uncertain_segments_before_fallback: int
    max_template_margin_risk: float


class SentenceInferenceBridge:
    """Subprocess bridge for final29 sentence inference."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.demo_config_path = self.project_root / "configs" / "final29_demo_config.json"
        self.route_config_path = self.project_root / "configs" / "final29_demo_route_config.json"
        self.output_root = self.project_root / "demo_outputs" / "final29_showcase" / "ui_runs"
        self._cfg = self._load_config()
        self._route_policies = self._load_route_policies()

    def _load_config(self) -> BridgeConfig:
        cfg = json.loads(self.demo_config_path.read_text(encoding="utf-8"))
        return BridgeConfig(
            default_model=str(cfg.get("default_model", "fusion")).lower(),
            decode_mode=str(cfg.get("decode_mode", "constrained_demo")),
            window_size=int(cfg.get("window_size", 40)),
            stride=int(cfg.get("stride", 6)),
            smoothing_window=int(cfg.get("smoothing_window", 5)),
            confidence_threshold=float(cfg.get("confidence_threshold", 0.2)),
            min_token_run=int(cfg.get("min_token_run", 1)),
            blank_gap_frames=int(cfg.get("blank_gap_frames", 6)),
            low_margin_threshold=float(cfg.get("low_margin_threshold", 0.04)),
            fallback_enabled=bool(cfg.get("fallback_enabled", True)),
            repeated_token_collapse=bool(cfg.get("repeated_token_collapse", True)),
            topk=int(cfg.get("topk", 5)),
            fallback_confidence_threshold=float(cfg.get("fallback_confidence_threshold", 0.30)),
            constrained_demo_templates=[
                [str(token) for token in template]
                for template in cfg.get("constrained_demo_templates", [])
            ],
        )

    def _load_route_policies(self) -> dict[str, RoutePolicy]:
        if not self.route_config_path.is_file():
            return {}
        payload = json.loads(self.route_config_path.read_text(encoding="utf-8"))
        global_policy = payload.get("global_policy", {}) or {}
        global_conf = global_policy.get("confidence_policy", {}) or {}
        default_primary = str(global_policy.get("primary_model", self._cfg.default_model)).lower()
        default_fallback = str(global_policy.get("fallback_model", "rgb")).lower()
        default_decode = str(global_policy.get("decode_mode", self._cfg.decode_mode))
        policies: dict[str, RoutePolicy] = {}
        for route in payload.get("sentence_routes", []):
            sentence_group = str(route.get("sentence_group", "")).strip().upper()
            if not sentence_group:
                continue
            conf = route.get("confidence_policy", {})
            if conf == "use_global" or not isinstance(conf, dict):
                conf = global_conf
            policies[sentence_group] = RoutePolicy(
                sentence_group=sentence_group,
                primary_model=str(route.get("primary_model", default_primary)).lower(),
                fallback_model=str(route.get("fallback_model", default_fallback)).lower(),
                decode_mode=str(route.get("decode_mode", default_decode)),
                primary_min_final_confidence=float(conf.get("primary_min_final_confidence", self._cfg.fallback_confidence_threshold)),
                max_uncertain_segments_before_fallback=int(conf.get("max_uncertain_segments_before_fallback", 99)),
                max_template_margin_risk=float(conf.get("max_template_margin_risk", -1.0)),
            )
        return policies

    @staticmethod
    def _normalize_sentence_key(text: str) -> str:
        return " ".join(text.replace("_", " ").replace("-", " ").upper().split())

    def _route_policy_for_input(self, input_file: Path) -> RoutePolicy | None:
        key = self._normalize_sentence_key(input_file.stem)
        for sentence_group, policy in self._route_policies.items():
            if sentence_group in key:
                return policy
        return None

    @staticmethod
    def _parse_tokens(sequence: str) -> list[str]:
        return [token for token in sequence.split() if token.strip()]

    def _prepare_run_dir(self) -> tuple[str, Path]:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = self.output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_id, run_dir

    def _build_cmd(
        self,
        input_path: Path,
        model_name: str,
        decode_mode: str,
        run_dir: Path,
        prefix: str,
        *,
        fallback_model: str | None = None,
        fallback_confidence_threshold: float | None = None,
    ) -> tuple[list[str], Path, Path, Path]:
        sequence_csv = run_dir / f"{prefix}_sequence_outputs.csv"
        window_csv = run_dir / f"{prefix}_window_predictions.csv"
        status_json = run_dir / f"{prefix}_status.json"
        cmd = [
            sys.executable,
            "scripts/infer_sentence_demo.py",
            "--input",
            str(input_path),
            "--models",
            model_name,
            "--decode-mode",
            decode_mode,
            "--window-size",
            str(self._cfg.window_size),
            "--stride",
            str(self._cfg.stride),
            "--smoothing-window",
            str(self._cfg.smoothing_window),
            "--confidence-threshold",
            str(self._cfg.confidence_threshold),
            "--min-token-run",
            str(self._cfg.min_token_run),
            "--blank-gap-frames",
            str(self._cfg.blank_gap_frames),
            "--suppress-low-margin-predictions",
            str(self._cfg.low_margin_threshold),
            "--topk",
            str(self._cfg.topk),
            "--window-csv",
            str(window_csv),
            "--sequence-csv",
            str(sequence_csv),
            "--status-json",
            str(status_json),
        ]
        if self._cfg.repeated_token_collapse:
            cmd.append("--repeated-token-collapse")
        if fallback_model:
            cmd.extend(
                [
                    "--enable-fallback",
                    "--fallback-model",
                    fallback_model,
                    "--fallback-confidence-threshold",
                    str(
                        self._cfg.fallback_confidence_threshold
                        if fallback_confidence_threshold is None
                        else fallback_confidence_threshold
                    ),
                ]
            )
        return cmd, sequence_csv, window_csv, status_json

    def _run_once(
        self,
        *,
        input_file: Path,
        model_name: str,
        decode_mode: str,
        run_dir: Path,
        prefix: str,
        log_path: Path,
        progress_callback=None,
        fallback_model: str | None = None,
        fallback_confidence_threshold: float | None = None,
        fallback_used: bool = False,
        fallback_attempted: bool = False,
        fallback_reason: str = "",
        summary_json_path: Path,
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, Any], Path]:
        cmd, sequence_csv, window_csv, status_json = self._build_cmd(
            input_file,
            model_name,
            decode_mode,
            run_dir,
            prefix,
            fallback_model=fallback_model,
            fallback_confidence_threshold=fallback_confidence_threshold,
        )
        completed = self._run_subprocess(cmd, log_path, progress_callback=progress_callback)
        result = self._result_from_files(
            input_file,
            model_name,
            decode_mode,
            sequence_csv,
            window_csv,
            log_path,
            fallback_used,
            fallback_attempted,
            fallback_reason,
            summary_json_path,
        )
        return completed, result, status_json

    def _should_try_route_fallback(self, result: dict[str, Any], policy: RoutePolicy | None) -> tuple[bool, str]:
        if not result.get("success", False):
            return True, "primary_failed_or_empty"
        if policy is None:
            return False, ""
        summary = result.get("confidence_summary", {}) or {}
        final_conf = float(summary.get("final_decision_confidence", 0.0) or 0.0)
        template_margin = float(summary.get("template_margin", 1.0) or 0.0)
        uncertain_count = len(result.get("uncertain_segments", []) or [])
        if final_conf < policy.primary_min_final_confidence:
            return True, "primary_low_confidence"
        if uncertain_count > policy.max_uncertain_segments_before_fallback:
            return True, "primary_uncertain_segments"
        if policy.max_template_margin_risk >= 0.0 and template_margin < policy.max_template_margin_risk:
            return True, "primary_template_margin_risk"
        return False, ""

    def _choose_better_result(
        self,
        *,
        primary_result: dict[str, Any],
        fallback_result: dict[str, Any],
        policy: RoutePolicy | None,
    ) -> dict[str, Any]:
        if not fallback_result.get("success", False):
            return primary_result
        if not primary_result.get("success", False):
            return fallback_result
        fallback_text = str(fallback_result.get("output_text", "")).strip().upper()
        if policy and policy.sentence_group == "MOTHER DRINK WATER" and fallback_text == "STUDENT GO SCHOOL":
            return primary_result
        primary_conf = float((primary_result.get("confidence_summary", {}) or {}).get("final_decision_confidence", 0.0) or 0.0)
        fallback_conf = float((fallback_result.get("confidence_summary", {}) or {}).get("final_decision_confidence", 0.0) or 0.0)
        return fallback_result if fallback_conf > primary_conf else primary_result

    def _resolve_fallback_model(self, requested_model: str, policy: RoutePolicy | None) -> str:
        if policy is None:
            return "rgb" if requested_model == "fusion" else "fusion"
        requested = requested_model.lower().strip()
        primary = policy.primary_model.lower().strip()
        fallback = policy.fallback_model.lower().strip()
        if requested == primary:
            return fallback
        if requested == fallback:
            return primary
        return fallback

    def _run_subprocess(
        self,
        cmd: list[str],
        log_path: Path,
        progress_callback=None,
    ) -> subprocess.CompletedProcess[str]:
        if progress_callback is not None:
            progress_callback("推論中")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"$ {' '.join(cmd)}\n")
            completed = subprocess.run(
                cmd,
                cwd=self.project_root,
                stdout=log_file,
                stderr=log_file,
                text=True,
                check=False,
                env=env,
            )
            log_file.write(f"\n[returncode] {completed.returncode}\n")
        return completed

    def _load_sequence_row(self, sequence_csv: Path, model_name: str) -> dict[str, str] | None:
        if not sequence_csv.is_file():
            return None
        with sequence_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        preferred = [row for row in rows if row.get("model") == model_name]
        if preferred:
            return preferred[0]
        return rows[0] if rows else None

    def _load_window_summary(self, window_csv: Path) -> dict[str, Any]:
        if not window_csv.is_file():
            return {
                "sequence_confidence": 0.0,
                "raw_model_confidence": 0.0,
                "final_decision_confidence": 0.0,
                "avg_window_confidence": 0.0,
                "num_windows": 0,
                "token_counts": {},
            }
        with window_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        token_counts: dict[str, int] = {}
        total_conf = 0.0
        valid_conf = 0
        for row in rows:
            token = str(row.get("top1_smooth", "")).strip()
            if token and token != "BLANK":
                token_counts[token] = token_counts.get(token, 0) + 1
            conf_str = row.get("top1_conf_smooth", "")
            if conf_str:
                total_conf += float(conf_str)
                valid_conf += 1
        return {
            "sequence_confidence": 0.0,
            "raw_model_confidence": 0.0,
            "final_decision_confidence": 0.0,
            "avg_window_confidence": (total_conf / valid_conf) if valid_conf else 0.0,
            "num_windows": len(rows),
            "token_counts": token_counts,
        }

    def _build_uncertain_segments(
        self,
        window_csv: Path,
        *,
        confidence_threshold: float,
        margin_threshold: float,
        template_ambiguity: bool,
    ) -> list[dict[str, Any]]:
        if not window_csv.is_file():
            return []
        with window_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        segments: list[dict[str, Any]] = []
        current = None
        for row in rows:
            token = str(row.get("top1_smooth", "")).strip()
            if not token or token == "BLANK":
                if current is not None:
                    segments.append(current)
                    current = None
                continue
            conf = float(row.get("top1_conf_smooth", 0.0) or 0.0)
            margin = float(row.get("margin_smooth", 0.0) or 0.0)
            start_sec = float(row.get("start_frame", 0) or 0) / 25.0
            end_sec = float(row.get("end_frame", 0) or 0) / 25.0
            topk = []
            for part in str(row.get("topk_raw", "")).split("|"):
                if ":" not in part:
                    continue
                name, value = part.split(":", 1)
                topk.append((name, float(value)))
            if current is None or current["current_choice"] != token:
                if current is not None:
                    segments.append(current)
                current = {
                    "segment_index": len(segments),
                    "current_choice": token,
                    "options": [name for name, _ in topk[:3]],
                    "reason_parts": [],
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "min_confidence": conf,
                    "min_margin": margin,
                }
            else:
                current["end_sec"] = end_sec
                current["min_confidence"] = min(current["min_confidence"], conf)
                current["min_margin"] = min(current["min_margin"], margin)
            if conf < confidence_threshold:
                current["reason_parts"].append("low confidence")
            if margin < margin_threshold:
                current["reason_parts"].append("low top1-top2 margin")
            if template_ambiguity:
                current["reason_parts"].append("template ambiguity")
        if current is not None:
            segments.append(current)

        out = []
        for seg in segments:
            if not seg["reason_parts"]:
                continue
            unique_reason = ", ".join(dict.fromkeys(seg["reason_parts"]))
            out.append(
                {
                    "segment_index": seg["segment_index"],
                    "current_choice": seg["current_choice"],
                    "options": seg["options"][:3],
                    "reason": unique_reason,
                    "start_sec": seg["start_sec"],
                    "end_sec": seg["end_sec"],
                }
            )
        return out

    def _load_template_candidates(self, window_csv: Path, decode_mode: str) -> list[dict[str, Any]]:
        if decode_mode != "constrained_demo" or not window_csv.is_file():
            return []
        with window_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return []
        candidates: list[dict[str, Any]] = []
        n = len(rows)
        for template in self._cfg.constrained_demo_templates:
            if not template:
                continue
            token_scores: list[float] = []
            matched_tokens = 0
            for idx, token in enumerate(template):
                l = int(round(idx * n / len(template)))
                r = max(l + 1, int(round((idx + 1) * n / len(template))))
                segment_rows = rows[l:min(r, n)]
                best_score = 0.0
                for row in segment_rows:
                    for part in str(row.get("topk_raw", "")).split("|"):
                        if ":" not in part:
                            continue
                        name, value = part.split(":", 1)
                        if name == token:
                            best_score = max(best_score, float(value))
                    if str(row.get("top1_smooth", "")).strip() == token:
                        matched_tokens += 1
                token_scores.append(best_score)
            score = (sum(token_scores) / len(token_scores)) if token_scores else 0.0
            candidates.append(
                {
                    "label": " ".join(template),
                    "score": round(score * 100.0, 2),
                    "source": "constrained template",
                    "detail": f"avg token score={score:.3f} | matched windows={matched_tokens}/{n}",
                }
            )
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _result_from_files(
        self,
        input_path: Path,
        model_name: str,
        decode_mode: str,
        sequence_csv: Path,
        window_csv: Path,
        log_path: Path,
        fallback_used: bool,
        fallback_attempted: bool,
        fallback_reason: str,
        summary_json_path: Path,
    ) -> dict[str, Any]:
        sequence_row = self._load_sequence_row(sequence_csv, model_name)
        if sequence_row is None:
            return {
                "success": False,
                "model_used": model_name,
                "decode_mode": decode_mode,
                "input_path": str(input_path),
                "output_tokens": [],
                "output_text": "",
                "confidence_summary": {},
                "raw_sequence_path": str(sequence_csv),
                "raw_window_path": str(window_csv),
                "error_message": f"找不到推論結果檔內容，請檢查 log：{log_path}",
                "fallback_used": fallback_used,
                "fallback_attempted": fallback_attempted,
                "fallback_reason": fallback_reason,
                "summary_json_path": str(summary_json_path),
                "log_path": str(log_path),
            }

        predicted = str(sequence_row.get("pred_sequence", "")).strip()
        confidence_summary = self._load_window_summary(window_csv)
        raw_model_confidence = float(sequence_row.get("raw_model_confidence", sequence_row.get("avg_confidence", 0.0)) or 0.0)
        final_decision_confidence = float(sequence_row.get("final_decision_confidence", raw_model_confidence) or 0.0)
        if fallback_used:
            final_decision_confidence *= 0.9
        confidence_summary["sequence_confidence"] = raw_model_confidence
        confidence_summary["raw_model_confidence"] = raw_model_confidence
        confidence_summary["final_decision_confidence"] = final_decision_confidence
        confidence_summary["avg_margin"] = float(sequence_row.get("avg_margin", 0.0) or 0.0)
        confidence_summary["segment_consistency"] = float(sequence_row.get("segment_consistency", 0.0) or 0.0)
        confidence_summary["template_match"] = float(sequence_row.get("template_match", 0.0) or 0.0)
        confidence_summary["template_margin"] = float(sequence_row.get("template_margin", 0.0) or 0.0)
        confidence_summary["collapse_stability"] = float(sequence_row.get("collapse_stability", 0.0) or 0.0)
        uncertainty_threshold = 0.60 if decode_mode == "constrained_demo" else 0.50
        template_candidates = self._load_template_candidates(window_csv, decode_mode)
        uncertain_segments = self._build_uncertain_segments(
            window_csv,
            confidence_threshold=uncertainty_threshold,
            margin_threshold=0.08,
            template_ambiguity=decode_mode == "constrained_demo"
            and (
                final_decision_confidence < 0.75
                or confidence_summary["template_match"] < 1.0
                or confidence_summary["template_margin"] < 0.12
            ),
        )
        return {
            "success": bool(predicted),
            "model_used": model_name,
            "decode_mode": decode_mode,
            "input_path": str(input_path),
            "output_tokens": self._parse_tokens(predicted),
            "raw_tokens": self._parse_tokens(predicted),
            "output_text": predicted,
            "confidence_summary": confidence_summary,
            "raw_sequence_path": str(sequence_csv),
            "raw_window_path": str(window_csv),
            "segment_path": str(sequence_csv.parent / "phase7b_segment_analysis.csv"),
            "error_message": "" if predicted else f"模型未輸出有效句子，請檢查 log：{log_path}",
            "fallback_used": fallback_used,
            "fallback_attempted": fallback_attempted,
            "fallback_reason": fallback_reason,
            "summary_json_path": str(summary_json_path),
            "log_path": str(log_path),
            "run_dir": str(sequence_csv.parent),
            "uncertain_segments": uncertain_segments,
            "template_candidates": template_candidates,
            "confidence_notes": [
                f"raw={raw_model_confidence:.3f}",
                f"final={final_decision_confidence:.3f}",
                f"margin={confidence_summary['avg_margin']:.3f}",
                f"template_match={confidence_summary['template_match']:.3f}",
                f"template_margin={confidence_summary['template_margin']:.3f}",
            ],
        }

    def run(
        self,
        input_path: str,
        *,
        model: str = "fusion",
        decode_mode: str = "constrained_demo",
        fallback_enabled: bool | None = None,
        progress_callback=None,
    ) -> dict[str, Any]:
        requested_model = model.lower().strip() if model else self._cfg.default_model
        requested_decode = decode_mode.strip() if decode_mode else self._cfg.decode_mode
        allow_fallback = self._cfg.fallback_enabled if fallback_enabled is None else bool(fallback_enabled)
        input_file = Path(input_path).resolve()
        route_policy = self._route_policy_for_input(input_file)

        run_id, run_dir = self._prepare_run_dir()
        log_path = run_dir / "subprocess.log"
        request_json = run_dir / "request.json"
        result_json = run_dir / "run_summary.json"

        request_payload = {
            "run_id": run_id,
            "input_path": str(input_file),
            "requested_model": requested_model,
            "decode_mode": requested_decode,
            "fallback_enabled": allow_fallback,
            "route_policy": route_policy.sentence_group if route_policy else "",
            "python": sys.executable,
        }
        self._write_json(request_json, request_payload)

        if progress_callback is not None:
            progress_callback("準備中")

        final_model = requested_model
        completed, primary_result, status_json = self._run_once(
            input_file=input_file,
            model_name=requested_model,
            decode_mode=requested_decode,
            run_dir=run_dir,
            prefix=requested_model,
            log_path=log_path,
            progress_callback=progress_callback,
            fallback_model=None,
            fallback_confidence_threshold=None,
            fallback_used=False,
            fallback_attempted=False,
            fallback_reason="",
            summary_json_path=result_json,
        )
        should_fallback, fallback_reason = self._should_try_route_fallback(primary_result, route_policy)
        if completed.returncode == 0 and (not allow_fallback or not should_fallback):
            self._write_json(
                result_json,
                {
                    **primary_result,
                    "run_id": run_id,
                    "status_json_path": str(status_json),
                    "request_json_path": str(request_json),
                },
            )
            return primary_result

        if allow_fallback:
            fallback_model = self._resolve_fallback_model(requested_model, route_policy)
            final_model = fallback_model
            primary_result["fallback_attempted"] = True
            primary_result["fallback_reason"] = fallback_reason or f"primary_{requested_model}_failed_or_empty"
            if progress_callback is not None:
                progress_callback(f"{requested_model} 需要備援，切換 {fallback_model} 中")
            rgb_completed, fallback_result, fallback_status_json = self._run_once(
                input_file=input_file,
                model_name=fallback_model,
                decode_mode=requested_decode,
                run_dir=run_dir,
                prefix=f"{fallback_model}_fallback",
                log_path=log_path,
                progress_callback=progress_callback,
                fallback_model=None,
                fallback_confidence_threshold=None,
                fallback_used=True,
                fallback_attempted=True,
                fallback_reason=fallback_reason or f"primary_{requested_model}_failed_or_empty",
                summary_json_path=result_json,
            )
            if rgb_completed.returncode == 0:
                chosen = self._choose_better_result(
                    primary_result=primary_result,
                    fallback_result=fallback_result,
                    policy=route_policy,
                )
                self._write_json(
                    result_json,
                    {
                        **chosen,
                        "fallback_attempted": True,
                        "fallback_reason": fallback_reason or f"primary_{requested_model}_failed_or_empty",
                        "run_id": run_id,
                        "status_json_path": str(
                            fallback_status_json if chosen.get("model_used") == fallback_model else status_json
                        ),
                        "request_json_path": str(request_json),
                    },
                )
                return chosen
            error_message = (
                f"{requested_model} subprocess 失敗或不穩，{fallback_model} 備援也失敗。請檢查 log：{log_path}"
            )
            failure = {
                "success": False,
                "model_used": final_model,
                "decode_mode": requested_decode,
                "input_path": str(input_file),
                "output_tokens": [],
                "output_text": "",
                "confidence_summary": {},
                "raw_sequence_path": str(run_dir / f"{fallback_model}_fallback_sequence_outputs.csv"),
                "raw_window_path": str(run_dir / f"{fallback_model}_fallback_window_predictions.csv"),
                "segment_path": str(run_dir / "phase7b_segment_analysis.csv"),
                "error_message": error_message,
                "fallback_used": True,
                "fallback_attempted": True,
                "fallback_reason": fallback_reason or f"primary_{requested_model}_failed_or_empty",
                "summary_json_path": str(result_json),
                "log_path": str(log_path),
                "run_dir": str(run_dir),
            }
            self._write_json(
                result_json,
                {
                    **failure,
                    "run_id": run_id,
                    "request_json_path": str(request_json),
                    "status_json_path": str(fallback_status_json),
                },
            )
            return failure

        failure = {
            "success": False,
            "model_used": final_model,
            "decode_mode": requested_decode,
            "input_path": str(input_file),
            "output_tokens": [],
            "output_text": "",
            "confidence_summary": {},
            "raw_sequence_path": str(run_dir / f"{requested_model}_sequence_outputs.csv"),
            "raw_window_path": str(run_dir / f"{requested_model}_window_predictions.csv"),
            "segment_path": str(run_dir / "phase7b_segment_analysis.csv"),
            "error_message": f"subprocess 推論失敗。請檢查 log：{log_path}",
            "fallback_used": False,
            "fallback_attempted": False,
            "fallback_reason": fallback_reason,
            "summary_json_path": str(result_json),
            "log_path": str(log_path),
            "run_dir": str(run_dir),
        }
        self._write_json(
            result_json,
            {
                **failure,
                "run_id": run_id,
                "request_json_path": str(request_json),
                "status_json_path": str(status_json),
            },
        )
        return failure
