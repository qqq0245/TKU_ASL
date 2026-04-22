"""Profile loader for deploy / debug inference profiles.

Reads the JSON profile files from the project configs/ directory and
provides the inference parameters and display settings to the rest of
the application.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_PROJECT_ROOT: Path | None = None


def set_project_root(root: Path) -> None:
    global _PROJECT_ROOT
    _PROJECT_ROOT = root


def get_project_root() -> Path:
    if _PROJECT_ROOT is not None:
        return _PROJECT_ROOT
    # Fallback: walk up from this file to find the project root
    candidate = Path(__file__).resolve().parent.parent.parent.parent
    if (candidate / "configs").is_dir():
        return candidate
    return candidate


def discover_profiles() -> list[dict[str, str]]:
    """Return a list of available profile dicts with id, name, path."""
    configs_dir = get_project_root() / "configs"
    profiles: list[dict[str, str]] = []
    if not configs_dir.is_dir():
        return profiles
    for p in sorted(configs_dir.glob("s3_011_*_profile.json")):
        profile_id = p.stem.replace("_profile", "")
        display_name = profile_id.replace("s3_011_", "").capitalize()
        profiles.append({
            "id": profile_id,
            "name": f"{display_name} 模式",
            "path": str(p),
        })
    return profiles


def load_profile(profile_path: str) -> dict[str, Any]:
    """Load a profile JSON file and return its contents."""
    path = Path(profile_path)
    if not path.is_file():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_default_profile_path() -> str:
    """Return path to the deploy profile (default for end users)."""
    return str(get_project_root() / "configs" / "s3_011_deploy_profile.json")


def get_debug_profile_path() -> str:
    """Return path to the debug profile (for developers)."""
    return str(get_project_root() / "configs" / "s3_011_debug_profile.json")


def get_inference_params(profile: dict[str, Any]) -> dict[str, Any]:
    """Extract inference parameters from a loaded profile."""
    inf = profile.get("inference", {})
    return {
        "threshold": float(inf.get("threshold", 0.25)),
        "stability_ratio_min": float(inf.get("stability_ratio_min", 0.35)),
        "false_trigger_ratio_max": float(inf.get("false_trigger_ratio_max", 0.60)),
        "decision_mode": str(inf.get("decision_mode", "accepted_majority")),
        "min_live_frames": int(inf.get("min_live_frames", 8)),
        "rolling_stride": int(inf.get("rolling_stride", 4)),
        "majority_window_min": int(inf.get("majority_window_min", 3)),
    }


def get_display_params(profile: dict[str, Any]) -> dict[str, Any]:
    """Extract display settings from a loaded profile."""
    disp = profile.get("display", {})
    return {
        "show_confidence": bool(disp.get("show_confidence", False)),
        "show_top_k": disp.get("show_top_k", False),
        "show_stability_ratio": bool(disp.get("show_stability_ratio", False)),
        "show_rolling_votes": bool(disp.get("show_rolling_votes", False)),
        "label_display_mode": str(disp.get("label_display_mode", "final_only")),
        "min_display_confidence": float(disp.get("min_display_confidence", 0.30)),
        "suppress_low_confidence_output": bool(disp.get("suppress_low_confidence_output", False)),
    }


def get_model_params(profile: dict[str, Any]) -> dict[str, Any]:
    """Extract model parameters from a loaded profile."""
    model = profile.get("model", {})
    return {
        "run_reference": str(model.get("run_reference", "stage3_run_s3_011")),
        "checkpoint": str(model.get("checkpoint", "")),
        "model_family": str(model.get("model_family", "bigru_attnpool")),
        "hidden_dim": int(model.get("hidden_dim", 128)),
        "dropout": float(model.get("dropout", 0.1)),
        "head_type": str(model.get("head_type", "arcface")),
        "num_classes": int(model.get("num_classes", 9)),
    }
