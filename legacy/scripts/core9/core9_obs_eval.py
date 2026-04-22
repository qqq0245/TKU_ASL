from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference.core9_video_inference import run_obs_eval, run_obs_eval_with_secondary_switch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run core9 equivalent live webcam evaluation from videos")
    parser.add_argument("--run-reference", required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--secondary-run-reference")
    parser.add_argument("--switch-label", default="WORK")
    parser.add_argument("--switch-min-stability", type=float, default=0.40)
    parser.add_argument("--switch-max-false-trigger", type=float, default=0.60)
    parser.add_argument("--tertiary-run-reference")
    parser.add_argument("--tertiary-current-label")
    parser.add_argument("--tertiary-source-label")
    parser.add_argument("--tertiary-target-label")
    parser.add_argument("--tertiary-switch-min-stability", type=float, default=0.0)
    parser.add_argument("--tertiary-switch-max-false-trigger", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--stability-ratio-min", type=float, default=0.50)
    parser.add_argument("--false-trigger-ratio-max", type=float, default=0.50)
    parser.add_argument("--decision-mode", choices=["accepted_majority", "weighted_vote_all", "last_step", "full_clip"], default="accepted_majority")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.secondary_run_reference:
        result = run_obs_eval_with_secondary_switch(
            args.run_reference,
            args.secondary_run_reference,
            device_name=args.device,
            threshold=args.threshold,
            stability_ratio_min=args.stability_ratio_min,
            false_trigger_ratio_max=args.false_trigger_ratio_max,
            decision_mode=args.decision_mode,
            switch_label=args.switch_label,
            switch_stability_min=args.switch_min_stability,
            switch_false_trigger_max=args.switch_max_false_trigger,
            tertiary_run_label=args.tertiary_run_reference,
            tertiary_current_label=args.tertiary_current_label,
            tertiary_source_label=args.tertiary_source_label,
            tertiary_target_label=args.tertiary_target_label,
            tertiary_switch_stability_min=args.tertiary_switch_min_stability,
            tertiary_switch_false_trigger_max=args.tertiary_switch_max_false_trigger,
        )
    else:
        result = run_obs_eval(
            args.run_reference,
            device_name=args.device,
            threshold=args.threshold,
            stability_ratio_min=args.stability_ratio_min,
            false_trigger_ratio_max=args.false_trigger_ratio_max,
            decision_mode=args.decision_mode,
        )
    print(result["manifest_path"])
    print(result["results_path"])
    print(result["summary_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
