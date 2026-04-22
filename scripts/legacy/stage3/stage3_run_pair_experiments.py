"""Launch pair-specific convergence experiments s3_016 through s3_019.

All inherit s3_011 hyperparameters exactly; only aug-manifest differs.
s3_016: LEARN/WORK pair aug
s3_017: WANT/GO pair aug
s3_018: STUDY/WORK pair aug
s3_019: combined all-pair aug
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")
TRAIN_SCRIPT = str(ROOT / "train_core9_stage3.py")

# Common s3_011 args (without aug-manifest and primary-change/reason)
COMMON_ARGS = [
    "--base-run", "stage2_run_s2_004",
    "--model-family", "bigru_attnpool",
    "--hidden-dim", "128",
    "--dropout", "0.1",
    "--head-type", "arcface",
    "--margin", "0.3",
    "--scale", "30.0",
    "--loss-family", "focal",
    "--focal-gamma", "2.0",
    "--class-weighting", "on",
    "--learning-rate", "0.0005",
    "--weight-decay", "0.0001",
    "--batch-size", "8",
    "--max-epochs", "60",
    "--min-epochs", "20",
    "--patience", "20",
    "--folds", "3",
    "--seed", "42",
    "--max-retrain-epochs", "9",
    "--sampler-mode", "class_balanced",
    "--class-weight-mode", "standard",
    "--aug-classes", "LEARN,WORK,WANT,STUDY,SCHOOL,FAMILY,GO",
]

EXPERIMENTS = [
    {
        "run_id": "s3_016",
        "manifest": str(REPORTS / "stage3_pair_aug_manifest_learn_work.csv"),
        "primary_change": "pair_aug_learn_work",
        "reason": "pair-specific_LEARN_WORK_aug_from_s3_011",
    },
    {
        "run_id": "s3_017",
        "manifest": str(REPORTS / "stage3_pair_aug_manifest_want_go.csv"),
        "primary_change": "pair_aug_want_go",
        "reason": "pair-specific_WANT_GO_aug_from_s3_011",
    },
    {
        "run_id": "s3_018",
        "manifest": str(REPORTS / "stage3_pair_aug_manifest_study_work.csv"),
        "primary_change": "pair_aug_study_work",
        "reason": "pair-specific_STUDY_WORK_aug_from_s3_011",
    },
    {
        "run_id": "s3_019",
        "manifest": str(REPORTS / "stage3_pair_aug_manifest_combined.csv"),
        "primary_change": "pair_aug_combined_all_pairs",
        "reason": "combined_pair-specific_aug_all_3_pairs_from_s3_011",
    },
]


def run_experiment(exp: dict) -> int:
    cmd = [
        PYTHON, "-u", TRAIN_SCRIPT,
        "--run-id", exp["run_id"],
        "--aug-manifest", exp["manifest"],
        "--primary-change", exp["primary_change"],
        "--reason", exp["reason"],
    ] + COMMON_ARGS

    print(f"\n{'='*60}")
    print(f"Starting {exp['run_id']}: {exp['primary_change']}")
    print(f"Manifest: {exp['manifest']}")
    print(f"{'='*60}", flush=True)

    result = subprocess.run(cmd, cwd=str(ROOT), env=None)
    print(f"\n{exp['run_id']} exit code: {result.returncode}")
    return result.returncode


def main():
    results = {}
    for exp in EXPERIMENTS:
        rc = run_experiment(exp)
        results[exp["run_id"]] = rc
        if rc != 0:
            print(f"\nWARNING: {exp['run_id']} failed with exit code {rc}")
            print("Continuing to next experiment...")

    print(f"\n{'='*60}")
    print("All experiments complete:")
    for rid, rc in results.items():
        status = "OK" if rc == 0 else f"FAILED (rc={rc})"
        print(f"  {rid}: {status}")
    print(f"{'='*60}")

    failed = [k for k, v in results.items() if v != 0]
    if failed:
        print(f"\nFailed experiments: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
