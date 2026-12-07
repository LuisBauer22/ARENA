"""Submit an HTCondor job that runs a standalone test-set evaluation for an existing run.

Wraps `training.train.test_evaluation` (the `uv run test_evaluation --run_dir <run_dir>`
entry point, which finds the best checkpoint under run_dir/checkpoints itself) in an
HTCondor submission, built exactly the way train_pipeline_condor.py's create_submission_file
builds training submission files: the .sub file and its err$(Cluster).err/out$(Cluster).out/
$(Cluster).log all land directly in run_dir, alongside checkpoints/, train_metrics.csv, etc.,
instead of the shared evaluation/logs/ directory that test_eval.sub/test_eval.sh dump into.

Usage:
    uv run python evaluation/submit_test_eval.py --run_dir <path/to/run_dir>
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

from training.train_pipeline_condor import create_submission_file

# Fallback condor settings, used only for keys missing from the run's train_settings.yaml.
# Mirrors evaluation/test_eval.sub, which was hand-tuned for this evaluation workload.
DEFAULT_CONDOR_SETTINGS = {
    "num_cpus": 65,
    "memory_cpus": 400000,
    "num_gpus": 1,
    "request_disk": "6G",
}


def build_condor_settings(cfg: dict, run_dir: Path) -> dict:
    """Start from the run's own condor settings (so bid/exclude_nodes/etc. carry over),
    fill in defaults for anything missing, then point the job at test_evaluation."""
    condor_settings = {**DEFAULT_CONDOR_SETTINGS, **cfg.get("condor", {})}
    condor_settings["executable"] = os.path.join(os.path.dirname(sys.executable), "test_evaluation")
    condor_settings["arguments"] = f"--run_dir {run_dir}"
    return condor_settings


def submit_test_eval(run_dir: Path):
    run_dir = run_dir.resolve()
    cfg_path = run_dir / "train_settings.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No train_settings.yaml found in run_dir={run_dir}")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    condor_settings = build_condor_settings(cfg, run_dir)
    submission_filename = "test_eval_submission.sub"
    # test_evaluation's CLI only accepts --run_dir, so don't append --cluster_id.
    create_submission_file(
        str(run_dir), condor_settings, submission_filename, append_cluster_id_arg=False
    )
    submission_path = run_dir / submission_filename

    if "bid" in condor_settings:
        os.system(f"condor_submit_bid {condor_settings['bid']} {submission_path}")
    else:
        os.system(f"condor_submit {submission_path}")

    print(f"Submitted test-set evaluation job for run_dir={run_dir}", flush=True)
    print(f"Submission file: {submission_path}", flush=True)
    print(f"Logs will be written directly to: {run_dir}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run_dir", required=True,
        help="Run directory containing train_settings.yaml and checkpoints/ "
             "(the same directory you'd pass to `uv run test_evaluation --run_dir ...`).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    submit_test_eval(Path(args.run_dir))
