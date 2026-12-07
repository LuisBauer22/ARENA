import argparse
import copy
import subprocess
from functools import partial
from itertools import product
from training.train import start_training_pipeline
import yaml
import wandb
from dataloader.paths import REPO_ROOT


def get_git_info() -> dict:
    """Return current git commit hash and whether the working tree is dirty."""
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
        dirty = (
            subprocess.call(
                ["git", "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL
            )
            != 0
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}


def get_sweep_configs(sweep_config_path: str) -> list[dict]:
    """reads in a config YAML file for a sweep, generates all combinations of the specified training hyperparameters, and returns a list of config dicts for each combination."""
    with open(sweep_config_path) as f:
        sweep_cfg = yaml.safe_load(f)

    training_lists = sweep_cfg.get("training", {})

    # Build all combinations from whatever training keys are defined in the YAML.
    keys = list(training_lists)
    value_grid = [training_lists[key] for key in keys]
    training_configs = [
        {"training": dict(zip(keys, values))} for values in product(*value_grid)
    ]
    total_configs = []
    for training_config in training_configs:
        # print(f"Generated training config: {training_config}")
        total_config = sweep_cfg.copy()
        total_config["training"] = training_config["training"]
        total_configs.append(total_config)
    return total_configs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sweep-config",
        default=str(REPO_ROOT / "config/flare_per_ar/flare_per_ar_sweep_config.yaml"),
    )
    parser.add_argument(
        "--encoder_ckpt",
        default=None,
        help="Phase 1 checkpoint to warm-start MIL encoder",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Number of agents to run. If None, runs all generated configs",
    )
    return parser.parse_args()


def train_wrapper(sweep_config_path=None, encoder_ckpt=None):
    """Wrapper function for wandb.agent to read config and run training."""
    # wandb.agent does NOT call wandb.init() — the agent function must do it.
    wandb.init()

    with open(sweep_config_path) as f:
        config = yaml.safe_load(f)
    config = copy.deepcopy(config)

    # wandb.config holds the swept parameters; merge them into the training section.
    # Depending on the wandb version, dotted parameter names ("training.lr") are
    # exposed either as a nested dict/Config object under "training", or as flat
    # top-level keys "training.lr", "training.epochs", etc.  We collect from both.
    wc = dict(wandb.config)
    print(f"[sweep] wandb.config keys: {list(wc.keys())}", flush=True)

    training_overrides = {}

    # Nested format: {"training": {"lr": ..., "epochs": ...}}
    nested = wc.get("training", {})
    if hasattr(nested, "items"):
        training_overrides.update({k: v for k, v in nested.items()})

    # Flat dotted format: {"training.lr": ..., "training.epochs": ...}
    for key, value in wc.items():
        if isinstance(key, str) and key.startswith("training."):
            training_overrides[key[len("training.") :]] = value

    print(f"[sweep] training overrides to apply: {training_overrides}", flush=True)
    config["training"].update(training_overrides)

    # Give each run its own subdirectory under checkpoint_root_dir.
    # get_local_checkpoint_dir() in train.py builds:
    #   checkpoint_root_dir / pipeline / image_mode / backbone / run_name
    logs = config.setdefault("logs", {})
    checkpoint_root_dir = logs.get("checkpoint_root_dir", "checkpoints")
    logs["checkpoint_root_dir"] = checkpoint_root_dir
    logs["run_name"] = wandb.run.name  # unique name assigned by W&B for this run
    print(
        f"[sweep] run directory: {checkpoint_root_dir}/**/{wandb.run.name}", flush=True
    )

    try:
        start_training_pipeline(config, encoder_ckpt)
    except Exception as e:
        print(f"Error during training: {e}")
        wandb.log({"error": str(e)})
        raise


def main():
    args = parse_args()
    print(f"Running sweep with config: {args.sweep_config}")

    git_info = get_git_info()
    print(f"Git commit: {git_info['git_commit']}")
    if git_info["git_dirty"]:
        print(
            "WARNING: working tree has uncommitted changes. "
            "Code may differ from what is recorded in git. "
            "Commit your changes before starting a sweep for full reproducibility."
        )

    with open(args.sweep_config) as f:
        base_cfg = yaml.safe_load(f)

    base_cfg.setdefault("meta", {}).update(git_info)

    # Generate all configs to count them
    sweep_configs = get_sweep_configs(args.sweep_config)
    num_configs = len(sweep_configs)
    print(f"Generated {num_configs} sweep configurations")

    training_lists = base_cfg.get("training", {})

    # Build a minimal wandb sweep config — only method + parameters.
    # Passing the full base config pollutes the sweep definition with unrecognised keys.
    wandb_sweep_cfg = {"method": "grid", "parameters": {}}
    for key, values in training_lists.items():
        wandb_sweep_cfg["parameters"][f"training.{key}"] = {"values": values}

    # Put the sweep name into the sweep config itself. The python `wandb.sweep`
    # function does not accept a `name=` keyword in some versions — set it
    # inside the config to reliably name the sweep.
    wandb_sweep_cfg["name"] = base_cfg.get("logs", {}).get(
        "sweep_name", "flare_prediction_sweep"
    )

    # Create the sweep on W&B
    print("Creating W&B sweep...")
    sweep_id = wandb.sweep(
        wandb_sweep_cfg,
        project="single_ar_flare_prediction",
    )
    print(f"Sweep created with ID: {sweep_id}")
    print(f"View sweep at: https://wandb.ai/sweep/{sweep_id}")

    # Run agents to execute the sweep
    count = args.count if args.count is not None else num_configs
    print(f"\nStarting {count} sweep agents...")

    agent_fn = partial(
        train_wrapper,
        sweep_config_path=args.sweep_config,
        encoder_ckpt=args.encoder_ckpt,
    )

    wandb.agent(sweep_id, function=agent_fn, count=count)

    print("\nSweep completed!")


if __name__ == "__main__":
    main()
