import os
import sys
from pathlib import Path
from os.path import join, isfile
import yaml
import argparse
import wandb
import socket

from training.train import (
    start_training_pipeline,
    resume_training_pipeline,
    get_local_run_dir,
    # train_stages,
)


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_CONFIG_PATH = os.path.join(
    PROJECT_ROOT, "config", "flare_per_ar_tiny_dataset.yaml"
)  # change this for real runs
DEFAULT_CONFIG_PATH = os.path.join(
    PROJECT_ROOT, "config", "flare_per_ar.yaml"
)  # change this for real runs
# from dingo.gw.training import (
#     prepare_training_new,
#     prepare_training_resume,
#     train_stages,
# )


""" What this script does:
    1. check arguments: if --start_submission is set, prepare submission file and submit first job.
    2. If --start_submission is not set, check if checkpoint exists. If not, start new training run, otherwise resume.
    3. After training stages are complete, check if training is complete. If not, prepare submission file for next job and submit.
    4. If training is complete, execute optional exit command and exit.
"""


def create_submission_file(
    run_dir: str, condor_settings: dict,
    filename: str = "submission_file.sub",
    append_cluster_id_arg: bool = True,
    log_basename: str | None = None,
):
    """
    Creates submission file and writes it to filename.

    Parameters
    ----------
    run_dir: str
        Path to training directory
    condor_settings: dict
        Condor settings
    filename: str
        Filename of submission file
    append_cluster_id_arg: bool
        Whether to append " --cluster_id $(Cluster)" to the arguments line.
        train_condor's CLI expects this flag; other entry points (e.g. test_evaluation)
        don't accept it, so callers targeting those should pass False.
    log_basename: str | None
        If given, err/out/log files are named "{log_basename}$(Cluster).{err,out,log}"
        instead of the default "err$(Cluster).err" / "out$(Cluster).out" / "$(Cluster).log",
        so multiple job kinds (e.g. training vs. standalone test evaluation) sharing a
        run_dir don't clobber each other's logs.
    """
    lines = []
    # Forward the environment selectively: wandb and the Python toolchain need HOME,
    # PATH, PYTHONPATH, and the wandb API key. We intentionally do NOT inherit
    # CUDA_VISIBLE_DEVICES from the submit host (login nodes typically set it to
    # block GPU access); we let HTCondor assign it on the compute node instead.
    lines.append("getenv = HOME, PATH, PYTHONPATH, WANDB_API_KEY, USER, LOGNAME, TERM, BZ_DATA_ROOT, BZ_EXPERIMENTS_ROOT, BZ_MOUNT_PREFIX\n")
    # Prevent ANSI escape codes from wandb/tqdm making info.out unreadable as text.
    lines.append('environment = "TERM=dumb WANDB_CONSOLE=wrap"\n')
    lines.append(f"executable = {condor_settings['executable']}\n")
    lines.append(f"request_cpus = {condor_settings['num_cpus']}\n")
    lines.append(f"request_memory = {condor_settings['memory_cpus']}\n")
    lines.append(f"request_gpus = {condor_settings['num_gpus']}\n")
    requirements: list[str] = []
    if "memory_gpus" in condor_settings:
        requirements.append(f"TARGET.CUDAGlobalMemoryMb > {condor_settings['memory_gpus']}")
    for node in condor_settings.get("exclude_nodes", []):
        requirements.append(f'Machine != "{node}"')
    # B200 GPUs are excluded by default (unsupported/unstable for this pipeline).
    # Matched both by name and by compute capability (Blackwell/B200 = 10.0), since
    # CUDADeviceName strings can vary across condor node configs.
    requirements.append('TARGET.CUDADeviceName isnt "NVIDIA B200"')
    requirements.append("TARGET.CUDACapability isnt 10.0")
    if requirements:
        lines.append(f"requirements = {' && '.join(requirements)}\n")
    if "request_disk" in condor_settings:
        lines.append(f"request_disk = {condor_settings['request_disk']}\n")

    # if "environment" in condor_settings:
    #     lines.append(f"environment = {condor_settings['environment']}\n")
    # Append $(Cluster) so the Python script receives the HTCondor job id at runtime.
    args = condor_settings["arguments"]
    if append_cluster_id_arg:
        args += " --cluster_id $(Cluster)"
    lines.append(f'arguments = "{args}"\n')
    if log_basename is None:
        err_name, out_name, log_name = "err$(Cluster).err", "out$(Cluster).out", "$(Cluster).log"
    else:
        err_name = f"{log_basename}$(Cluster).err"
        out_name = f"{log_basename}$(Cluster).out"
        log_name = f"{log_basename}$(Cluster).log"
    lines.append(f"error = {join(run_dir, err_name)}\n")
    lines.append(f"output = {join(run_dir, out_name)}\n")
    lines.append(f"log = {join(run_dir, log_name)}\n")
    lines.append("queue")

    with open(join(run_dir, filename), "w") as f:
        for line in lines:
            f.write(line)


def submit_test_evaluation_job(run_dir: str | Path, cfg: dict | None = None):
    """Submit a single HTCondor job that only runs standalone test-set evaluation
    (`training.train.test_evaluation`) for an existing run — no resubmission loop,
    since evaluation is a one-shot forward pass rather than a resumable training run.

    Uses the `condor` section of `<run_dir>/train_settings.yaml` (or *cfg*, if given)
    for resource requests. Logs go to `<run_dir>/test_eval$(Cluster).{out,err,log}`,
    distinct from training's `out$(Cluster).out`/`err$(Cluster).err`/`$(Cluster).log`,
    so a test-evaluation job submitted against a run_dir that's still training (or was
    already trained) doesn't clobber those files.
    """
    run_dir = Path(run_dir)
    settings_path = run_dir / "train_settings.yaml"
    if cfg is None:
        with open(settings_path) as f:
            cfg = yaml.safe_load(f)

    condor_settings = dict(cfg.get("condor") or {})
    if not condor_settings:
        raise ValueError(f"No `condor` section found in {settings_path} — cannot submit test-evaluation job.")

    condor_settings["arguments"] = f"--run_dir {run_dir}"
    condor_settings["executable"] = join(os.path.dirname(sys.executable), "test_evaluation")

    submission_file = "test_eval_submission_file.sub"
    create_submission_file(
        run_dir, condor_settings, submission_file,
        append_cluster_id_arg=True, log_basename="test_eval",
    )

    if "bid" in condor_settings:
        bid = condor_settings["bid"]
        os.system(f"condor_submit_bid {bid} {join(str(run_dir), submission_file)}")
    else:
        os.system(f"condor_submit {join(str(run_dir), submission_file)}")

    print(f"Submitted test-evaluation HTCondor job (submission file: {join(str(run_dir), submission_file)})", flush=True)


def copyfile(src, dst, print_m=False):
    os.system("cp -p %s %s" % (src, dst))
    if print_m:
        print(f"Copied {src} \n to {dst}", flush=True)


def copy_logfiles(log_dir, epoch, name="info", suffixes=(".err", ".log", ".out")):
    for suffix in suffixes:
        src = join(log_dir, name + suffix)
        dest = join(log_dir, name + "_{:03d}".format(epoch) + suffix)
        try:
            copyfile(src, dest)
        except:
            print("Could not copy " + src)


def get_condor_cluster_id() -> str | None:
    """Read ClusterId from the HTCondor job ClassAd file set by $_CONDOR_JOB_AD."""
    import re

    job_ad_path = os.environ.get("_CONDOR_JOB_AD")
    if not job_ad_path or not os.path.isfile(job_ad_path):
        return None
    with open(job_ad_path) as f:
        for line in f:
            m = re.match(r"ClusterId\s*=\s*(\d+)", line)
            if m:
                return m.group(1)
    return None


def should_use_wandb(cfg: dict) -> bool:
    wandb_cfg = cfg.get("wandb", {})
    return wandb_cfg.get("save_checkpoints_wandb", False) or wandb_cfg.get(
        "track_batch_metrics_wandb", False
    )


def init_wandb_condor(cfg: dict, run_dir: str, resume: bool = False):
    """Initialize W&B for a condor run.

    On first call (resume=False or no saved id) a fresh run id is generated and
    written to train_settings.yaml so that subsequent condor jobs can resume it.
    On resume (resume=True and an id already in the settings) the existing run
    is continued with resume='must'.
    """
    wandb_cfg = cfg.get("wandb", {})
    existing_id = wandb_cfg.get("id")

    if existing_id and resume:
        wandb_id = existing_id
        resume_mode = "must"
        print(f"Resuming existing W&B run id={wandb_id}", flush=True)
    else:
        if resume:
            print(
                "WARNING: resume=True but no wandb id found in train_settings.yaml — "
                "starting a fresh W&B run. Check that the first job saved its id correctly.",
                flush=True,
            )
        wandb_id = wandb.util.generate_id()
        resume_mode = "never"
        # Persist the new id so the next condor job can resume.
        settings_path = os.path.join(run_dir, "train_settings.yaml")
        with open(settings_path) as f:
            settings = yaml.safe_load(f)
        settings.setdefault("wandb", {})["id"] = wandb_id
        with open(settings_path, "w") as f:
            yaml.dump(settings, f, default_flow_style=False, sort_keys=False)
        cfg.setdefault("wandb", {})["id"] = wandb_id
        print(f"Generated and saved wandb run id: {wandb_id}", flush=True)

    try:
        wandb.login()
        project = (
            "Single_AR_Flare_prediction" if cfg.get("pipeline") == "per_ar" else None
        )
        group = (
            "fixed_size_images"
            if cfg.get("data", {}).get("image_format") is not None
            else "original_size_images"
        )
        run = wandb.init(
            project=project,
            id=wandb_id,
            resume=resume_mode,
            dir=run_dir,
            mode="online",
            group=group,
            config=cfg,
            name=cfg.get("logs", {}).get("run_name"),
        )
        print(
            f"W&B initialized online (id={wandb_id}, resume={resume_mode})", flush=True
        )
    except Exception as e:
        print(f"W&B login failed: {e}\nFalling back to offline mode.", flush=True)
        run = wandb.init(
            project="Single_AR_Flare_prediction",
            id=wandb_id,
            resume=resume_mode,
            mode="offline",
            config=cfg,
            dir=run_dir,
        )
    return run

def update_cluster_id(cluster_id: str | None, run_dir: str):
    """ updates the cluster_id if there is no pre-existing one,
        then saves it to the train_settings.yaml in the run_dir for record-keeping and later reference inside the job (e.g. for W&B logging)
        """
    if cluster_id is None:
        cluster_id = get_condor_cluster_id()
    if cluster_id:
        print(f"HTCondor ClusterId: {cluster_id}", flush=True)
        # optionally persist it:
        with open(join(run_dir, "train_settings.yaml"), "r") as f:
            train_settings = yaml.safe_load(f)
            cluster_ids = train_settings["condor"].get("cluster_id") or []
            if cluster_id not in cluster_ids:
                cluster_ids.append(cluster_id)
            train_settings["condor"]["cluster_id"] = cluster_ids

        with open(join(run_dir, "train_settings.yaml"), "w") as f:
            yaml.dump(train_settings, f, default_flow_style=False, sort_keys=False)
            print(f"Saved ClusterIds {cluster_ids} to train_settings.yaml", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="Path to training config yaml file",
    )
    parser.add_argument("--checkpoint", default="model_latest.pt")
    parser.add_argument(
        "--start_submission",
        action="store_true",
        help="Whether to create a submission file?",
    )
    parser.add_argument(
        "--cluster_id",
        type=str,
        default=None,
        help="HTCondor cluster ID, passed automatically via $(Cluster) in the submission file.",
    )
    parser.add_argument(
        "--exit_command",
        type=str,
        default="",
        help="Optional command to execute after completion of training.",
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help=("Optional specific run directory to use instead of deriving from config. "
              "Useful for resuming or submitting jobs for an existing run."),
    )
    # parser.add_argument("--encoder_ckpt", default=None,
    #                     help="Phase 1 checkpoint to warm-start MIL encoder")

    # parser.add_argument(
    #     "--run_dir", type=str, help="Specific"
    # )
    args = parser.parse_args()

    # Allow relative config paths to be resolved from either CWD or repo root.
    if not os.path.isabs(args.config):
        config_from_cwd = os.path.abspath(args.config)
        if isfile(config_from_cwd):
            args.config = config_from_cwd
        else:
            args.config = os.path.join(PROJECT_ROOT, args.config)

    return args


### simply call this function in interactive mode/inside job on cluster without --start_submission to start training
def train_condor():

    args = parse_args()

    condor_arguments = ""
    #in the 2nd call this is not even needed usually, still quick
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"Loading config from {args.config}", flush=True)

    run_dir = args.run_dir
    if run_dir is None:
        run_dir = get_local_run_dir(
            cfg, print_m=True
        )  # automaticallly gets run_dir based on config settings
    else:
        print(f"Using provided run_dir: {run_dir}", flush=True)
    run_dir = Path(run_dir)

    print(f"Running on node: {socket.gethostname()}", flush=True)
    if not isfile(join(run_dir, "train_settings.yaml")):
        copyfile(
            args.config, join(run_dir, "train_settings.yaml"), print_m=True
        )  # copy given settings file into run_dir for record-keeping
        # this copied file is later actually used for training
    else:
        print("train_settings.yaml already exists in run_dir")
        print(
            f"Using the existing train_settings.yaml for training, not the one provided as argument: {args.config}"
        )
        print("Overriding all the other files (logs)")

    cluster_id = args.cluster_id

    run_started = False

    if not args.start_submission:
        #
        # TRAIN
        #
        wandb_run = None
        checkpoint_dir = join(run_dir, "checkpoints")
        latest_ckpt_file = None
        if args.checkpoint == "model_latest.pt" and os.path.isdir(checkpoint_dir):
            # ckpt_files = [f for f in os.listdir(checkpoint_dir)]
            # for f in ckpt_files:
            #     print(f"Available checkpoint file: {f}")
            available_ckpt_files = [
                f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")
            ]
            # ex.: model_latest_epoch_001.pt
            latest_ckpt_file = sorted(f for f in available_ckpt_files if "model_latest" in f)
        checkpoint_path = (
            checkpoint_dir + "/" + latest_ckpt_file[-1]
            if latest_ckpt_file
            else join(checkpoint_dir, args.checkpoint)
        )
        print("Looking for checkpoint file:")
        print(f"{checkpoint_path}", flush=True)
        try:
            if not isfile(checkpoint_path):
                if args.checkpoint != "model_latest.pt":
                    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
                print("Beginning new training run.", flush=True)
                with open(join(run_dir, "train_settings.yaml"), "r") as f:
                    train_settings = yaml.safe_load(f)
                if should_use_wandb(train_settings):
                    wandb_settings = train_settings.get("wandb", {})
                    wandb_run = init_wandb_condor(train_settings, run_dir, resume=False)
                    print("=== JOB SEGMENT START (captured by W&B from this line) ===", flush=True)
                else:
                    print("W&B logging is disabled in the config, not initializing W&B.")
                    wandb_run = None
                        
               
                print(f"Config: {args.config}", flush=True)
                print(f"Run dir: {run_dir}", flush=True)
                print(f"Cluster ID: {cluster_id}", flush=True)
                print("Mode: NEW training run (no checkpoint found)", flush=True)
                print("==========================================================", flush=True)
                update_cluster_id(cluster_id, run_dir)
                complete = start_training_pipeline(
                    train_settings, run_dir, wandb_run=wandb_run
                )
                run_started =True 
            else:
                print("Found existing checkpoint", flush=True)
                print(checkpoint_path, flush=True)
                print("Resuming training run.", flush=True)
                with open(os.path.join(run_dir, "train_settings.yaml"), "r") as f:
                    train_settings = yaml.safe_load(f)
                if should_use_wandb(train_settings):
                    wandb_run = init_wandb_condor(train_settings, run_dir, resume=True)
                    print("=== JOB SEGMENT START (captured by W&B from this line) ===", flush=True)
                    print(f"Config: {args.config}", flush=True)
                    print(f"Run dir: {run_dir}", flush=True)
                    print(f"Cluster ID: {cluster_id}", flush=True)
                    print(f"Mode: RESUME from checkpoint: {checkpoint_path}", flush=True)
                    print("==========================================================", flush=True)
                update_cluster_id(cluster_id, run_dir) #should be included in wandb
                complete = resume_training_pipeline(
                    train_settings, encoder_ckpt=checkpoint_path, run_dir=run_dir, wandb_run=wandb_run
                )
                run_started = True
        finally:
            if wandb_run is not None:
                wandb.finish()

        #
        # PREPARE NEXT SUBMISSION
        #

        if complete:
            print(
                f"Training complete, job will not be resubmitted. Executing exit command: {args.exit_command}.",
                flush=True,
            )
            if args.exit_command:
                os.system(args.exit_command)
            sys.exit()

    else:
        #
        # PREPARE FIRST/NEXT SUBMISSION
        #
        # print("Checkpoint already exists")

        # condor_arguments = f"--train_dir {run_dir}"
        if args.checkpoint != "model_latest.pt":
            condor_arguments += f" --checkpoint {args.checkpoint}"

        if isfile(join(run_dir, "train_settings.yaml")):
            with open(join(run_dir, "train_settings.yaml"), "r") as f:
                cfg = yaml.safe_load(f)
        else:
            cfg = {}

    if args.exit_command:
        condor_arguments += f" --exit_command '{args.exit_command}'"
    if run_started:
        condor_arguments += f" --config {join(run_dir, 'train_settings.yaml')}"
    else:
        condor_arguments += f" --config {args.config}" 
    condor_arguments += f" --run_dir {run_dir}" # this is so that changes in the new
    # this is so that the 1st config file->run_dir is also passed inside the 2nd call (inside conder_job)
    # so that, if a job has to wait, one makes changes to original config, that could change the run dir
    # that's why we save the dir here as an argument
    submission_file = "submission_file.sub"
    # print(f"cfg: {cfg}", flush=True)
    condor_settings = cfg.get("condor")
    if condor_settings is None:
        with open(join(run_dir, "train_settings.yaml"), "r") as f:
            condor_settings = yaml.safe_load(f)["condor"]

    condor_settings["arguments"] = condor_arguments
    condor_settings["executable"] = join(
        os.path.dirname(sys.executable), "train_condor"
    )
    create_submission_file(run_dir, condor_settings, submission_file)

    #
    # SUBMIT NEXT CONDOR JOB
    #

    if "bid" in condor_settings:
        # This is a specific setting for the MPI-IS cluster.
        bid = condor_settings["bid"]
        os.system(f"condor_submit_bid {bid} {join(run_dir, submission_file)}")
    else:
        os.system(f"condor_submit {join(run_dir, submission_file)}")


if __name__ == "__main__":
    train_condor()
