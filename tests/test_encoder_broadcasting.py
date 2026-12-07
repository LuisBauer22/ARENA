"""Unit test: MIL encoder broadcasting consistency.

Verifies that encoding images individually (B, C, H, W) gives identical
embeddings to the MIL flatten→encode→unflatten path (B*N, C, H, W).

Usage:
    uv run python tests/test_encoder_broadcasting.py
    uv run python tests/test_encoder_broadcasting.py --ckpt <path> --config <path>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataloader.flare_ar_dataset import FlareARDataset
from dataloader.transforms import no_norm_resize_transform
from training.mil_model import MIL_MODEL
from models.AARP_encoder.resnet_encoder import ARResNetEncoder
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).parent.parent

DEFAULT_CONFIG = REPO_ROOT / "config/flare_per_ar/flare_per_ar_tiny_dataset_local.yaml"
DEFAULT_CKPT = (
    REPO_ROOT
    / "experiments/single_AR_Flare_prediction/fixed_size_images/resnet18"
    / "test_flare_per_ar_local/checkpoints/model_best_step_002.pt"
)

N_BATCHES = 3
BATCH_SIZE = 8


def _collate_aux(batch):
    """Custom collate that stacks aux_vec tensors alongside images."""
    images, labels, metas = zip(*batch)
    images = torch.stack(images)
    labels = torch.stack(labels)
    aux = None
    if "aux_vec" in metas[0]:
        aux = torch.stack([m["aux_vec"] for m in metas])
    return images, labels, aux


def load_batches(cfg: dict, model_cfg: dict, batch_size: int, n_batches: int) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    data_cfg = cfg["data"]
    image_format = data_cfg.get("image_format")
    transform = no_norm_resize_transform(image_format) if isinstance(image_format, int) else None

    ds = FlareARDataset(
        index_dir=data_cfg["index_dir"],
        aarp_base=data_cfg["aarp_base"],
        date_range=data_cfg.get("date_range", ["2010-01-01", "2024-12-31"]),
        split=data_cfg.get("train_date_range"),
        channels=data_cfg.get("channels"),
        transform=transform,
        mode="train",
        skip_missing=False,
        split_per_ar=data_cfg.get("split_per_ar", False),
        channel_normalization=data_cfg.get("channel_normalization"),
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise"),
        sharp_params=model_cfg.get("sharp_params"),
        use_original_patch_dim=model_cfg.get("use_original_patch_dim", False),
        use_position=model_cfg.get("use_position", False),
        undersample_negatives=False,
    )

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_aux,
        drop_last=True,
    )

    batches = []
    for i, (images, _labels, aux) in enumerate(loader):
        if i >= n_batches:
            break
        batches.append((images, aux))

    assert len(batches) == n_batches, (
        f"Need {n_batches} full batches of {batch_size} but only got {len(batches)}. "
        "Tiny dataset may be too small — check skip_missing or reduce n_batches/batch_size."
    )
    return batches


def build_standalone_encoder(ckpt_path: Path, model_cfg: dict, in_channels: int) -> ARResNetEncoder:
    """Load ARResNetEncoder weights extracted from a PerARFlarePipeline checkpoint."""
    use_position = model_cfg.get("use_position", False)
    use_original_patch_dim = model_cfg.get("use_original_patch_dim", False)
    aux_dim = (2 if use_original_patch_dim else 0) + (2 if use_position else 0)
    num_sharp = len(model_cfg["sharp_params"]) if model_cfg.get("sharp_params") else 0
    aux_dim += num_sharp

    encoder = ARResNetEncoder(
        in_channels=in_channels,
        arch=model_cfg.get("arch", "resnet18"),
        pretrained=False,
        aux_dim=aux_dim,
        aux_layers=model_cfg.get("aux_layers", [32, 32]),
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    encoder_state = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
    missing, unexpected = encoder.load_state_dict(encoder_state, strict=True)
    assert not missing, f"Missing keys when loading encoder: {missing}"
    assert not unexpected, f"Unexpected keys when loading encoder: {unexpected}"
    return encoder


def build_mil_model(ckpt_path: Path, model_cfg: dict, in_channels: int) -> MIL_MODEL:
    """Load MIL_MODEL and initialize its encoder from a Phase-1 checkpoint."""
    model = MIL_MODEL(in_channels=in_channels, model_cfg=model_cfg)
    model.load_encoder_from_checkpoint(ckpt_path)
    return model


_OLD_KEY_MAP = {
    # Older config keys → current canonical keys
    "use_positional_embedding": "use_position",
    "use_patch_size": "use_original_patch_dim",
}


def _model_cfg_from_checkpoint(ckpt_path: Path, fallback_cfg: dict) -> dict:
    """Load model config from the train_settings.yaml saved alongside the checkpoint.

    Falls back to the passed config if the settings file is absent.
    This ensures the model architecture exactly matches what was saved in the checkpoint,
    even if the config file has since been updated.

    Also normalises legacy key names to their current equivalents.
    """
    settings_path = ckpt_path.parent.parent / "train_settings.yaml"
    if settings_path.exists():
        print(f"Loading model config from saved settings: {settings_path}")
        with open(settings_path) as f:
            saved = yaml.safe_load(f)
        model_cfg = dict(saved.get("model", fallback_cfg["model"]))
        for old, new in _OLD_KEY_MAP.items():
            if old in model_cfg and new not in model_cfg:
                model_cfg[new] = model_cfg.pop(old)
        return model_cfg
    print("No train_settings.yaml found alongside checkpoint — using passed config for model.")
    return dict(fallback_cfg["model"])


def test_encoder_broadcasting(ckpt_path: Path, config_path: Path, batch_size: int, n_batches: int):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    model_cfg = _model_cfg_from_checkpoint(ckpt_path, cfg)
    channels = cfg["data"].get("channels", ["hmi_m"])
    in_channels = len(channels)

    print(f"\nLoading {n_batches} batches of {batch_size} from tiny dataset...")
    batches = load_batches(cfg, model_cfg, batch_size, n_batches)

    # ── 1. Standalone encoder ──────────────────────────────────────────────
    print("\nBuilding standalone ARResNetEncoder from checkpoint...")
    standalone = build_standalone_encoder(ckpt_path, model_cfg, in_channels)
    standalone.eval()

    direct_embeddings = []
    with torch.no_grad():
        for images, aux in batches:
            emb = standalone(images, aux)  # (8, D) for each batch
            direct_embeddings.append(emb)
    direct = torch.cat(direct_embeddings, dim=0)  # (24, D) for 3 batches of (8, D)

    # ── 2. MIL encoder (flatten → encode → unflatten) ─────────────────────
    print("\nBuilding MIL_MODEL from same checkpoint...")
    mil = build_mil_model(ckpt_path, model_cfg, in_channels)
    mil.eval()

    all_images = torch.stack([b[0] for b in batches])   # (3, 8, C, H, W)
    all_aux    = (
        torch.stack([b[1] for b in batches])             # (3, 8, aux_dim)
        if batches[0][1] is not None else None
    )

    B, N, C, H, W = all_images.shape
    flat_images = all_images.reshape(B * N, C, H, W)    # (24, C, H, W)
    flat_aux    = all_aux.reshape(B * N, -1) if all_aux is not None else None # (24, aux_dim)

    with torch.no_grad():
        mil_flat_emb = mil.encoder(flat_images, flat_aux)  # (24, D)

    # ── 3. Compare ────────────────────────────────────────────────────────
    print(f"\nDirect embeddings shape:  {direct.shape}")
    print(f"MIL flat emb shape:       {mil_flat_emb.shape}")

    max_diff = (direct - mil_flat_emb).abs().max().item()
    mean_diff = (direct - mil_flat_emb).abs().mean().item()
    print(f"Max absolute difference:  {max_diff:.2e}")
    print(f"Mean absolute difference: {mean_diff:.2e}")

    assert torch.allclose(direct, mil_flat_emb, atol=1e-5), (
        f"Encoder outputs diverge between standalone and MIL flatten path!\n"
        f"  max |diff| = {max_diff:.2e}  (threshold: 1e-5)"
    )

    print("\nPASS: standalone and MIL encoder outputs are identical.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test encoder broadcasting consistency.")
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size to use for testing." )
    p.add_argument("--n_batches", type=int, default=N_BATCHES, help="Number of batches to test (total samples = batch_size * n_batches).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    assert args.ckpt.exists(), f"Checkpoint not found: {args.ckpt}"
    assert args.config.exists(), f"Config not found: {args.config}"

    test_encoder_broadcasting(args.ckpt, args.config, args.batch_size, args.n_batches)
