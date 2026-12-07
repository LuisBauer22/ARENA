"""Phase 2b pipeline: per-cutout probability + max-pool aggregation.

  [AR_1, ..., AR_N] → ARResNetEncoder (shared) → ClassificationHead (shared) → per-AR logit → max-pool over N → logit

Unlike MIL_MODEL (which aggregates instance *embeddings* before the head via
attention/mean/max), this pipeline applies the same encoder+MLP to every AR
independently and aggregates the resulting *probabilities* with max-pooling
(the bag is positive if any single AR looks positive). Since sigmoid is
monotonic, max-pooling logits is equivalent to max-pooling probabilities, so
the max-pool is done in logit space to stay compatible with BCEWithLogitsLoss.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import yaml

from models.AARP_encoder.resnet_encoder import ARResNetEncoder
from models.heads.classification_head import ClassificationHead

# Historical per_ar model_cfg key names (as of git rev 3fe6ecc, branch
# "undersampling_proper_per_ar_split") mapped onto their current equivalents, so
# a config written for an old per_ar checkpoint can be reused as-is.
_LEGACY_KEY_ALIASES = {
    "use_patch_size": "use_original_patch_dim",
    "use_positional_embedding": "use_position",
    "use_scalar_sharp_params": "sharp_params",
}

# Canonical SHARP parameter list used elsewhere in this repo's configs — substituted
# when a legacy boolean 'use_scalar_sharp_params: true' needs to become a concrete list.
_DEFAULT_SHARP_PARAMS = [
    "MEANSHR", "MEANGBH", "MEANGBZ", "MEANJZD", "MEANGBT",
    "TOTUSJH", "MEANPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP",
    "USFLUXL", "MEANGBL", "R_VALUE", "AREA",
]


def _resolve_legacy_model_cfg(model_cfg: dict, verbose: bool = True) -> dict:
    """Return a copy of model_cfg with legacy key names translated to current ones.

    Legacy keys are only applied when the current-style key is absent, so a config
    mixing old and new names never has the new name silently overridden.

    Args:
        model_cfg: model configuration dictionary (may contain legacy key names)
        verbose: if True, print each translation (default True)
    """
    resolved = dict(model_cfg)
    for legacy_key, current_key in _LEGACY_KEY_ALIASES.items():
        if legacy_key not in model_cfg or current_key in model_cfg:
            continue
        legacy_value = model_cfg[legacy_key]
        if legacy_key == "use_scalar_sharp_params" and isinstance(legacy_value, bool):
            resolved[current_key] = _DEFAULT_SHARP_PARAMS if legacy_value else None
        else:
            resolved[current_key] = legacy_value
        if verbose:
            print(f"  [legacy model_cfg] '{legacy_key}={legacy_value!r}' → '{current_key}={resolved[current_key]!r}'")
    return resolved


class AggregateProbabilityModel(nn.Module):
    """Per-AR encoder + classification MLP, aggregated across a bag via max-pooling.

    Args:
        in_channels:   image input channels (1 for hmi_m)
        model_cfg:     dictionary of model parameters (same keys as MIL_MODEL's,
                       minus the aggregation-specific ones — there is no
                       attention/transformer stage here):
            arch, pretrained, use_position, use_original_patch_dim, sharp_params,
            aux_layers, head_hidden, head_dropout, frozen_encoder
    """

    def __init__(
        self,
        in_channels: int,
        model_cfg: dict,
        classification_mode: str = "standard_binary_classification",
    ):
        super().__init__()
        self.classification_mode = classification_mode
        model_cfg = _resolve_legacy_model_cfg(model_cfg)
        self.model_cfg = model_cfg

        arch = model_cfg.get("arch", "resnet18")
        pretrained_cfg = model_cfg.get("pretrained", False)
        pretrained = True if pretrained_cfg is True else False
        use_position = model_cfg.get("use_position", False)
        use_original_patch_dim = model_cfg.get("use_original_patch_dim", False)
        use_log_patch_dim = model_cfg.get("log_patch_dim", False)
        use_fourier_embedding = model_cfg.get("use_fourier_embedding", False)
        fourier_K = model_cfg.get("fourier_K", 8)
        sharp_params = model_cfg.get("sharp_params", None)
        num_sharp_params = len(sharp_params) if sharp_params is not None else 0
        aux_layers = model_cfg.get("aux_layers", [64, 64])
        head_hidden = model_cfg.get("head_hidden", 256)
        head_dropout = model_cfg.get("head_dropout", 0.3)
        frozen_encoder = model_cfg.get("frozen_encoder", False)
        frozen_mlp = model_cfg.get("frozen_mlp", False)

        aux_dim = (2 if (use_original_patch_dim or use_log_patch_dim) else 0) + (2 if use_position else 0)
        aux_dim += num_sharp_params
        print(f"Using {num_sharp_params} SHARP parameters: {sharp_params}") if num_sharp_params > 0 else print("Not using SHARP parameters")
        print(f"Total aux_dim: {aux_dim}")

        self.encoder = ARResNetEncoder(
            in_channels=in_channels,
            arch=arch,
            pretrained=pretrained,
            aux_dim=aux_dim,
            aux_layers=aux_layers,
            use_fourier_features=use_fourier_embedding,
            fourier_K=fourier_K,
            frozen_encoder=frozen_encoder,
        )
        self.embed_dim = self.encoder.embed_dim
        print(f"Encoder output embedding dimension: {self.embed_dim}")

        self.head = ClassificationHead(
            in_dim=self.embed_dim,
            hidden_dim=head_hidden,
            dropout=head_dropout,
            mode=classification_mode,
        )

        if isinstance(pretrained_cfg, (str, Path)):
            self.load_from_checkpoint(pretrained_cfg)

        if frozen_mlp:
            for param in self.head.parameters():
                param.requires_grad = False
            print("Frozen classification-head (MLP) parameters (no gradients will be computed).")

        enc_params = sum(p.numel() for p in self.encoder.parameters())
        enc_trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        head_params = sum(p.numel() for p in self.head.parameters())
        total_params = sum(p.numel() for p in self.parameters())
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print("─" * 50)
        print(f"AggregateProbabilityModel parameter summary:")
        print(f"  Encoder:          {enc_params:>12,}  (trainable: {enc_trainable:,})")
        print(f"  Head:             {head_params:>12,}")
        print(f"  TOTAL:            {total_params:>12,}  (trainable: {total_trainable:,})")
        print("─" * 50)

    def forward(
        self,
        images: torch.Tensor,
        mask: torch.Tensor | None = None,
        aux_features: torch.Tensor | None = None,
        print_m: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            images:       (B, N, C, H, W) — batch of bags; N ARs per timestamp
            mask:         (B, N) bool     — True for real ARs, False for padding
            aux_features: (B, N, aux_dim) — per-AR scalar features; None if aux_dim == 0
            print_m: bool                 — Whether to print debug information

        Returns:
            logits: (B,) or (B, 2) — max-pooled over the per-AR logits in the bag
        """
        B, N, C, H, W = images.shape
        if print_m:
            print("AggregateProbabilityModel forward pass:")
            print(f"Forward pass: images shape {images.shape}, mask shape {mask.shape if mask is not None else None}")

        flat = images.reshape(B * N, C, H, W)
        aux_flat = aux_features.reshape(B * N, -1) if aux_features is not None else None
        emb_flat = self.encoder(flat, aux_flat)  # (B*N, D)
        logits_flat = self.head(emb_flat)  # (B*N,) or (B*N, 2)
        logits = logits_flat.reshape(B, N) if logits_flat.dim() == 1 else logits_flat.reshape(B, N, -1)

        pooled = self._masked_max(logits, mask)
        if print_m:
            print(f"Forward pass: per-AR logits shape {logits.shape}, pooled logits shape {pooled.shape}")
        return pooled

    @staticmethod
    def _masked_max(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Max-pool per-AR logits over the bag dimension, ignoring padded positions.

        Max-pooling in logit space is equivalent to max-pooling the sigmoid
        probabilities, since sigmoid is monotonic.
        """
        if mask is None:
            return logits.max(dim=1).values
        mask_use = mask if logits.dim() == 2 else mask.unsqueeze(-1).expand_as(logits)
        logits_masked = logits.masked_fill(~mask_use, float("-inf"))
        return logits_masked.max(dim=1).values

    def get_ckpt_settings(self, ckpt_path: str | Path):
        if isinstance(ckpt_path, str):
            ckpt_path = Path(ckpt_path)
        ckpt_run_dir = ckpt_path.parent.parent
        ckpt_settings_path = ckpt_run_dir / "train_settings.yaml"
        with open(ckpt_settings_path, "r") as f:
            ckpt_settings = yaml.safe_load(f)
        return ckpt_settings

    # Pipelines whose checkpoints use the same 'encoder.'/'head.' state_dict prefixes
    # as this model (PerARFlarePipeline: encoder → head, same as here), so their
    # checkpoints can be loaded in full (encoder + classification MLP).
    _FULL_LOAD_COMPATIBLE_PIPELINES = {"aggregate_probability", "per_ar"}

    # Model config keys that are allowed to differ between checkpoint and current config
    # without raising an error. Keys in this set are either harmless to mismatch or
    # explicitly intended to be overridden at test time.
    _ALLOWED_CONFIG_MISMATCHES = {
        "pretrained",       # whether to load from pretrained (already done by load_from_checkpoint)
        "frozen_encoder",   # can be changed at test time
        "frozen_mlp",       # can be changed at test time
    }

    @staticmethod
    def _check_model_cfg_compat(current: dict, saved: dict, checkpoint_pipeline: str | None = None) -> list[str]:
        """Compare current and saved model_cfg, returning a list of mismatches.

        Args:
            current: current model config (already legacy-resolved)
            saved: saved model config from checkpoint (may contain legacy keys)
            checkpoint_pipeline: pipeline that created the checkpoint (for context)

        Returns:
            list of mismatch strings (empty list if compatible)
        """
        # Resolve legacy keys in saved config so comparison is fair
        saved = _resolve_legacy_model_cfg(saved, verbose=False)

        mismatches = []
        all_keys = set(current) | set(saved)
        all_keys -= AggregateProbabilityModel._ALLOWED_CONFIG_MISMATCHES

        for k in sorted(all_keys):
            v_cur = current.get(k)
            v_sav = saved.get(k)
            if v_cur == v_sav:
                continue
            # Both present but different — recurse into nested dicts
            if isinstance(v_cur, dict) and isinstance(v_sav, dict):
                nested_mismatches = AggregateProbabilityModel._check_model_cfg_compat(v_cur, v_sav)
                mismatches.extend([f"  {k}.{m}" for m in nested_mismatches])
                continue
            # One side is missing/falsy and the other is falsy → treat as equal
            if not v_cur and not v_sav:
                continue
            mismatches.append(f"  {k}: current={v_cur!r}  vs  checkpoint={v_sav!r}")

        return mismatches

    def load_from_checkpoint(self, ckpt_path: str | Path):
        """Load weights from a checkpoint, auto-detecting whether it is a full
        checkpoint (encoder + head — from this pipeline or from Phase 1 per_ar,
        which shares the same encoder/head layout) or an encoder-only checkpoint
        (e.g. from a pipeline with a different head, such as mil).

        Compares model_cfg from checkpoint to current config and warns on mismatches
        (except for allowed keys like frozen_encoder, frozen_mlp, pretrained).
        """
        checkpoint_cfg = self.get_ckpt_settings(ckpt_path)
        cpkt_pipeline = checkpoint_cfg.get("pipeline", None)
        cpkt_model_cfg = checkpoint_cfg.get("model", {})
        is_full = cpkt_pipeline in self._FULL_LOAD_COMPATIBLE_PIPELINES

        # Check config compatibility
        if cpkt_model_cfg:
            mismatches = self._check_model_cfg_compat(self.model_cfg, cpkt_model_cfg, checkpoint_pipeline=cpkt_pipeline)
            if mismatches:
                print(f"  [checkpoint] WARNING: model_cfg mismatches between current and checkpoint:", flush=True)
                for m in mismatches:
                    print(f"    {m}", flush=True)
                print(f"  [checkpoint] If these are intentional, you may ignore this warning.", flush=True)
            else:
                print(f"  [checkpoint] model_cfg matches checkpoint — OK", flush=True)
        else:
            print(f"  [checkpoint] No model_cfg stored in checkpoint — skipping config check", flush=True)

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state", checkpoint)

        if is_full:
            print(f"  [checkpoint] Detected full checkpoint (pipeline='{cpkt_pipeline}') — loading encoder + head")
            missing, unexpected = self.load_state_dict(state, strict=False)
            if missing:
                print(f"  [full load] missing keys: {missing}")
            if unexpected:
                print(f"  [full load] unexpected keys: {unexpected}")
            print(f"  Loaded full model weights from {ckpt_path}")
        else:
            print(f"  [checkpoint] Detected encoder-only checkpoint — loading encoder weights only")
            encoder_state = {
                k.removeprefix("encoder."): v
                for k, v in state.items()
                if k.startswith("encoder.")
            }
            if not encoder_state:
                encoder_state = state
            missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
            if missing:
                print(f"  [encoder load] missing keys: {missing}")
            if unexpected:
                print(f"  [encoder load] unexpected keys: {unexpected}")
            print(f"  Loaded encoder weights from {ckpt_path}")
