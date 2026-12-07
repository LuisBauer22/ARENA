"""Phase 2 pipeline: whole-disk flare prediction via MIL aggregation.

  [AR_1, ..., AR_N] → ARResNetEncoder (shared) → ABMIL → ClassificationHead → logit

The encoder is applied independently to each AR in the bag; ABMIL pools
the resulting embeddings into a single bag-level vector fed to the head.
Encoder weights can be initialized from a Phase 1 checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
#from typing import Sequence
import yaml


from models.AARP_encoder.resnet_encoder import ARResNetEncoder
from models.MIL_aggregation.attention_mil import (
    AbmilAttention,
    TransformerBlock
)
from models.heads.classification_head import ClassificationHead



class MIL_MODEL(nn.Module):
    """Whole-disk flare/CME prediction pipeline (MIL).

    Args:
        in_channels:   image input channels (1 for hmi_m)
        model_cfg:     dictionary of model parameters:
            arch:          ResNet variant
            pretrained:    load ImageNet weights for the encoder
            use_position:  whether to append normalized (x,y) disk coordinates to the encoder output
            use_original_patch_dim: whether to append (height, width) of each AR patch to the encoder output
            sharp_params:   list of SHARP summary parameters to append to the encoder output
            aux_layers:     hidden layer sizes for processing auxiliary scalar features (positional embedding, patch size, SHARP parameters); set to [] to use a single linear layer
            aggregation_method: "attention" (default) for ABMIL, or "mean" or "max" for simple permutation-invariant pooling (no attention weights output)
            attn_dim:      attention projection dimension in ABMIL
            gated_attn:    use gated attention (recommended)
            head_hidden:   hidden dim of the ClassificationHead MLP
            head_dropout:  dropout rate in the head
        use_time_delta: (training.use_time_delta) the instance axis holds N ARs at t followed by N
            (t-2h)->t delta ARs; the delta embeddings go through an extra Linear(D, D) before aggregation
        """

    def __init__(
        self,
        in_channels: int,
        model_cfg: dict,
        classification_mode: str = "standard_binary_classification",
        print_m: bool = False,
        use_time_delta: bool = False,
    ):  
        super().__init__()
        self.classification_mode = classification_mode
        self.use_time_delta = use_time_delta
        self.model_cfg = model_cfg

        arch = model_cfg.get("arch", "resnet18")
        pretrained_cfg = model_cfg.get("pretrained", False)
        # True → ImageNet (handled by ARResNetEncoder); str/Path → loaded below after construction
        pretrained = True if pretrained_cfg is True else False
        use_position = model_cfg.get("use_position", False)
        use_original_patch_dim = model_cfg.get("use_original_patch_dim", False)
        use_log_patch_dim = model_cfg.get("log_patch_dim", False)
        use_fourier_embedding = model_cfg.get("use_fourier_embedding", False)
        fourier_K = model_cfg.get("fourier_K", 8)
        sharp_params = model_cfg.get("sharp_params", None)
        num_sharp_params = len(sharp_params) if sharp_params is not None else 0
        aux_layers = model_cfg.get("aux_layers", [64, 64])
        self.aggregation_method = model_cfg.get("aggregation_method")
        attn_dim = model_cfg.get("attn_dim", 128)
        gated_attn = model_cfg.get("gated_attn", True)
        head_hidden = model_cfg.get("head_hidden", 256)
        head_dropout = model_cfg.get("head_dropout", 0.3)
        frozen_encoder = model_cfg.get("frozen_encoder", False)

        aux_dim = (2 if (use_original_patch_dim or use_log_patch_dim) else 0) + (2 if (use_position ) else 0)
        #use_original_patch_dim and use_log_patch_dim are mutually exclusive; if both are true,there will be an error
        print("Using sharp position on disk" if use_position else "Not using position on disk")
        print("Using patch size") if use_original_patch_dim else print("Not using patch size")
        print("Using log patch size") if use_log_patch_dim else print("Not using log patch size")
        print("Using sharp position") if use_position else print("Not using sharp position")
        aux_dim += num_sharp_params
        print(f"Using {num_sharp_params} SHARP parameters: {sharp_params}") if num_sharp_params > 0 else print("Not using SHARP parameters")
        print(f"Total aux_dim: {aux_dim}")

        if use_fourier_embedding: # x_center, y_center, x_size, y_size
            print(
                f"Using Fourier position embedding on all the given scalar auxiliary features, with {aux_dim} total scalars expanded to {aux_dim* fourier_K} Fourier features"
                f"with K={fourier_K} frequency bands"
            )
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
        #This returns the embedding vector (ResNet-18 ->D=512 (+ aux params) if there are)

        self.embed_dim = self.encoder.embed_dim
        print(f"Encoder output embedding dimension: {self.embed_dim}")
        transformer_cfg = model_cfg.get("self_attention", None)
        if self.use_time_delta:
            self.delta_proj = nn.Linear(self.embed_dim, self.embed_dim)
            print("Using time deltas: delta ARs get an extra Linear(D, D) after the encoder")
        if transformer_cfg is not None:
            self.transformer_embed_dim = self.embed_dim
            self.transformer_block = TransformerBlock(
                embed_dim=self.embed_dim,
                num_heads=transformer_cfg["num_self_attention_heads"],
                num_layers=transformer_cfg["num_attention_layers"],
                mlp_ratio=transformer_cfg["mlp_ratio"],
                dropout=transformer_cfg.get("dropout"),
                #mode =model_cfg.get("aggregation_method"),
            )

            print(f"Using {transformer_cfg['num_attention_layers']} encoder layers with {transformer_cfg['num_self_attention_heads']} heads each before aggregation")
        else:
            self.transformer_block = None
            print("Not using self-attention before aggregation")
        if self.aggregation_method == "abmil_attention":
            self.aggregator = AbmilAttention(
                embed_dim=self.embed_dim,
                attn_dim=attn_dim,
                gated=gated_attn,
            )
            print("Using ABMIL attention for MIL aggregation")
    
        elif self.aggregation_method == "mean":
            self.aggregator = self._masked_mean
            print("Using masked mean pooling for MIL aggregation")
        elif self.aggregation_method == "max":
            self.aggregator = self._masked_max
            print("Using masked max pooling for MIL aggregation")
        elif self.aggregation_method == "CLS" and transformer_cfg is not None and transformer_cfg["num_self_attention_heads"] > 0:
            self.aggregator = self._masked_cls
            # small random init — same as ViT; learned like any other parameter from here on
            self.cls_token = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
            print("Using masked CLS pooling for MIL aggregation")
        elif self.aggregation_method == "CLS" and (transformer_cfg is None or transformer_cfg["num_self_attention_heads"] == 0):
            raise ValueError("CLS aggregation method requires self-attention with num_self_attention_heads > 0 to produce a CLS token embedding")
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        self.head = ClassificationHead(
            in_dim=self.embed_dim,
            hidden_dim=head_hidden,
            dropout=head_dropout,
            mode=classification_mode,
        )

        if isinstance(pretrained_cfg, (str, Path)):
            self.load_from_checkpoint(pretrained_cfg)
        
        
        enc_params = sum(p.numel() for p in self.encoder.parameters())
        enc_trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        agg_params = sum(p.numel() for p in self.aggregator.parameters()) if hasattr(self.aggregator, "parameters") else 0
        transformer_params = sum(p.numel() for p in self.transformer_block.parameters()) if self.transformer_block is not None else 0
        head_params = sum(p.numel() for p in self.head.parameters())
        total_params = sum(p.numel() for p in self.parameters())
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print("─" * 50)
        print(f"MIL_MODEL parameter summary:")
        print(f"  Encoder:          {enc_params:>12,}  (trainable: {enc_trainable:,})")
        if self.transformer_block is not None:
            print(f"  Transformer:      {transformer_params:>12,}")
        if self.use_time_delta:
            print(f"  Delta projection: {sum(p.numel() for p in self.delta_proj.parameters()):>12,}")
        print(f"  Aggregator:       {agg_params:>12,}")
        print(f"  Head:             {head_params:>12,}")
        print(f"  TOTAL:            {total_params:>12,}  (trainable: {total_trainable:,})")
        print("─" * 50)

    

    def _project_deltas(self, emb: torch.Tensor) -> torch.Tensor:
        """Apply delta_proj to the second half of the instance axis (the (t-2h)->t deltas)."""
        if not self.use_time_delta:
            return emb
        half = emb.shape[1] // 2
        return torch.cat([emb[:, :half], self.delta_proj(emb[:, half:])], dim=1)

    def forward(
        self,
        images: torch.Tensor,
        mask: torch.Tensor | None = None,
        aux_features: torch.Tensor | None = None,
        print_m: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            images:       (B, N, C, H, W) — batch of bags; N ARs per timestamp
                          (use_time_delta: N = 2*N_max, ARs at t then their t-2h deltas)
            mask:         (B, N) bool     — True for real ARs, False for padding
            aux_features: (B, N, aux_dim) — per-AR scalar features; None if aux_dim == 0
            print_m: bool                 — Whether to print debug information

        Returns:
            logits:  (B,)
        """
        B, N, C, H, W = images.shape
        if print_m:
            print("MIL forward pass:")
            print(f"Forward pass: images shape {images.shape}, mask shape {mask.shape if mask is not None else None}")
            print(f" Mask values (if mask is not None): {mask if mask is not None else None}")
            print("Shape = (B, N_instances, C, H, W)")
        # Encode all ARs in parallel by merging batch and instance dims
        flat = images.reshape(B * N, C, H, W)
        aux_flat = aux_features.reshape(B * N, -1) if aux_features is not None else None
        emb_flat = self.encoder(flat, aux_flat)  # (B*N, D)
        emb = emb_flat.reshape(B, N, -1)  # (B, N, D)
        emb = self._project_deltas(emb)

        #MHA layers before aggregation, if specified in config
        if self.transformer_block is not None:
            if self.aggregation_method == "CLS":
                emb = torch.cat([self.cls_token.expand(B, -1, -1), emb], dim=1)  # (B, N+1, D)
                if mask is not None:
                    cls_mask = torch.ones(emb.size(0), 1, dtype=torch.bool, device=emb.device).to(mask.device)  # (B, 1)
                    mask = torch.cat([cls_mask, mask], dim=1)     # (B, N+1)
            emb = self.transformer_block(emb, mask)
            
        z, _attn_weights = self.aggregator(emb, mask, 
        #print_m=print_m
        )  # (B, D)
        if print_m:
            print(f"Forward pass: emb shape {emb.shape} (restored batch & instance dims)")
            print(f"Forward pass: flat shape {flat.shape} (flattened batch & instance dims  )")
            print(f"Forward pass: emb_flat shape {emb_flat.shape} (encoded features for each AR)")    
            print(f"Forward pass: z shape {z.shape} (aggregated bag-level embedding), weights shape {_attn_weights.shape if _attn_weights is not None else None}")
        return self.head(z) # , attn_weights if _attn_weights is not None else None

    def forward_with_attention(
        self,
        images: torch.Tensor,
        mask: torch.Tensor | None = None,
        aux_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Same as forward(), but also returns everything needed for interpretability:
          - ABMIL attention weights (if aggregation_method == "abmil_attention")
          - raw (pre-softmax, scaled) Q·K^T scores for every self-attention layer/head
            (if model_cfg["self_attention"] is set)

        Note the index convention for self-attention maps: if aggregation_method == "CLS",
        a CLS token is prepended, so token index 0 is the CLS token and index i+1
        corresponds to AR i in the (masked) bag; otherwise index i corresponds directly
        to AR i.

        Returns:
            logits: (B,) or (B, 2)
            info: dict with keys
                "abmil_weights": (B, N) or None
                "self_attn_qk": list[num_layers] of (B, num_heads, N', N') or None
                "mask": (B, N') bool — mask actually used for aggregation (includes CLS slot if present)
        """
        B, N, C, H, W = images.shape
        flat = images.reshape(B * N, C, H, W)
        aux_flat = aux_features.reshape(B * N, -1) if aux_features is not None else None
        emb_flat = self.encoder(flat, aux_flat)
        emb = emb_flat.reshape(B, N, -1)
        emb = self._project_deltas(emb)

        agg_mask = mask
        self_attn_qk = None
        if self.transformer_block is not None:
            if self.aggregation_method == "CLS":
                emb = torch.cat([self.cls_token.expand(B, -1, -1), emb], dim=1)  # (B, N+1, D)
                if agg_mask is not None:
                    cls_mask = torch.ones(emb.size(0), 1, dtype=torch.bool, device=emb.device).to(agg_mask.device)
                    agg_mask = torch.cat([cls_mask, agg_mask], dim=1)
            emb, self_attn_qk = self.transformer_block.forward_with_attention(emb, agg_mask)
            # self_attn_qk: list[num_layers] of (B, num_heads, N', N') — one entry per
            # encoder layer inside the single TransformerBlock

        z, raw_weights = self.aggregator(emb, agg_mask)
        abmil_weights = torch.nan_to_num(raw_weights, nan=0.0) if self.aggregation_method == "abmil_attention" else None

        info = {
            "abmil_weights": abmil_weights,
            "self_attn_qk": self_attn_qk,
            "mask": agg_mask,
        }
        return self.head(z), info

    @staticmethod
    def _masked_mean(emb: torch.Tensor, mask: torch.Tensor | None, print_m: bool = False):
        """Mean pooling over the N instance embeddings, ignoring padded positions.
        Args:
            emb:  (B, N, D) instance embeddings
            mask: (B, N) bool — True for real instances, False for padding
                (None means all instances are real)

        Returns:        
            mean: (B, D) mean embedding for each bag
            None: placeholder for compatibility
            """
        #check if there are 3 ARs in the bag and print the first 3 embeddings for debugging
        #shape of emb is (B, N, D)
        if print_m and emb.shape[1] >= 3:
            print("Using masked mean aggregation, emb shape:", emb.shape)
            print("1st batch, 1st bag: 1st 3 AR embeddings:") 
            print(emb[0, 0, :3])
            print(emb[0, 1, :3])
            print(emb[0, 2, :3])
        if mask is None:
            return emb.mean(dim=1), None
        # emb: (B, N, D)  mask: (B, N) bool
        mask_f = mask.float().unsqueeze(-1)          # (B, N, 1)
        summed = (emb * mask_f).sum(dim=1)           # (B, D)
        counts = mask_f.sum(dim=1).clamp(min=1)      # (B, 1)
        mean = summed / counts                        # (B, D)
        if print_m:
            print(f"1st three entries of summed: {mean[0, :3]}")
        return mean, None

    @staticmethod
    def _masked_max(emb: torch.Tensor, mask: torch.Tensor | None, print_m: bool = False):
        if mask is None:
            return emb.max(dim=1).values, None
        # fill padded positions with -inf so they can't win the max
        mask_f = mask.unsqueeze(-1).expand_as(emb)   # (B, N, D)
        emb_masked = emb.masked_fill(~mask_f, float("-inf"))
        return emb_masked.max(dim=1).values, None

    @staticmethod
    def _masked_cls(emb_seq: torch.Tensor, print_m: bool = False):
        """Use the first instance embedding as the bag-level representation, ignoring padded positions.
        Args: emb_seq: (B, N, D) — sequence of instance embeddings
        Returns: (B, D) — bag-level representation
        """
        return emb_seq[:, 0], None

    @staticmethod
    def _check_model_cfg_compat(current: dict, saved: dict, path: str = "model_cfg") -> None:
        """Raise ValueError if current and saved model_cfg have meaningful differences.

        A missing key on one side is OK when the other side holds a falsy value
        (None, False, 0, empty list/dict/string).  Real mismatches raise.
        """
        all_keys = set(current) | set(saved)
        ignore_keys: set[str] = {"pretrained", "frozen_encoder"}  # these can differ without breaking compatibility
        all_keys -= ignore_keys
        diffs = []
        for k in sorted(all_keys):
            v_cur = current.get(k)
            v_sav = saved.get(k)
            if v_cur == v_sav:
                continue
            # Both present but different — recurse into nested dicts
            if isinstance(v_cur, dict) and isinstance(v_sav, dict):
                MIL_MODEL._check_model_cfg_compat(v_cur, v_sav, path=f"{path}.{k}")
                continue
            # One side is missing/falsy and the other is falsy → treat as equal
            if not v_cur and not v_sav:
                continue
            diffs.append(f"  {path}.{k}: current={v_cur!r}  vs  checkpoint={v_sav!r}")
        if diffs:
            raise ValueError(
                "model_cfg mismatch between current config and checkpoint:\n"
                + "\n".join(diffs)
                + "\nFix the config or load a different checkpoint."
            )


    def get_ckpt_settings(self, ckpt_path: str | Path):
        #get train-settings
        if isinstance(ckpt_path, str):
            ckpt_path = Path(ckpt_path)
        ckpt_run_ckpt_dir = ckpt_path.parent
        ckpt_run_dir = ckpt_run_ckpt_dir.parent
        ckpt_settings_path = ckpt_run_dir / "train_settings.yaml"

        with open(ckpt_settings_path, "r") as f:
            ckpt_settings = yaml.safe_load(f)
        return ckpt_settings


    def load_from_checkpoint(self, ckpt_path: str | Path):
        """Load weights from a checkpoint, auto-detecting whether it is a full
        MIL checkpoint (encoder + aggregator + head) or an encoder-only checkpoint.

        Detection: if the saved state dict contains keys starting with 'head.'
        or 'aggregator.', it is treated as a full MIL checkpoint and all model
        parameters are loaded.  Otherwise only the encoder weights are loaded.

        If the checkpoint stores a model_cfg, it is compared against the current
        model_cfg and a ValueError is raised on any meaningful discrepancy.
        """
        
    
    
        checkpoint_cfg = self.get_ckpt_settings(ckpt_path)
        checkpoint_model_cfg = checkpoint_cfg.get("model", None)
        cpkt_pipeline = checkpoint_cfg.get("pipeline", None)

        is_full_mil = True if cpkt_pipeline == "mil" else False
        if is_full_mil:
            print(f"  [checkpoint] Detected full MIL checkpoint")
            print(f"  [checkpoint] Comparing model_cfg …")
            self._check_model_cfg_compat(self.model_cfg, checkpoint_model_cfg) #this throws an error if there is a mismatch
            print(f"  [checkpoint] model_cfg matches — OK")

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state", checkpoint)

        # is_full_mil = any(
        #     k.startswith("head.") or k.startswith("aggregator.") or k.startswith("transformer_blocks.")
        #     for k in state.keys()
        # )

        if is_full_mil:
            print(f"  [checkpoint] Detected full MIL checkpoint — loading encoder + aggregator + head")
            #checkpoint_cfg = ckpt.get("model_cfg")
            #TO-DO: get settings from yaml
            # if checkpoint_cfg is not None:
            #     print(f"  [checkpoint] Comparing model_cfg …")
            #     self._check_model_cfg_compat(self.model_cfg, checkpoint_cfg)
            #     print(f"  [checkpoint] model_cfg matches — OK")
            # else:
            #     print(f"  [checkpoint] No model_cfg stored in checkpoint — skipping config check")
            missing, unexpected = self.load_state_dict(state, strict=False)
            if missing:
                print(f"  [full load] missing keys: {missing}")
            if unexpected:
                print(f"  [full load] unexpected keys: {unexpected}")
            print(f"  Loaded full MIL model weights from {ckpt_path}")
        else:
            print(f"  [checkpoint] Detected encoder-only checkpoint — loading encoder weights only")
            encoder_state = {
                k.removeprefix("encoder."): v
                for k, v in state.items()
                if k.startswith("encoder.")
            }
            if not encoder_state:
                # Phase-1 checkpoint saved the encoder directly (no 'encoder.' prefix)
                encoder_state = state
            missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
            if missing:
                print(f"  [encoder load] missing keys: {missing}")
            if unexpected:
                print(f"  [encoder load] unexpected keys: {unexpected}")
            print(f"  Loaded encoder weights from {ckpt_path}")

    def load_encoder_from_checkpoint(self, ckpt_path: str | Path):
        """Kept for backwards-compatibility. Prefer load_from_checkpoint."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state", ckpt)
        encoder_state = {
            k.removeprefix("encoder."): v
            for k, v in state.items()
            if k.startswith("encoder.")
        }
        missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
        if missing:
            print(f"  [encoder load] missing keys: {missing}")
        if unexpected:
            print(f"  [encoder load] unexpected keys: {unexpected}")
        print(f"  Loaded encoder weights from {ckpt_path}")



