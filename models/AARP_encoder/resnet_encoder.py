"""ResNet-based encoder for individual AARP cutouts.

Wraps torchvision ResNet-18 or ResNet-50 with:
  - configurable number of input channels (default 1 for hmi_m)
  - final FC layer removed → outputs the avgpool embedding
  - optional auxiliary input appended to the embedding via a small MLP
    (plain scalars) or Fourier feature embedding (use_fourier_features=True)

Output dimension:
  ResNet-18 → 512  (+ aux_emb_output_dim if aux provided)
  ResNet-50 → 2048 (+ aux_emb_output_dim if aux provided)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from collections.abc import Sequence
from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights
from models.custom_torchvision_resnet import resnet9
from pathlib import Path


class FourierFeatureEmbedding(nn.Module):
    """Fourier feature encoding + MLP for normalized scalar inputs.

    Each of the n_scalars inputs is expanded to 2*K features using NeRF-style
    log-spaced frequencies:
        [sin(π·2^0·x), cos(π·2^0·x), ..., sin(π·2^(K-1)·x), cos(π·2^(K-1)·x)]

    All n_scalars*2K features are concatenated and passed through an MLP.
    Inputs should be pre-normalized to roughly [-1, 1].
    """

    def __init__(
        self,
        n_scalars: int,
        K: int = 8,
        mlp_hidden: Sequence[int] = (64, 64),
        out_dim: int = 64,
    ):
        super().__init__()
        self.n_scalars = n_scalars
        self.K = K
        # Fixed (log-spaced) frequencies — not learned
        freqs = torch.pi * (2.0 ** torch.arange(K, dtype=torch.float32))  # (K,)
        self.register_buffer("freqs", freqs)

        fourier_dim = n_scalars * 2 * K
        dims = [fourier_dim, *mlp_hidden, out_dim]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.mlp = nn.Sequential(*layers)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_scalars)
        x_f = x.unsqueeze(-1) * self.freqs  # (B, n_scalars, K)
        feats = torch.cat([x_f.sin(), x_f.cos()], dim=-1)  # (B, n_scalars, 2K)
        return self.mlp(feats.flatten(1))  # (B, out_dim)


class ARResNetEncoder(nn.Module):
    """Encodes a single AR cutout to a fixed-dim embedding.

    Args:
        in_channels:         number of input image channels (1 for hmi_m only)
        arch:                'resnet18' or 'resnet50'
        pretrained:          load ImageNet weights (only useful when in_channels == 3)
        aux_dim:             number of auxiliary scalar features fed alongside the image
                             (0 to disable; 3 for Fourier position, more for SHARP params)
        freeze_bn:           freeze BatchNorm running stats (useful for small batches)
        aux_layers:          hidden layer sizes for the auxiliary MLP;
                             for Fourier mode the last element also determines out_dim
        use_fourier_features: when True, expand aux scalars with Fourier encoding
                              before the MLP (recommended for position/area inputs)
        fourier_K:           number of frequency bands per scalar (→ 2K features each)
    """

    _EMBED_DIM = {"resnet18": 512, "resnet50": 2048, "resnet9": 512}  # output dim of backbone before aux embedding

    def __init__(
        self,
        in_channels: int = 1,
        arch: str | None = "resnet18",
        pretrained: bool = False,
        aux_dim: int = 0,
        freeze_bn: bool = False,
        aux_layers: Sequence[int] = (64, 64),
        use_fourier_features: bool = False,
        fourier_K: int = 8,
        frozen_encoder: bool = False,
    ):
        # Determine aux embedding output dim before super().__init__
        if aux_dim > 0:
            aux_emb_output_dim = 64 #before 64, now 32 for checkpoint
        else:
            aux_emb_output_dim = 0
        self.aux_emb_output_dim = aux_emb_output_dim
        super().__init__()
        self.frozen_encoder = frozen_encoder

        self.in_channels = in_channels
        self.aux_dim = aux_dim
        self.use_fourier_features = use_fourier_features
        self.backbone = None

        if arch is None:
            # MLP-only mode: no image backbone, aux MLP output is the full embedding
            if aux_dim == 0:
                raise ValueError(
                    "arch=None (MLP-only mode) requires aux_dim > 0. "
                    "Set sharp_params in the config."
                )
        else:
            if arch not in self._EMBED_DIM:
                raise ValueError(f"arch must be 'resnet18', 'resnet50', 'resnet9', or None, got '{arch}'")
            self.embed_dim = self._EMBED_DIM[arch] + self.aux_emb_output_dim
        print(f" embed_dim inside ResNet is {self.embed_dim}")

        if aux_dim > 0:
            if any(layer <= 0 for layer in aux_layers):
                raise ValueError("all aux_layers entries must be positive integers")

            if use_fourier_features:
                out_dim = int(aux_layers[-1]) if aux_layers else 64
                hidden = list(aux_layers[:-1]) if len(aux_layers) > 1 else []
                print(
                    f"Using Fourier feature embedding: "
                    f"{aux_dim} scalars × {2*fourier_K} freqs = {aux_dim*2*fourier_K}-dim input "
                    f"→ MLP{list(hidden) + [out_dim]}"
                )
                self.aux_embed = FourierFeatureEmbedding( #Fourier emb + MLP
                    n_scalars=aux_dim,
                    K=fourier_K,
                    mlp_hidden=hidden,
                    out_dim=out_dim,
                )
            else:
                mlp_dims = [aux_dim, *aux_layers, self.aux_emb_output_dim]
                print(f"Using auxiliary MLP with layer sizes: {mlp_dims}")
                aux_mlp_layers: list[nn.Module] = []
                for i in range(len(mlp_dims) - 1):
                    aux_mlp_layers.append(nn.Linear(mlp_dims[i], mlp_dims[i + 1]))
                    if i < len(mlp_dims) - 2:
                        aux_mlp_layers.append(nn.ReLU())
                self.aux_embed = nn.Sequential(*aux_mlp_layers)
        print("Initialized auxiliary embedding module." if aux_dim > 0 else "No auxiliary embedding.")
        print(f"Layers: {self.aux_embed}" if aux_dim > 0 else "")

        if arch is None:
            return

        # Build backbone
        weights = None
        if pretrained is True:
            weights = ResNet18_Weights.DEFAULT if arch == "resnet18" else ResNet50_Weights.DEFAULT
            if arch == "resnet9":
                raise ValueError("Pretrained weights are not available for resnet9.")

        if arch == "resnet9":
            backbone = resnet9()
        elif arch in ("resnet18", "resnet50"):
            backbone = resnet18(weights=weights) if arch == "resnet18" else resnet50(weights=weights)
            blocks = [len(backbone.layer1), len(backbone.layer2), len(backbone.layer3), len(backbone.layer4)]
            total_params = sum(p.numel() for p in backbone.parameters())
            print(f"Initialized {arch} backbone (blocks={blocks}): {total_params:,} params")

        if backbone.conv1.in_channels != in_channels:
            print(f"Adapting conv1 weights from {backbone.conv1.in_channels} → {in_channels} input channels.")
            # Adapt first conv for arbitrary channel count
            orig_conv = backbone.conv1
            backbone.conv1 = nn.Conv2d(
                in_channels,
                orig_conv.out_channels,
                kernel_size=tuple(orig_conv.kernel_size),  # type: ignore
                stride=tuple(orig_conv.stride),  # type: ignore
                padding=tuple(orig_conv.padding),  # type: ignore
                bias=False,
            )
            if pretrained is not False and in_channels == 1:
                backbone.conv1.weight.data = orig_conv.weight.data.mean(dim=1, keepdim=True)
            elif pretrained is not False and in_channels != 3:
                repeated = orig_conv.weight.data.repeat(1, in_channels, 1, 1)[:, :in_channels]
                backbone.conv1.weight.data = repeated / in_channels
        else:
            print(f"Using pretrained conv1 weights with {in_channels} channels (no adaptation needed).")

        # Remove classification head; keep everything up to avgpool
        backbone.fc = nn.Identity()  # type: ignore
        self.backbone = backbone
        if self.frozen_encoder:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Frozen encoder parameters (no gradients will be computed).")

        if freeze_bn:
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"ARResNetEncoder: backbone: {self.backbone.__class__.__name__} {total:,} total params, {trainable:,} trainable")

    def forward(
        self,
        x: torch.Tensor,
        aux: torch.Tensor | None = None,
        print_m: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x:   (B, C, H, W) image tensor
            aux: (B, aux_dim) auxiliary features, or None

        Returns:
            embedding: (B, embed_dim)
        """
        if self.backbone is None:
            return self.aux_embed(aux)  # MLP-only mode
        emb = self.backbone(x)          # (B, 512) or (B, 2048)
        if print_m:
            print(f"Backbone output shape: {emb.shape}")
        emb = emb.flatten(1)
        if self.aux_dim > 0 and aux is not None:
            aux_emb = self.aux_embed(aux)  # (B, aux_emb_output_dim)
            if print_m:
                print(f" Aux embedding shape: {aux_emb.shape}")
            emb = torch.cat([emb, aux_emb], dim=1)
            if print_m:
                print(f"Concatenated embedding shape: {emb.shape}")
        return emb







