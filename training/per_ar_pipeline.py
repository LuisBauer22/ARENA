"""Phase 1 pipeline: per-AR flare prediction.

  ARResNetEncoder → ClassificationHead → binary logit

The encoder receives a single AR image tensor (B, C, H, W) and optionally
an auxiliary log_area scalar, producing an embedding that is passed directly
to the classification head.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.AARP_encoder.resnet_encoder import ARResNetEncoder
#from models.AARP_encoder.Sun2022ConvNet import Sun2022ConvNet
from models.heads.classification_head import ClassificationHead


class PerARFlarePipeline(nn.Module):
    """Single-AR flare prediction pipeline.

    Args:
        in_channels:    image input channels (1 for hmi_m)
        arch:           ResNet variant ('resnet18' or 'resnet50')
        pretrained:     load ImageNet weights for the encoder
        use_original_patch_dim:   if True, appends (patch_size_x, patch_size_y) auxiliary features to embedding
        use_position: if True, appends (centroid_x, centroid_y) auxiliary features to embedding
        head_hidden:    hidden dim of the ClassificationHead MLP (0 → single linear)
        head_dropout:   dropout rate in the head
    """

    def __init__(
        self,
        in_channels: int = 1,
        arch: str | None = "resnet18",
        pretrained: bool = False,
        use_original_patch_dim: bool = False,
        use_position: bool = False,
        use_fourier_embedding: bool = False,
        fourier_K: int = 8,
        num_sharp_params: int = 0,
        aux_layers: list[int] = [32, 32],
        # which ResNet layers to apply auxiliary modulation to (if use_position)
        head_hidden: int = 256,
        head_dropout: float = 0.3,
    ):
        super().__init__()
        if use_fourier_embedding:
            aux_dim = 4  # x_hpc, y_hpc, x_size, y_size — raw scalars, expanded inside encoder
        else:
            aux_dim = 0
            aux_dim += 2 if use_original_patch_dim else 0
            aux_dim += 2 if use_position else 0
        aux_dim += num_sharp_params
    
        if arch is None or arch.lower() in ("resnet18", "resnet50"):
            self.encoder = ARResNetEncoder(
                in_channels=in_channels,
                arch=arch,
                pretrained=pretrained,
                aux_dim=aux_dim,
                aux_layers=aux_layers,
                use_fourier_features=use_fourier_embedding,
                fourier_K=fourier_K,
            )
        # elif arch == "Sun2022ConvNet":
        #     self.encoder = Sun2022ConvNet(
        #         in_channels=in_channels,
        #         aux_dim=aux_dim,
        #     )
        else:
            raise NotImplementedError(
                f"Unsupported arch '{arch}'. Use 'resnet18', 'resnet50', 'Sun2022ConvNet', or null."
            )
        self.head = ClassificationHead(
            in_dim=self.encoder.embed_dim,
            hidden_dim=head_hidden,
            dropout=head_dropout,
        )
        self.use_original_patch_dim = use_original_patch_dim
        self.use_position = use_position

    def forward(
        self,
        images: torch.Tensor,
        aux_features: torch.Tensor | None = None,
        print_m: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            images:       (B, C, H, W)
            aux_features: (B, aux_dim) — e.g. [x_dim, y_dim] when use_original_patch_dim=True,
                          [x_dim, y_dim, centroid_x, centroid_y] when both flags are True.
                          None if aux_dim == 0.

        Returns:
            logits: (B,)
        """
        aux = aux_features.float() if aux_features is not None else None
        emb = self.encoder(images, aux)
        return self.head(emb)
