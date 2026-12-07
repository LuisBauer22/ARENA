"""Print the architecture of ARResNetEncoder."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from models.AARP_encoder.resnet_encoder import ARResNetEncoder

configs = [
    {"arch": "resnet18", "in_channels": 1, "aux_dim": 0},
    {"arch": "resnet18", "in_channels": 1, "aux_dim": 4},
    {"arch": "resnet50", "in_channels": 1, "aux_dim": 0},
]

for cfg in configs:
    print("=" * 60)
    print(f"ARResNetEncoder: {cfg}")
    model = ARResNetEncoder(**cfg)
    print(model)
    print(f"  --> embed_dim: {model.embed_dim}")
    print()
