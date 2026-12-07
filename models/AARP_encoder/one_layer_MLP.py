from __future__ import annotations

import torch
import torch.nn as nn
#from torchvision.models import (
  #  resnet18, resnet50, 
    #ResNet18_Weights, ResNet50_Weights
#)
class OneLayerMLP(nn.Module):
    """Simple MLP with one hidden layer and ReLU activation.

    Args:
        input_dim:  size of input feature vector
        hidden_dim: size of hidden layer
        output_dim: size of output feature vector (e.g. number of classes)
    """

    def __init__(self, input_dim: int = 200704, output_dim: int=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(start_dim=1)  # flatten spatial dimensions if present
        return self.net(x)