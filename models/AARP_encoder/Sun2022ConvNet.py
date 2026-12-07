from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


#original input size 128x128
#2x (11x11 conv, 64 channels, BatchNorm, Relu, 2x2 max pooling) 
#3x (3x3 conv, 64 channels, BatchNorm, Relu, 2x2 max pooling) 3x
#128 linear, BN, 0.5 Dropout, 64 lin, BN, 0.5 Dropout, output


#add one extra conv layer in the beginning as we go with 224x224 input size


class Sun2022ConvNet(nn.Module):
    """added an extra conv layer (11x11 kernel) in the beginning as we go with 224x224 input size"""
    def __init__(self, in_channels: int = 1, aux_dim: int = 0,
       aux_layers: Sequence[int] = (32, 32),
       ):
        super().__init__()

        aux_emb_output_dim = 32 if aux_dim > 0 else 0
        self.in_channels = in_channels
        self.aux_dim = aux_dim
        #tensor shape [B, C, H, W]

        self.conv1 = self.ConvBlock(kernel_size=11, in_channels=in_channels, out_channels=64, bn=True, maxpool=True)
        self.conv2 = self.ConvBlock(kernel_size=11, in_channels=64, out_channels=64, bn=True, maxpool=True)
        self.conv3 = self.ConvBlock(kernel_size=11, in_channels=64, out_channels=64, bn=True, maxpool=True)
        
        self.conv4 = self.ConvBlock(kernel_size=3, in_channels=64, out_channels=64, bn=True, maxpool=True)
        self.conv5 = self.ConvBlock(kernel_size=3, in_channels=64, out_channels=64, bn=True, maxpool=True)
        self.conv6 = self.ConvBlock(kernel_size=3, in_channels=64, out_channels=64, bn=True, maxpool=True)

        # Calculate the size of the flattened conv output
        #(x-10)/2
        conv_output_size = 64*3*3  # Assuming input size is 224x224

        mlp_input_dim = conv_output_size + aux_emb_output_dim
        mlp_hidden_dim = 128
        mlp_output_dim = 64

        self.embed_dim = mlp_output_dim  # This will be the dimension of the embedding output by this encoder

        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, mlp_hidden_dim),
            nn.BatchNorm1d(mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(mlp_hidden_dim, mlp_output_dim),
            nn.BatchNorm1d(mlp_output_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            # Output layer will be added in the forward method to allow for variable output sizes
        )

        self.embed_dim = mlp_output_dim  # This will be the dimension of the embedding output by this encoder


        if aux_dim > 0:
            if any(layer <= 0 for layer in aux_layers):
                raise ValueError("all aux_layers entries must be positive integers")

            mlp_dims = [aux_dim, *aux_layers, aux_emb_output_dim]
            print(f"Using auxiliary MLP with layer sizes: {mlp_dims}")
            aux_mlp_layers: list[nn.Module] = []
            for i in range(len(mlp_dims) - 1):
                aux_mlp_layers.append(nn.Linear(mlp_dims[i], mlp_dims[i + 1]))
                if i < len(mlp_dims) - 2:
                    aux_mlp_layers.append(nn.ReLU())

            self.aux_embed = nn.Sequential(*aux_mlp_layers)

    def ConvBlock(self, kernel_size: int, in_channels: int, out_channels: int, bn: bool =True, maxpool: bool =True) -> nn.Sequential:
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=kernel_size//2)]
        if bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU())
        if maxpool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, aux: torch.Tensor | None = None) -> torch.Tensor:
        batch_size = x.size(0)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        print(f"Conv output shape: {x.shape}")

        x = x.view(batch_size, -1)
        if self.aux_dim > 0 and aux is not None:
            aux_emb = self.aux_embed(aux)
            x = torch.cat((x, aux_emb), dim=1)
        x = self.mlp(x)
        return x