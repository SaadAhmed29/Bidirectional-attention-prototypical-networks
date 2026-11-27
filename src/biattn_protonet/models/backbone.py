"""Conv4 embedding network of Vinyals et al. / Snell et al.

Four blocks of Conv2d(3x3, 64) -> BatchNorm -> ReLU -> MaxPool(2x2). On 84x84 inputs the
spatial size goes 84 -> 42 -> 21 -> 10 -> 5, giving a 64 * 5 * 5 = 1,600-dim embedding.
"""

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Conv(3x3, padding 1) -> BatchNorm -> ReLU -> MaxPool(2x2)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class Conv4(nn.Module):
    """Four conv blocks followed by flattening."""

    def __init__(self, in_channels: int = 3, hidden_channels: int = 64) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.blocks = nn.Sequential(
            conv_block(in_channels, hidden_channels),
            conv_block(hidden_channels, hidden_channels),
            conv_block(hidden_channels, hidden_channels),
            conv_block(hidden_channels, hidden_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, 3, H, W]`` -> ``[B, D]``."""
        return self.blocks(x).flatten(1)

    def output_dim(self, image_size: int = 84) -> int:
        """Embedding size for square inputs of side ``image_size``."""
        s = image_size
        for _ in range(4):
            s //= 2
        return self.hidden_channels * s * s
