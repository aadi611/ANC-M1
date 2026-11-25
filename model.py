
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Two consecutive 1D convolution blocks with BatchNorm,
    LeakyReLU activation, and Dropout.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout),

            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Downsampling block with max pooling and double convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv = DoubleConv(in_channels, out_channels, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """Upsampling block with skip connection and double convolution."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels,
            dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:

        x = F.interpolate(
            x,
            size=skip.shape[-1],
            mode="linear",
            align_corners=False,
        )

        x = torch.cat((x, skip), dim=1)

        return self.conv(x)


class UNetANC(nn.Module):
    """
    1D U-Net architecture for audio noise cancellation.

    Input:
        (batch_size, channels, signal_length)

    Output:
        (batch_size, channels, signal_length)
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1, dropout)
        self.enc2 = DownBlock(c1, c2, dropout)
        self.enc3 = DownBlock(c2, c3, dropout)
        self.enc4 = DownBlock(c3, c4, dropout)

        # Bottleneck
        self.bottleneck = DownBlock(c4, c4, dropout)

        # Decoder
        self.dec4 = UpBlock(c4, c4, c3, dropout)
        self.dec3 = UpBlock(c3, c3, c2, dropout)
        self.dec2 = UpBlock(c2, c2, c1, dropout)

        # Output layer
        self.output = nn.Sequential(
            nn.Conv1d(c1, c1 // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c1 // 2, in_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_length = x.shape[-1]

        # Pad signal to ensure compatibility with four pooling operations.
        padding = (-original_length) % 16

        if padding:
            x = F.pad(x, (0, padding))

        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)
        enc4 = self.enc4(enc3)

        # Bottleneck
        bottleneck = self.bottleneck(enc4)

        # Decoder with skip connections
        dec4 = self.dec4(bottleneck, enc4)
        dec3 = self.dec3(dec4, enc3)
        dec2 = self.dec2(dec3, enc2)

        # Restore original resolution
        output = F.interpolate(
            dec2,
            size=x.shape[-1],
            mode="linear",
            align_corners=False,
        )

        output = self.output(output)

        # Remove padding
        output = output[..., :original_length]

        return torch.tanh(output)

    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def get_model_size(self) -> Tuple[int, str]:
        """Return model memory footprint in bytes and MB."""

        parameter_size = sum(
            parameter.numel() * parameter.element_size()
            for parameter in self.parameters()
        )

        buffer_size = sum(
            buffer.numel() * buffer.element_size()
            for buffer in self.buffers()
        )

        total_size = parameter_size + buffer_size
        size_mb = total_size / (1024 ** 2)

        return total_size, f"{size_mb:.2f} MB"


if __name__ == "__main__":

    model = UNetANC()

    print(f"Trainable parameters: {model.count_parameters():,}")
    print(f"Model size: {model.get_model_size()[1]}")

    # Forward-pass test
    x = torch.randn(2, 1, 32000)

    with torch.no_grad():
        output = model(x)

    print(f"Input shape:  {tuple(x.shape)}")
    print(f"Output shape: {tuple(output.shape)}")

    assert output.shape == x.shape, "Input/output shape mismatch!"

    print("Model forward pass successful.")
