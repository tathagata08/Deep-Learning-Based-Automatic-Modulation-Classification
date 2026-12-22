"""
AMC Phase 2 — Basic 1D Convolutional Neural Network (PyTorch)

Architecture overview (designed to be clear, reproducible, and CPU-friendly):

  Input:   [batch_size, 2, 1024]  (channel 0 = I, channel 1 = Q)

  Block 1: Conv1d(2 -> 32, kernel=7, padding=3) -> BatchNorm1d(32) -> ReLU -> MaxPool1d(2)
           Learns short local I/Q waveform patterns and pulse-shape edges.
           Output shape: [batch_size, 32, 512]

  Block 2: Conv1d(32 -> 64, kernel=5, padding=2) -> BatchNorm1d(64) -> ReLU -> MaxPool1d(2)
           Combines local features into ~symbol-level phase/amplitude transitions.
           Output shape: [batch_size, 64, 256]

  Block 3: Conv1d(64 -> 128, kernel=5, padding=2) -> BatchNorm1d(128) -> ReLU -> MaxPool1d(2)
           Extracts higher-level multi-symbol modulation signatures.
           Output shape: [batch_size, 128, 128]

  Pool:    AdaptiveAvgPool1d(1) -> Flatten
           Summarizes each of the 128 feature maps across the whole signal window,
           making the classifier invariant to window start time and keeping the
           parameter count compact to avoid overfitting.
           Output shape: [batch_size, 128]

  Head:    Linear(128 -> 128) -> ReLU -> Dropout(dropout) -> Linear(128 -> num_classes)
           Combines global feature statistics into 5 class logits (raw scores).
           CrossEntropyLoss applies LogSoftmax internally during training.
"""

from __future__ import annotations

import torch
from torch import nn


class AMCCNN1D(nn.Module):
    """Lightweight 1D CNN for 5-class digital modulation classification."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout

        # Feature extractor: three Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d blocks
        self.features = nn.Sequential(
            # Block 1: [B, 2, 1024] -> [B, 32, 512]
            nn.Conv1d(in_channels=2, out_channels=32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            # Block 2: [B, 32, 512] -> [B, 64, 256]
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            # Block 3: [B, 64, 256] -> [B, 128, 128]
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )

        # Global average pooling collapses the time dimension to 1 value per channel.
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Classification head maps 128 pooled features to 5 class logits.
        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = AMCCNN1D(num_classes=5, dropout=0.3)
    dummy = torch.randn(4, 2, 1024)
    logits = net(dummy)
    print(net)
    print(f"\nInput shape : {tuple(dummy.shape)}")
    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Trainable parameters: {count_parameters(net):,}")
