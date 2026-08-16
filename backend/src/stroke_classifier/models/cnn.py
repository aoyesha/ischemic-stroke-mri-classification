"""Baseline 2D CNN and Attention-Gated 2D CNN (manuscript p.55-58, Figure 3.1).

Both models share the same three-block conv encoder (Conv2d + ReLU + MaxPool,
channel progression 32 -> 64 -> 128, p.57), Flatten, a single Fully Connected
layer, and a Sigmoid output (p.58: "the resulting feature maps will be
flattened and passed through a fully connected layer, followed by a sigmoid
activation function"). The only architectural difference between the two is
whether an AttentionGate follows each conv block (p.57-58), which isolates
the effect of the Attention Gate mechanism for the study's controlled
comparison (RQ1 / H01-H11).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stroke_classifier.config import CONFIG, DEVICE
from stroke_classifier.models.attention_gate import AttentionGate


class ConvBlock(nn.Module):
    """One Conv2d + ReLU + MaxPool stage, optionally followed by an AttentionGate."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, pool_size: int, use_attention_gate: bool
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(pool_size)
        self.attention_gate = AttentionGate(out_channels) if use_attention_gate else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x))
        x = self.pool(x)
        if self.attention_gate is not None:
            x = self.attention_gate(x)
        return x


class StrokeCNN(nn.Module):
    """2D CNN for binary ischemic stroke lesion classification (Figure 3.1).

    Set ``use_attention_gate=False`` for the baseline model, ``True`` for the
    attention-gated model -- everything else is identical, which is exactly
    what the manuscript's controlled comparison (p.55-56) requires.
    """

    def __init__(self, use_attention_gate: bool | None = None) -> None:
        super().__init__()
        model_cfg = CONFIG.model
        use_attention_gate = model_cfg.use_attention_gate if use_attention_gate is None else use_attention_gate
        self.use_attention_gate = use_attention_gate

        channels = [model_cfg.in_channels, *model_cfg.conv_blocks]
        self.conv_blocks = nn.ModuleList(
            [
                ConvBlock(
                    in_channels=channels[i],
                    out_channels=channels[i + 1],
                    kernel_size=model_cfg.kernel_size,
                    pool_size=model_cfg.pool_size,
                    use_attention_gate=use_attention_gate,
                )
                for i in range(len(model_cfg.conv_blocks))
            ]
        )

        flattened_dim = self._infer_flattened_dim(model_cfg.in_channels, CONFIG.preprocessing.image_size)

        # p.58: "flattened and passed through a fully connected layer, followed
        # by a sigmoid activation function" -- one FC layer straight to the
        # single output logit, matching Figure 3.1 exactly (no hidden FC layer).
        self.classifier = nn.Linear(flattened_dim, 1)
        self.output_activation = nn.Sigmoid()

    def _infer_flattened_dim(self, in_channels: int, image_size: tuple[int, int]) -> int:
        """Run a dummy forward pass through the conv stack to determine the
        flattened feature size, instead of hand-deriving it -- keeps this
        correct automatically if image_size or conv_blocks ever change.
        """

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, *image_size)
            for block in self.conv_blocks:
                dummy = block(dummy)
            return int(dummy.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.conv_blocks:
            x = block(x)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        return self.output_activation(x).squeeze(1)

    def final_conv_layer(self) -> nn.Conv2d:
        """The last convolutional layer -- Grad-CAM's target layer (manuscript
        p.58-59: applied "to the final convolutional layer of the
        attention-gated model").
        """

        return self.conv_blocks[-1].conv


def build_baseline_cnn() -> StrokeCNN:
    return StrokeCNN(use_attention_gate=False)


def build_attention_gated_cnn() -> StrokeCNN:
    return StrokeCNN(use_attention_gate=True)


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    from stroke_classifier.data.dataset import StrokeSliceDataset
    from stroke_classifier.data.splits import make_patient_level_split

    baseline = build_baseline_cnn().to(DEVICE)
    attention_gated = build_attention_gated_cnn().to(DEVICE)

    baseline_params = sum(p.numel() for p in baseline.parameters())
    attention_params = sum(p.numel() for p in attention_gated.parameters())
    print(f"Baseline CNN params:        {baseline_params:,}")
    print(f"Attention-Gated CNN params: {attention_params:,} (+{attention_params - baseline_params:,} from gates)")

    split = make_patient_level_split()
    val_ds = StrokeSliceDataset("val", split.val_subjects, train=False)
    loader = DataLoader(val_ds, batch_size=CONFIG.training.batch_size, shuffle=True)
    images, labels = next(iter(loader))
    images, labels = images.to(DEVICE), labels.to(DEVICE)

    with torch.no_grad():
        baseline_out = baseline(images)
        attention_out = attention_gated(images)

    print(f"batch images shape: {tuple(images.shape)}")
    print(f"baseline output:        shape={tuple(baseline_out.shape)}, range=[{baseline_out.min():.3f}, {baseline_out.max():.3f}]")
    print(f"attention-gated output: shape={tuple(attention_out.shape)}, range=[{attention_out.min():.3f}, {attention_out.max():.3f}]")
    print(f"final conv layer (for Grad-CAM later): {attention_gated.final_conv_layer()}")