"""The CNN, the summary features of the baseline, and the deployable wrapper."""

import torch
from torch import Tensor, nn

from skyhush.features import N_MELS, LogMel


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class DroneCNN(nn.Module):
    """Four conv blocks, pooled over time only: which band the energy sits in still matters."""

    def __init__(self, width: int = 24, dropout: float = 0.3) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            _block(1, width), _block(width, 2 * width), _block(2 * width, 4 * width),
            _block(4 * width, 4 * width),
        )  # fmt: skip
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * 4 * width * (N_MELS // 16), 1))

    def forward(self, log_mel: Tensor) -> Tensor:
        z = self.blocks(log_mel)
        pooled = torch.cat([z.mean(dim=3), z.amax(dim=3)], dim=1).flatten(1)
        return self.head(pooled).squeeze(1)


def summary_features(log_mel: Tensor) -> Tensor:
    """Baseline input: mean, spread and frame-to-frame change of every mel band."""
    x = log_mel.squeeze(1)
    flux = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(dim=2)
    return torch.cat([x.mean(dim=2), x.std(dim=2), flux], dim=1)


class DeployedModel(nn.Module):
    """Raw waveform in, calibrated logit out. This is what gets exported to ONNX."""

    def __init__(self, cnn: DroneCNN, *, slope: float = 1.0, offset: float = 0.0) -> None:
        super().__init__()
        self.frontend = LogMel()
        self.cnn = cnn
        self.slope: Tensor
        self.offset: Tensor
        self.register_buffer("slope", torch.tensor(slope, dtype=torch.float32))
        self.register_buffer("offset", torch.tensor(offset, dtype=torch.float32))

    def forward(self, wave: Tensor) -> Tensor:
        return self.cnn(self.frontend(wave)) * self.slope + self.offset
