"""Log-mel front end written as fixed convolutions, so it can live inside the ONNX graph.

A node therefore feeds raw samples to the model. There is one implementation of the features,
and training and inference cannot drift apart.
"""

import math

import numpy as np
import torch
from torch import Tensor, nn

from skyhush.audio import SAMPLE_RATE, WINDOW

N_FFT = 1024
FRAME_HOP = 256
N_MELS = 64
F_MIN = 60.0
F_MAX = 7800.0
N_FRAMES = 1 + (WINDOW - N_FFT) // FRAME_HOP


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    """Triangular HTK-mel filters, shape (N_MELS, N_FFT // 2 + 1), each summing to one."""
    bins = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2))
    low, mid, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    weights = np.maximum(0.0, np.minimum((bins - low) / (mid - low), (high - bins) / (high - mid)))
    return weights / weights.sum(axis=1, keepdims=True)


class LogMel(nn.Module):
    """Waveform (batch, WINDOW) -> log-mel image (batch, 1, N_MELS, N_FRAMES).

    Each window is scaled to unit RMS and then centred in the log domain. Microphone gain and
    distance to the source change absolute level, so the model is not allowed to see it.
    """

    def __init__(self) -> None:
        super().__init__()
        n = np.arange(N_FFT)
        hann = 0.5 - 0.5 * np.cos(2 * math.pi * n / N_FFT)
        angle = 2 * math.pi * np.outer(np.arange(N_FFT // 2 + 1), n) / N_FFT
        kernels = np.concatenate([np.cos(angle), -np.sin(angle)]) * hann / math.sqrt(N_FFT)
        self.kernels: Tensor
        self.filters: Tensor
        self.register_buffer(
            "kernels", torch.tensor(kernels[:, None, :], dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "filters", torch.tensor(mel_filterbank(), dtype=torch.float32), persistent=False
        )

    def forward(self, wave: Tensor) -> Tensor:
        wave = wave - wave.mean(dim=1, keepdim=True)
        # A floor, not "+ 1e-10": the ONNX exporter folds a tiny addend away as zero, and digital
        # silence from a dead microphone would then divide by zero.
        power = wave.square().mean(dim=1, keepdim=True).clamp(min=1e-10)
        wave = wave / torch.sqrt(power)
        spectrum = nn.functional.conv1d(wave.unsqueeze(1), self.kernels, stride=FRAME_HOP)
        real, imag = spectrum.split(N_FFT // 2 + 1, dim=1)
        mel = torch.matmul(self.filters, real.square() + imag.square())
        log_mel = torch.log(mel + 1e-6)
        return (log_mel - log_mel.mean(dim=(1, 2), keepdim=True)).unsqueeze(1)
