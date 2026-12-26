"""CPU latency of one window through the exported model, on one thread."""

import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from skyhush.audio import HOP_S, WINDOW
from skyhush.detector import OnnxModel


def bench(path: Path, *, rounds: int = 1000, warmup: int = 50) -> dict[str, Any]:
    model = OnnxModel(path, threads=1)
    window = np.random.default_rng(0).standard_normal((1, WINDOW)).astype(np.float32) * 0.1
    elapsed: list[float] = []
    for i in range(rounds + warmup):
        start = time.perf_counter()
        model(window)
        if i >= warmup:
            elapsed.append((time.perf_counter() - start) * 1000)
    p50, p95, p99 = (float(np.percentile(elapsed, q)) for q in (50, 95, 99))
    return {
        "rounds": rounds,
        "threads": 1,
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "share_of_real_time": round(p95 / (HOP_S * 1000), 5),
        "model_kb": round(path.stat().st_size / 1024, 1),
        "machine": f"{platform.system()} {platform.machine()}, {platform.processor()}",
    }
