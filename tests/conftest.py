from pathlib import Path

import pytest

from skyhush.synthset import build_synthetic
from skyhush.training import TrainConfig, train


@pytest.fixture(scope="session")
def tiny_manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("synthetic")
    build_synthetic(root, drones=12, others=6, seconds=6, seed=1)
    return root / "manifest.jsonl"


@pytest.fixture(scope="session")
def tiny_run(tiny_manifest: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A model trained for a few seconds. Good enough to test plumbing, not to be accurate."""
    out = tmp_path_factory.mktemp("run")
    config = TrainConfig(
        steps=40, batch=32, width=8, eval_every=20, val_windows=200, baseline_windows=400, threads=2
    )
    train(tiny_manifest, out, config)
    return out
