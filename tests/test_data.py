from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from skyhush.audio import WINDOW
from skyhush.manifest import LeakageError, Recording, check_no_leakage, read_manifest
from skyhush.splits import assign_splits
from skyhush.store import AudioStore, MixConfig, WindowSampler
from skyhush.synthset import build_synthetic


def recording(**changes: object) -> Recording:
    base: dict[str, object] = {
        "path": "a.wav",
        "source": "field",
        "group": "g1",
        "label": 1,
        "category": "drone",
        "split": "train",
        "license": "CC0",
        "url": "https://example.org",
        "duration_s": 10,
        "sha256": "a" * 64,
    }
    return Recording.model_validate(base | changes)


def test_every_group_lands_in_exactly_one_split() -> None:
    rows = [(f"g{i % 40}", "drone" if i % 40 < 20 else "wind", 5.0) for i in range(200)]
    splits = assign_splits(rows, seed=0)
    assert set(splits) == {f"g{i}" for i in range(40)}
    for stratum in (range(20), range(20, 40)):
        assert {splits[f"g{i}"] for i in stratum} == {"train", "val", "test"}


def test_splits_do_not_depend_on_input_order() -> None:
    rows = [(f"g{i}", "drone", float(i % 7 + 1)) for i in range(50)]
    assert assign_splits(rows, seed=3) == assign_splits(rows[::-1], seed=3)
    assert assign_splits(rows, seed=3) != assign_splits(rows, seed=4)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"path": "b.wav", "sha256": "b" * 64, "split": "test"}, "group"),
        ({"path": "b.wav", "group": "g2", "split": "test"}, "file"),
        ({"path": "b.wav", "group": "g2", "sha256": "b" * 64, "split": "external"}, "external"),
        ({"group": "g2", "sha256": "b" * 64}, "duplicate paths"),
    ],
)
def test_leakage_is_refused(changes: dict[str, object], message: str) -> None:
    with pytest.raises(LeakageError, match=message):
        check_no_leakage([recording(), recording(**changes)])


def test_synthetic_set_is_labelled_and_does_not_depend_on_workers(tmp_path: Path) -> None:
    one = build_synthetic(tmp_path / "a", drones=4, others=2, seconds=2, seed=9)
    two = build_synthetic(tmp_path / "b", drones=4, others=2, seconds=2, seed=9, workers=2)
    assert all(r.synthetic for r in one)
    assert [r.sha256 for r in one] == [r.sha256 for r in two]


def test_sampler_only_ever_sees_its_own_split(tiny_manifest: Path) -> None:
    """Fill each split with a different constant and check what comes out."""
    rows = read_manifest(tiny_manifest)
    store = AudioStore(tiny_manifest.parent, rows, "train")
    assert {r.split for r in store.rows} == {"train"}
    train_audio = np.concatenate([store.audio(i) for i in range(len(store))])
    windows, labels = WindowSampler(store, MixConfig(probability=0), 0).draw(20)
    assert windows.shape == (20, WINDOW)
    assert labels.mean() == 0.5
    for window in windows:
        starts = np.flatnonzero(train_audio == window[0])
        assert any(np.array_equal(train_audio[s : s + WINDOW], window) for s in starts)


def test_manifest_groups_are_disjoint_between_splits(tiny_manifest: Path) -> None:
    groups: dict[str, set[str]] = defaultdict(set)
    for row in read_manifest(tiny_manifest):
        groups[row.split].add(row.group)
    assert groups["train"] and groups["val"] and groups["test"]
    assert not groups["train"] & groups["test"]
    assert not groups["train"] & groups["val"]
    assert not groups["val"] & groups["test"]
