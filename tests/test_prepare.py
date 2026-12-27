"""Preparation of the real datasets, on small stand-ins with the same layout."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from skyhush.audio import SAMPLE_RATE
from skyhush.data.prepare import MAVD_SPLIT, join_overlapping, prepare, summary
from skyhush.evaluate import noise_sources
from skyhush.manifest import read_manifest
from skyhush.store import AudioStore
from skyhush.training import negative_streams

SR = 22_050


def _noise(rng: np.random.Generator, seconds: float, sr: int = SR) -> np.ndarray:
    return (rng.standard_normal(int(seconds * sr)) * 3000).astype(np.int16)


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    root = tmp_path / "raw"
    base = root / "itu-aris" / "extracted" / "set"
    (base / "audio" / "drone").mkdir(parents=True)
    (base / "audio" / "background").mkdir()
    (base / "splits").mkdir()
    segments: list[dict[str, str]] = []
    assignment: dict[str, str] = {}
    number = 0
    for interval, split in enumerate(("train", "val", "test")):
        whole = _noise(rng, 3)
        for start in range(0, len(whole) - SR + 1, SR // 2):
            number += 1
            name = f"audio/drone/drone_{number:04d}.wav"
            sf.write(base / name, whole[start : start + SR], SR)
            segments.append({"file": name, "group": f"drone_interval_{interval:02d}"})
            assignment[name] = split
        for k in range(2):
            name = f"audio/background/background_{interval * 2 + k:04d}.wav"
            sf.write(base / name, _noise(rng, 1), SR)
            segments.append({"file": name, "group": f"background_block_{interval:02d}"})
            assignment[name] = split
    (base / "groups.json").write_text(json.dumps({"segments": segments}))
    (base / "splits" / "split_temporal.json").write_text(json.dumps({"assignment": assignment}))

    (root / "dronenoise").mkdir()
    for drone in ("3p", "M3", "Fp", "Yn"):
        for mic in ("M1", "M5", "M9"):
            path = root / "dronenoise" / f"Ed_{drone}_10_F15_N_W_dw_ev1_{mic}.wav"
            sf.write(path, _noise(rng, 2, 50_000), 50_000)
    (root / "mavd-traffic" / "extracted" / "audio").mkdir(parents=True)
    for session in MAVD_SPLIT:
        path = root / "mavd-traffic" / "extracted" / "audio" / f"{session}_00.flac"
        sf.write(path, _noise(rng, 2, 44_100), 44_100)
    (root / "svanstrom").mkdir()
    for kind in ("DRONE", "HELICOPTER", "BACKGROUND"):
        sf.write(root / "svanstrom" / f"{kind}_001.wav", _noise(rng, 2, 44_100), 44_100)
    return root


def test_prepared_set_keeps_groups_apart_and_names_every_license(raw: Path, tmp_path: Path) -> None:
    rows = prepare(raw, tmp_path / "field")
    assert read_manifest(tmp_path / "field" / "manifest.jsonl") == sorted(
        rows, key=lambda r: r.path
    )
    assert all(r.license and r.url and not r.synthetic for r in rows)
    assert {r.split for r in rows if r.source == "svanstrom"} == {"external"}
    assert {(r.group, r.split) for r in rows if r.source == "dronenoise"} == {
        ("3p", "train"), ("M3", "train"), ("Fp", "val"), ("Yn", "test"),
    }  # fmt: skip
    assert "traffic" in summary(rows)


def test_a_flight_counts_once_outside_training(raw: Path, tmp_path: Path) -> None:
    rows = [r for r in prepare(raw, tmp_path / "field") if r.source == "dronenoise"]
    assert len([r for r in rows if r.group == "3p"]) == 3
    assert [Path(r.path).stem[-2:] for r in rows if r.group in {"Fp", "Yn"}] == ["M5", "M5"]


def test_drone_intervals_are_rebuilt_and_background_is_not_joined(
    raw: Path, tmp_path: Path
) -> None:
    rows = [r for r in prepare(raw, tmp_path / "field") if r.source == "itu-aris"]
    assert [r.duration_s for r in rows if r.label] == pytest.approx([3.0] * 3, abs=0.01)
    assert [r.duration_s for r in rows if not r.label] == [1.0] * 6


def test_joining_refuses_pieces_that_do_not_overlap() -> None:
    whole = np.arange(40, dtype=np.int16)
    pieces = [whole[s : s + 10] for s in range(0, 31, 5)]
    assert np.array_equal(join_overlapping(pieces), whole)
    with pytest.raises(ValueError, match="do not overlap"):
        join_overlapping([whole[:10], whole[10:20]])


def test_a_missing_dataset_is_an_error(raw: Path, tmp_path: Path) -> None:
    for path in (raw / "svanstrom").iterdir():
        path.unlink()
    with pytest.raises(FileNotFoundError, match="svanstrom"):
        prepare(raw, tmp_path / "field")


def test_overlapping_external_clips_share_a_group_and_copies_are_dropped(
    raw: Path, tmp_path: Path
) -> None:
    rng = np.random.default_rng(1)
    for name in ("DRONE_009", "DRONE_010", "BACKGROUND_010", "BACKGROUND_019"):
        sf.write(raw / "svanstrom" / f"{name}.wav", _noise(rng, 2, 44_100), 44_100)
    rows = {Path(r.path).stem: r.group for r in prepare(raw, tmp_path / "field")}
    assert rows["DRONE_009"] == rows["DRONE_010"] != rows["DRONE_001"]
    assert "BACKGROUND_010" in rows
    assert "BACKGROUND_019" not in rows


def test_noise_is_never_a_short_clip_on_repeat(raw: Path, tmp_path: Path) -> None:
    rows = prepare(raw, tmp_path / "field")
    store = AudioStore(tmp_path / "field", rows, "test")
    sources = noise_sources(store, 3 * SAMPLE_RATE)
    # Nothing covers three seconds, so the longest are used and the one-second pieces are not.
    assert {store.rows[i].source for i in sources} == {"mavd-traffic"}


def test_alarms_are_not_carried_from_one_short_clip_into_the_next(
    raw: Path, tmp_path: Path
) -> None:
    rows = prepare(raw, tmp_path / "field")
    store = AudioStore(tmp_path / "field", rows, "test")
    scores = [np.zeros(3 if r.source == "mavd-traffic" else 1) for r in store.rows]
    streams = negative_streams(store, scores)
    assert [len(s) for s in streams["traffic"]] == [3, 3, 3]
    assert [len(s) for s in streams["background"]] == [2]


@pytest.mark.parametrize("key", ["group", "file"])
def test_names_that_lead_out_of_the_folder_are_refused(raw: Path, tmp_path: Path, key: str) -> None:
    base = raw / "itu-aris" / "extracted" / "set"
    data = json.loads((base / "groups.json").read_text())
    splits = json.loads((base / "splits" / "split_temporal.json").read_text())
    changed = data["segments"][-1]
    old = changed["file"]
    if key == "file":
        changed["file"] = "../../../../outside.wav"
    else:
        for segment in data["segments"]:
            if segment["group"] == "drone_interval_00":
                segment["group"] = "../../../../outside"
    splits["assignment"][changed["file"]] = splits["assignment"][old]
    (base / "groups.json").write_text(json.dumps(data))
    (base / "splits" / "split_temporal.json").write_text(json.dumps(splits))
    with pytest.raises(ValueError, match="leads out of"):
        prepare(raw, tmp_path / "field")
