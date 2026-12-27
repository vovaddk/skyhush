"""Turns the downloaded datasets into 16 kHz mono files and one manifest.

The split of every group is written down here and was fixed before any model was trained on these
recordings:

* ITU ARIS is one session at one site. The publisher's split in time is used, so the drones in the
  test part flew after those in the training part. The files do not say when the background was
  recorded, so label and time of day may be linked.
* DroneNoise is split by drone type. The type in the test split is never heard in training.
* MAVD is split by place. The test streets are not in training. Validation uses other sessions at
  the training street.
* Svanström et al. is external: never trained on, never used to choose anything.
"""

import itertools
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf

from skyhush.audio import SAMPLE_RATE, FloatArray, load_audio, resample, save_wav, to_float
from skyhush.data.fetch import catalogue
from skyhush.manifest import Recording, Split, check_no_leakage, sha256_file, write_manifest

DRONENOISE_SPLIT: Mapping[str, Split] = {"3p": "train", "M3": "train", "Fp": "val", "Yn": "test"}
MAVD_SPLIT: Mapping[str, Split] = {
    "rivera0923": "train",
    "rivera0922": "val",
    "rivera1015": "val",
    "rivera1016": "val",
    "acevedo0103": "test",
    "magallanes0308": "test",
    "templete0103": "test",
}
SVANSTROM_LABELS = {"DRONE": "drone", "HELICOPTER": "helicopter", "BACKGROUND": "background"}
# Found by cross-correlation: these clips share seconds of audio, so they are not independent.
SVANSTROM_OVERLAPS = (
    ("DRONE_009", "DRONE_010", "DRONE_011"),
    ("DRONE_014", "DRONE_019", "DRONE_027"),
    ("HELICOPTER_001", "HELICOPTER_007"),
    ("HELICOPTER_003", "HELICOPTER_009"),
    ("HELICOPTER_005", "HELICOPTER_012"),
    ("BACKGROUND_005", "BACKGROUND_027"),
    ("BACKGROUND_008", "BACKGROUND_016"),
)
SVANSTROM_COPIES = frozenset({"BACKGROUND_019"})  # the same file as BACKGROUND_010
# Three microphones heard each flight. Training may use all of them. Outside training one is kept,
# or a single flight would count as three independent detections.
CENTRE_MICROPHONE = "M5"


@dataclass(frozen=True)
class Clip:
    name: str
    audio: FloatArray
    source: str
    group: str
    category: str
    split: Split


def itu_aris(root: Path) -> Iterator[Clip]:
    """Drone intervals are rebuilt from their overlapping pieces. Background stays in pieces.

    The dataset's README says that all segments overlap by half. The drone segments do, to the
    sample. The background segments do not touch each other, so joining them would put a jump at
    every second, and only in the drone-free class. A model could learn the jump.
    """
    base = next(root.glob("extracted/*/groups.json")).parent
    segments = json.loads((base / "groups.json").read_text(encoding="utf-8"))["segments"]
    split_file = base / "splits" / "split_temporal.json"
    splits: dict[str, Split] = json.loads(split_file.read_text(encoding="utf-8"))["assignment"]

    files: dict[str, list[str]] = {}
    for segment in segments:
        files.setdefault(segment["group"], []).append(segment["file"])
    for group, names in sorted(files.items()):
        names.sort()
        if len({splits[n] for n in names}) != 1:
            raise ValueError(f"the published split cuts through {group}")
        pieces = [_read_int16(_inside(base, n)) for n in names]
        if "/drone/" in names[0]:
            joined = resample(to_float(join_overlapping([p for p, _ in pieces])), pieces[0][1])
            yield Clip(group, joined, "itu-aris", group, "drone", splits[names[0]])
        else:
            for name, (piece, sr) in zip(names, pieces, strict=True):
                audio = resample(to_float(piece), sr)
                yield Clip(
                    Path(name).stem, audio, "itu-aris", group, "background", splits[names[0]]
                )


def join_overlapping(pieces: list[np.ndarray]) -> np.ndarray:
    """Undo a cut into windows that overlap by half. Refuses pieces that do not match exactly."""
    half = len(pieces[0]) // 2
    parts = [pieces[0]]
    for previous, piece in itertools.pairwise(pieces):
        if not np.array_equal(previous[half:], piece[: len(previous) - half]):
            raise ValueError("neighbouring segments do not overlap by half")
        parts.append(piece[len(previous) - half :])
    return np.concatenate(parts)


def _inside(folder: Path, name: str) -> Path:
    """`folder / name`, refused if a name from a downloaded file points outside the folder."""
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"name leads out of {folder}: {name}")
    return path


def _read_int16(path: Path) -> tuple[np.ndarray, int]:
    data, sr = cast(tuple[Any, int], sf.read(path, dtype="int16"))
    return data, sr


def dronenoise(root: Path) -> Iterator[Clip]:
    for path in sorted(root.glob("Ed_*.wav")):
        drone, microphone = path.stem.split("_")[1], path.stem.split("_")[-1]
        split = DRONENOISE_SPLIT[drone]
        if split != "train" and microphone != CENTRE_MICROPHONE:
            continue
        yield Clip(path.stem, load_audio(path), "dronenoise", drone, "drone", split)


def mavd_traffic(root: Path) -> Iterator[Clip]:
    for path in sorted(root.glob("extracted/*/*.flac")):
        session = path.stem.split("_")[0]
        yield Clip(
            path.stem, load_audio(path), "mavd-traffic", session, "traffic", MAVD_SPLIT[session]
        )


def svanstrom(root: Path) -> Iterator[Clip]:
    group = {name: names[0] for names in SVANSTROM_OVERLAPS for name in names}
    for path in sorted(root.glob("*.wav")):
        if path.stem in SVANSTROM_COPIES:
            continue
        match = re.fullmatch(r"([A-Z]+)_\d+", path.stem)
        if match is None:
            raise ValueError(f"unexpected file name: {path.name}")
        category = SVANSTROM_LABELS[match[1]]
        yield Clip(
            path.stem,
            load_audio(path),
            "svanstrom",
            group.get(path.stem, path.stem),
            category,
            "external",
        )


READERS = {
    "itu-aris": itu_aris,
    "dronenoise": dronenoise,
    "mavd-traffic": mavd_traffic,
    "svanstrom": svanstrom,
}


def prepare(raw: Path, out: Path) -> list[Recording]:
    known = catalogue()
    rows: list[Recording] = []
    for source, reader in READERS.items():
        count = len(rows)
        for clip in reader(raw / source):
            path = _inside(out / "audio" / source, f"{clip.name}.wav")
            # Same level for every file: microphone gain and the 16-bit floor must not tell the
            # datasets apart. The model scales each window anyway.
            peak = float(np.max(np.abs(clip.audio)))
            save_wav(path, clip.audio * (0.9 / max(peak, 1e-9)))
            rows.append(
                Recording(
                    path=path.relative_to(out.resolve()).as_posix(),
                    source=source,
                    group=clip.group,
                    label=1 if clip.category == "drone" else 0,
                    category=clip.category,
                    split=clip.split,
                    license=known[source].license,
                    url=known[source].homepage,
                    author=known[source].title,
                    duration_s=len(clip.audio) / SAMPLE_RATE,
                    sha256=sha256_file(path),
                )
            )
        if len(rows) == count:
            raise FileNotFoundError(f"no recordings of {source} under {raw / source}")
    check_no_leakage(rows)
    write_manifest(out / "manifest.jsonl", rows)
    return rows


def summary(rows: list[Recording]) -> str:
    """Recordings and minutes per split, source and category."""
    table: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        table.setdefault((row.split, row.source, row.category), []).append(row.duration_s)
    lines = [
        f"{split:9}{source:14}{category:12}{len(s):5d} recordings {sum(s) / 60:7.1f} min"
        for (split, source, category), s in sorted(table.items())
    ]
    return "\n".join(lines)
