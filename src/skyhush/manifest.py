"""The manifest: one line per recording, with provenance, license and split."""

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Split = Literal["train", "val", "test", "external"]

# Sounds that share engine or rotor structure, or broadband noise, with a small drone.
HARD_NEGATIVES = frozenset(
    {"motorcycle", "generator", "lawnmower", "wind", "engine", "helicopter", "aircraft"}
)


class Recording(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    """Path of the processed 16 kHz mono file, relative to the manifest."""
    source: str
    """Dataset name."""
    group: str
    """Everything that must stay on one side of a split: a session, flight or uploader."""
    label: Literal[0, 1]
    category: str
    split: Split
    license: str
    url: str
    author: str = ""
    synthetic: bool = False
    duration_s: float = Field(gt=0)
    sha256: str
    distance_m: float | None = None

    @property
    def hard_negative(self) -> bool:
        return self.label == 0 and self.category in HARD_NEGATIVES


class LeakageError(ValueError):
    """The manifest would let test audio influence training."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, rows: Iterable[Recording]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r.path)
    text = "".join(row.model_dump_json() + "\n" for row in ordered)
    path.write_text(text, encoding="utf-8", newline="\n")


def read_manifest(path: Path) -> list[Recording]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Recording.model_validate_json(line) for line in lines if line.strip()]


def check_no_leakage(rows: Iterable[Recording]) -> None:
    """Fail loudly if a group, a file or an external dataset crosses a split boundary.

    Files are compared by exact hash. The same recording re-encoded in two datasets would pass, so
    datasets that borrow from each other must be separated by their original IDs.
    """
    rows = list(rows)
    splits_by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
    splits_by_hash: dict[str, set[str]] = defaultdict(set)
    splits_by_source: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        splits_by_group[row.source, row.group].add(row.split)
        splits_by_hash[row.sha256].add(row.split)
        splits_by_source[row.source].add(row.split)
    problems = [f"group {k} is in {sorted(v)}" for k, v in splits_by_group.items() if len(v) > 1]
    problems += [
        f"file {k[:12]} is in {sorted(v)}" for k, v in splits_by_hash.items() if len(v) > 1
    ]
    problems += [
        f"external source {k} is also in {sorted(v - {'external'})}"
        for k, v in splits_by_source.items()
        if "external" in v and len(v) > 1
    ]
    if len({r.path for r in rows}) != len(rows):
        problems.append("duplicate paths")
    if problems:
        raise LeakageError("; ".join(problems[:10]))
