"""Downloads the public datasets in catalogue.json and checks every file against its publisher.

The checksums are the ones Zenodo, Figshare and GitHub list for these files. Nothing is fetched
without `--yes`, after the size, source and license have been printed.
"""

import hashlib
import json
import zipfile
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter


class RemoteFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    url: str
    size: int
    checksum: str
    """`md5:<hex>`, `sha256:<hex>` or `git-blob:<hex>` (what GitHub calls the file's SHA)."""


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    role: str
    license: str
    homepage: str
    files: list[RemoteFile]

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


class ChecksumError(RuntimeError):
    pass


def catalogue() -> dict[str, Dataset]:
    raw = json.loads(files("skyhush.data").joinpath("catalogue.json").read_text(encoding="utf-8"))
    return TypeAdapter(dict[str, Dataset]).validate_python(raw)


def describe(name: str, dataset: Dataset) -> str:
    return (
        f"{name}: {dataset.title}\n"
        f"  {dataset.role}\n"
        f"  {len(dataset.files)} files, {dataset.size / 1e6:.0f} MB, {dataset.license}\n"
        f"  {dataset.homepage}"
    )


def matches(path: Path, remote: RemoteFile) -> bool:
    kind, _, expected = remote.checksum.partition(":")
    if path.stat().st_size != remote.size:
        return False
    if kind == "git-blob":
        digest = hashlib.sha1(f"blob {remote.size}\0".encode(), usedforsecurity=False)
    else:
        digest = hashlib.new(kind, usedforsecurity=False)
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() == expected


def fetch(
    dataset: Dataset,
    target: Path,
    client: httpx.Client,
    *,
    log: Callable[[str], None] = print,
) -> None:
    """Download what is missing. A file gets its final name only after its checksum matches."""
    root = target.resolve()
    for remote in dataset.files:
        path = (root / remote.path).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"unsafe path in the catalogue: {remote.path}")
        if path.is_file() and matches(path, remote):
            log(f"  have {remote.path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with client.stream("GET", remote.url, follow_redirects=True) as response:
            response.raise_for_status()
            with partial.open("wb") as fh:
                for chunk in response.iter_bytes(1 << 20):
                    fh.write(chunk)
        if not matches(partial, remote):
            partial.unlink()
            raise ChecksumError(f"{remote.path} does not match the published checksum")
        partial.replace(path)
        log(f"  got  {remote.path} ({remote.size / 1e6:.1f} MB)")


def extract(archive: Path, target: Path) -> None:
    """Unpack a zip, refusing members that would land outside `target`."""
    root = target.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in {archive.name}: {member}")
        bundle.extractall(root)
