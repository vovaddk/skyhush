import hashlib
import zipfile
from pathlib import Path

import httpx
import pytest

from skyhush.data.fetch import ChecksumError, Dataset, RemoteFile, catalogue, extract, fetch

BODY = b"RIFF pretend audio"


def dataset(*checksums: str, path: str = "a.wav") -> Dataset:
    remote = [
        RemoteFile(path=path, url="https://example.org/a", size=len(BODY), checksum=c)
        for c in checksums
    ]
    return Dataset(title="t", role="r", license="CC0-1.0", homepage="h", files=remote)


def client(calls: list[str]) -> httpx.Client:
    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=BODY)

    return httpx.Client(transport=httpx.MockTransport(reply))


GOOD = [
    "md5:" + hashlib.md5(BODY).hexdigest(),
    "sha256:" + hashlib.sha256(BODY).hexdigest(),
    "git-blob:" + hashlib.sha1(b"blob %d\0" % len(BODY) + BODY).hexdigest(),
]


@pytest.mark.parametrize("checksum", GOOD)
def test_verified_file_is_kept_and_not_downloaded_twice(tmp_path: Path, checksum: str) -> None:
    calls: list[str] = []
    for _ in range(2):
        fetch(dataset(checksum), tmp_path, client(calls), log=lambda _: None)
    assert (tmp_path / "a.wav").read_bytes() == BODY
    assert len(calls) == 1


def test_wrong_checksum_leaves_nothing_behind(tmp_path: Path) -> None:
    with pytest.raises(ChecksumError):
        fetch(dataset("md5:" + "0" * 32), tmp_path, client([]), log=lambda _: None)
    assert list(tmp_path.iterdir()) == []


def test_paths_cannot_escape_the_target(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        fetch(dataset(GOOD[0], path="../a.wav"), tmp_path / "in", client([]))
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        extract(archive, tmp_path / "in")
    assert not (tmp_path / "outside.txt").exists()


def test_catalogue_is_complete_and_openly_licensed() -> None:
    for name, entry in catalogue().items():
        assert entry.license in {"CC-BY-4.0", "CC0-1.0"}, name
        assert entry.files and all(f.url.startswith("https://") for f in entry.files)
        assert all(f.checksum.startswith(("md5:", "git-blob:")) for f in entry.files)
        assert len({f.path for f in entry.files}) == len(entry.files)
