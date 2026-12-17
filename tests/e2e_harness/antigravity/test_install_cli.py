from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Final, cast

import pytest
from antigravity.install_cli import (
    RELEASE_FILE,
    Download,
    Failed,
    Installed,
    Release,
    Tarball,
    install,
    platform_name,
)

BINARY: Final = b"#!/bin/sh\necho agy\n"


def _tarball(member: str = "antigravity") -> bytes:
    buffer: Final = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info: Final = tarfile.TarInfo(member)
        info.size = len(BINARY)
        archive.addfile(info, io.BytesIO(BINARY))
    return buffer.getvalue()


def _release(payload: bytes) -> Release:
    pinned: Final = Tarball(url="https://example.test/agy.tar.gz", sha256=hashlib.sha256(payload).hexdigest())
    return Release(version="9.9.9", tarballs={"linux_amd64": pinned})


def _serving(payload: bytes) -> Download:
    def download(_url: str, destination: Path) -> None:
        _ = destination.write_bytes(payload)

    return download


def test_installs_the_binary_as_an_executable_agy(tmp_path: Path) -> None:
    payload: Final = _tarball()
    requested: Final[list[str]] = []

    def download(url: str, destination: Path) -> None:
        requested.append(url)
        _ = destination.write_bytes(payload)

    outcome: Final = install(_release(payload), "linux_amd64", tmp_path / "bin", download=download)

    assert outcome == Installed(tmp_path / "bin" / "agy")
    assert (tmp_path / "bin" / "agy").read_bytes() == BINARY
    assert (tmp_path / "bin" / "agy").stat().st_mode & 0o111 == 0o111
    assert requested == ["https://example.test/agy.tar.gz"]


def test_a_tarball_that_differs_from_the_pin_is_never_unpacked(tmp_path: Path) -> None:
    pinned: Final = _tarball()

    outcome: Final = install(_release(pinned), "linux_amd64", tmp_path / "bin", download=_serving(pinned + b"\0"))

    assert isinstance(outcome, Failed), outcome
    assert "SHA-256" in outcome.reason
    assert not (tmp_path / "bin").exists()


def test_refuses_a_platform_the_pin_does_not_list(tmp_path: Path) -> None:
    payload: Final = _tarball()

    outcome: Final = install(_release(payload), "windows_amd64", tmp_path, download=_serving(payload))

    assert outcome == Failed("Antigravity CLI 9.9.9 is not pinned for windows_amd64")


def test_a_download_that_fails_is_reported_and_nothing_is_installed(tmp_path: Path) -> None:
    unreachable: Final = Failed("could not download https://example.test/agy.tar.gz: timed out")

    outcome: Final = install(
        _release(_tarball()), "linux_amd64", tmp_path / "bin", download=lambda _url, _destination: unreachable
    )

    assert outcome == unreachable
    assert not (tmp_path / "bin").exists()


def test_a_tarball_without_the_binary_is_reported(tmp_path: Path) -> None:
    payload: Final = _tarball(member="README")

    outcome: Final = install(_release(payload), "linux_amd64", tmp_path / "bin", download=_serving(payload))

    assert outcome == Failed("https://example.test/agy.tar.gz holds no antigravity file")
    assert not (tmp_path / "bin" / "agy").exists()


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        ("Linux", "x86_64", "linux_amd64"),
        ("Linux", "aarch64", "linux_arm64"),
        ("Darwin", "arm64", "darwin_arm64"),
    ],
)
def test_names_a_platform_the_way_the_pin_does(system: str, machine: str, expected: str) -> None:
    assert platform_name(system, machine) == expected


def test_the_checked_in_pin_names_one_versioned_tarball_per_platform() -> None:
    release: Final = Release.from_json(cast(object, json.loads(RELEASE_FILE.read_text())))

    assert set(release.tarballs) == {"linux_amd64", "linux_arm64", "darwin_arm64"}
    for tarball in release.tarballs.values():
        assert f"/antigravity-cli/{release.version}-" in tarball.url
        assert len(bytes.fromhex(tarball.sha256)) == hashlib.sha256().digest_size
