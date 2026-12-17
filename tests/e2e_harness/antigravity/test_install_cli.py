from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Final, cast

import pytest
from antigravity.install_cli import RELEASE_FILE, InstallError, Release, Tarball, install, platform_name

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


def test_installs_the_binary_as_an_executable_agy(tmp_path: Path) -> None:
    payload: Final = _tarball()
    requested: Final[list[str]] = []

    def download(url: str, destination: Path) -> None:
        requested.append(url)
        _ = destination.write_bytes(payload)

    installed: Final = install(_release(payload), "linux_amd64", tmp_path / "bin", download=download)

    assert installed == tmp_path / "bin" / "agy"
    assert installed.read_bytes() == BINARY
    assert installed.stat().st_mode & 0o111 == 0o111
    assert requested == ["https://example.test/agy.tar.gz"]


def test_a_tarball_that_differs_from_the_pin_is_never_unpacked(tmp_path: Path) -> None:
    tampered: Final = _tarball() + b"\0"

    with pytest.raises(InstallError, match="SHA-256"):
        _ = install(
            _release(_tarball()),
            "linux_amd64",
            tmp_path / "bin",
            download=lambda _url, destination: (destination.write_bytes(tampered), None)[1],
        )

    assert not (tmp_path / "bin" / "agy").exists()


def test_refuses_a_platform_the_pin_does_not_list(tmp_path: Path) -> None:
    payload: Final = _tarball()

    with pytest.raises(InstallError, match="not pinned for windows_amd64"):
        _ = install(
            _release(payload),
            "windows_amd64",
            tmp_path,
            download=lambda _url, destination: (destination.write_bytes(payload), None)[1],
        )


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
