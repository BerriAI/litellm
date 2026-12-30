"""Installs the Antigravity CLI release pinned in `cli_release.json`, the way `codex/package.json` pins Codex.

Google ships `agy` as a tarball behind an install script and publishes only a SHA-512 for it, so the pin holds
our own SHA-256 of each platform's tarball. The download is hashed before anything is unpacked.

`python tests/e2e/antigravity/install_cli.py <directory>` puts `agy` in that directory and prints its path. It is
stdlib only so a runner image can call it without the project's dependencies.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO, Final, cast

RELEASE_FILE: Final = Path(__file__).with_name("cli_release.json")
INSTALLED_NAME: Final = "agy"
_TARBALL_MEMBER: Final = "antigravity"
_FETCH_TIMEOUT_SECONDS: Final = 300
_CHUNK_BYTES: Final = 1 << 20
_ARCHITECTURES: Final = MappingProxyType({"x86_64": "amd64", "amd64": "amd64", "arm64": "arm64", "aarch64": "arm64"})


@dataclass(frozen=True, slots=True)
class Installed:
    path: Path


@dataclass(frozen=True, slots=True)
class Failed:
    reason: str


Download = Callable[[str, Path], Failed | None]


@dataclass(frozen=True, slots=True)
class Tarball:
    url: str
    sha256: str


@dataclass(frozen=True, slots=True)
class Release:
    version: str
    tarballs: Mapping[str, Tarball]

    @classmethod
    def from_json(cls, raw: object) -> Release:
        document: Final = _as_mapping(raw)
        tarballs: Final = {
            name: Tarball(url=str(entry["url"]), sha256=str(entry["sha256"]))
            for name, entry in ((name, _as_mapping(entry)) for name, entry in _as_mapping(document["tarballs"]).items())
        }
        return cls(version=str(document["version"]), tarballs=MappingProxyType(tarballs))


def platform_name(system: str, machine: str) -> str:
    return f"{system.lower()}_{_ARCHITECTURES.get(machine.lower(), machine.lower())}"


def install(release: Release, platform_key: str, directory: Path, *, download: Download) -> Installed | Failed:
    tarball: Final = release.tarballs.get(platform_key)
    if tarball is None:
        return Failed(f"Antigravity CLI {release.version} is not pinned for {platform_key}")
    with tempfile.TemporaryDirectory() as staging:
        archive: Final = Path(staging) / "agy.tar.gz"
        refused: Final = download(tarball.url, archive)
        if refused is not None:
            return refused
        digest: Final = _sha256(archive)
        if digest != tarball.sha256:
            return Failed(f"{tarball.url} has SHA-256 {digest}, the pin expects {tarball.sha256}")
        directory.mkdir(parents=True, exist_ok=True)
        installed: Final = directory / INSTALLED_NAME
        with tarfile.open(archive) as opened:
            member: Final = opened.extractfile(_TARBALL_MEMBER) if _TARBALL_MEMBER in opened.getnames() else None
            if member is None:
                return Failed(f"{tarball.url} holds no {_TARBALL_MEMBER} file")
            with member, installed.open("wb") as target:
                shutil.copyfileobj(member, target)
    installed.chmod(0o755)
    return Installed(installed)


def fetch(url: str, destination: Path) -> Failed | None:
    try:
        with (
            cast(BinaryIO, urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT_SECONDS)) as response,
            destination.open("wb") as target,
        ):
            shutil.copyfileobj(response, target)
    except OSError as error:
        return Failed(f"could not download {url}: {error}")
    return None


def _sha256(path: Path) -> str:
    digest: Final = hashlib.sha256()
    with path.open("rb") as opened:
        while chunk := opened.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _as_mapping(raw: object) -> Mapping[str, object]:
    if not isinstance(raw, dict):
        raise TypeError(f"expected a JSON object in the Antigravity CLI pin, got {raw!r}")
    return {str(key): value for key, value in cast(dict[object, object], raw).items()}


def _main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: install_cli.py <directory>", file=sys.stderr)  # noqa: T201  # CLI surface
        return 2
    release: Final = Release.from_json(cast(object, json.loads(RELEASE_FILE.read_text())))
    match install(release, platform_name(platform.system(), platform.machine()), Path(argv[0]), download=fetch):
        case Failed(reason=reason):
            print(f"install_cli: {reason}", file=sys.stderr)  # noqa: T201  # CLI surface
            return 1
        case Installed(path=path):
            print(f"install_cli: installed Antigravity CLI {release.version}", file=sys.stderr)  # noqa: T201  # CLI surface
            print(path)  # noqa: T201  # CLI surface
            return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
