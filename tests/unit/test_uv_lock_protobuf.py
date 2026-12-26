"""
Static checks that `uv.lock`, which the Docker images install with `uv sync --frozen`,
stays on protobuf 6 with a grpcio-status that matches the pinned grpcio.

grpcio-status is not a direct dependency. It arrives through google-api-core[grpc], so a
single package capping protobuf<6 (google-generativeai and google-cloud-kms 2.x both did)
silently drags it back to an old release, 13 minors behind grpcio, without any pyproject
diff mentioning it.
"""

import os
import sys
from typing import Final

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

REPO_ROOT: Final = os.path.join(os.path.dirname(__file__), "..", "..")


def _locked_versions(name: str) -> tuple[str, ...]:
    with open(os.path.join(REPO_ROOT, "uv.lock"), "rb") as f:
        packages: Final = tomllib.load(f)["package"]
    return tuple(package["version"] for package in packages if package["name"] == name)


def _major_minor(version: str) -> tuple[int, int]:
    major, minor, *_ = version.split(".")
    return int(major), int(minor)


def test_lock_resolves_a_single_protobuf_6_release():
    versions: Final = _locked_versions("protobuf")
    assert len(versions) == 1, f"expected one protobuf resolution across all Python markers, got {versions}"
    assert _major_minor(versions[0]) >= (6, 33), (
        f"uv.lock resolves protobuf {versions[0]}, so a dependency is capping protobuf<6 again"
    )


def test_lock_keeps_grpcio_status_in_step_with_grpcio():
    grpcio: Final = _locked_versions("grpcio")
    grpcio_status: Final = _locked_versions("grpcio-status")
    assert len(grpcio) == 1, f"expected one grpcio resolution, got {grpcio}"
    assert len(grpcio_status) == 1, f"expected one grpcio-status resolution, got {grpcio_status}"
    assert _major_minor(grpcio_status[0]) == _major_minor(grpcio[0]), (
        f"grpcio-status {grpcio_status[0]} does not match grpcio {grpcio[0]}, "
        "which usually means a dependency is holding protobuf below what newer grpcio-status needs"
    )
