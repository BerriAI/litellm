"""Reproduce a default-Windows ``pip install litellm`` to catch the 260-char
MAX_PATH regression that content-filter fixtures keep reintroducing
(#21941, #22039, #29536, #43851). Run in the dev environment after building
the SDK wheel into an empty dist/. For split builds, include the matching
litellm-runtime wheel from the same checkout.

pip writes every wheel entry verbatim under ``site-packages``, so an entry
busts the limit when ``site-packages`` prefix + entry reaches MAX_PATH (260,
which counts the terminating NUL, so 259 visible characters), and its parent
directory busts ``CreateDirectoryW`` at 248. Microsoft Store Python has the
deepest common ``site-packages``: 134 characters plus the profile folder name
(learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation
and the Store install layout, checked 2026-09-30).

The install must go through pip, not uv: uv writes files from Rust, which
switches to extended-length paths on its own and never hits MAX_PATH.
"""

import os
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from packaging.metadata import Metadata
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

if sys.version_info >= (3, 11):
    from typing import assert_never
else:
    from typing_extensions import assert_never

MAX_PATH = 260
MAX_DIRECTORY_PATH = 248
STORE_PYTHON_SITE_PACKAGES = (
    "C:\\Users\\{profile}\\AppData\\Local\\Packages\\PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0"
    "\\LocalCache\\local-packages\\Python312\\site-packages\\"
)
WORST_CASE_PREFIX = len(STORE_PYTHON_SITE_PACKAGES.format(profile="x" * 15))


@dataclass(frozen=True, slots=True)
class Checked:
    wheels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Overlong:
    wheel: str
    paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NotOneWheel:
    pattern: str
    found: int


@dataclass(frozen=True, slots=True)
class MetadataMismatch:
    wheel: str


@dataclass(frozen=True, slots=True)
class LoosePin:
    wheel: str
    expected: Requirement
    declared: tuple[Requirement, ...]


@dataclass(frozen=True, slots=True)
class Unreadable:
    reason: str = field(compare=False)


Rejection = Overlong | NotOneWheel | MetadataMismatch | LoosePin | Unreadable


def busts_windows_limits(entry: str, prefix_len: int = WORST_CASE_PREFIX) -> bool:
    return prefix_len + len(entry) >= MAX_PATH or prefix_len + len(os.path.dirname(entry)) >= MAX_DIRECTORY_PATH


def overlong_install_paths(wheel: Path | str, prefix_len: int = WORST_CASE_PREFIX) -> list[str]:
    with zipfile.ZipFile(wheel) as zf:
        names: Final = zf.namelist()
    return sorted((n for n in names if busts_windows_limits(n, prefix_len)), key=len, reverse=True)


def _deep_venv_dir(parent: str) -> str:
    suffix: Final = len(os.path.join("Lib", "site-packages")) + 2
    return os.path.join(parent, "x" * (WORST_CASE_PREFIX - suffix - len(parent) - 1))


def _run(cmd: list[str]) -> int:
    sys.stdout.write("+ " + subprocess.list2cmdline(cmd) + "\n")
    sys.stdout.flush()
    return subprocess.call(cmd)


def _local_wheel(
    dist: Path, project: str, version: Version | None = None
) -> tuple[Path, Metadata] | NotOneWheel | MetadataMismatch:
    name: Final = project.replace("-", "_")
    pattern: Final = f"{name}-{version}-*.whl" if version else f"{name}-*.whl"
    matches: Final = tuple(dist.glob(pattern))
    if len(matches) != 1:
        return NotOneWheel(pattern, len(matches))

    (wheel,) = matches
    _, release, _, _ = parse_wheel_filename(wheel.name)
    with zipfile.ZipFile(wheel) as archive:
        raw: Final = archive.read(f"{name}-{release}.dist-info/METADATA")
    metadata: Final = Metadata.from_email(raw, validate=False)
    if canonicalize_name(metadata.name) != project or str(metadata.version) != str(release):
        return MetadataMismatch(wheel.name)
    return wheel, metadata


def _local_wheels(dist: Path) -> tuple[Path, ...] | NotOneWheel | MetadataMismatch | LoosePin:
    sdk: Final = _local_wheel(dist, "litellm")
    if not isinstance(sdk, tuple):
        return sdk
    wheel, metadata = sdk
    expected: Final = Requirement(f"litellm-runtime=={metadata.version}")
    declared: Final = tuple(req for req in metadata.requires_dist or () if canonicalize_name(req.name) == expected.name)
    if not declared:
        return (wheel,)
    if declared != (expected,):
        return LoosePin(wheel.name, expected, declared)

    runtime: Final = _local_wheel(dist, expected.name, metadata.version)
    return (wheel, runtime[0]) if isinstance(runtime, tuple) else runtime


def check(dist: Path) -> Checked | Rejection:
    try:
        wheels: Final = _local_wheels(dist)
    except (KeyError, ValueError, zipfile.BadZipFile) as error:
        return Unreadable(str(error))
    if not isinstance(wheels, tuple):
        return wheels
    return next(
        (Overlong(wheel.name, tuple(paths)) for wheel in wheels if (paths := overlong_install_paths(wheel))),
        Checked(tuple(wheel.name for wheel in wheels)),
    )


def _explain(rejection: Rejection) -> str:
    match rejection:
        case Overlong(wheel, paths):
            return "\n".join(
                (
                    f"{len(paths)} path(s) in {wheel} bust the Windows MAX_PATH limit "
                    f"at a {WORST_CASE_PREFIX}-char install prefix (Store Python, 15-char profile name):",
                    *(f"  on-disk {WORST_CASE_PREFIX + len(name):4}  {name}" for name in paths[:15]),
                )
            )
        case NotOneWheel(pattern, found):
            return f"Expected one {pattern} in dist/, found {found}. Build into an empty directory."
        case MetadataMismatch(wheel):
            return f"Package metadata does not match {wheel}."
        case LoosePin(wheel, expected, declared):
            return f"{wheel} must require {expected} unconditionally, found {declared}."
        case Unreadable(reason):
            return f"Cannot read wheel metadata: {reason}"
        case _:
            assert_never(rejection)


def main(argv: list[str], dist: Path = Path("dist")) -> int:
    outcome: Final = check(dist)
    if not isinstance(outcome, Checked):
        sys.stdout.write(f"::error::{_explain(outcome)}\n")
        return 1
    if "--lengths-only" in argv:
        sys.stdout.write(
            f"ok: every path in {', '.join(outcome.wheels)} fits MAX_PATH at a {WORST_CASE_PREFIX}-char prefix\n"
        )
        return 0

    root: Final = Path(Path.cwd().anchor) / "lmwin"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as parent:
        venv: Final = _deep_venv_dir(parent)
        if _run([sys.executable, "-m", "venv", venv]) != 0:
            return 1
        return _check_install(
            os.path.join(venv, "Scripts", "python.exe"), tuple(dist / wheel for wheel in outcome.wheels)
        )


def _check_install(python: str, wheels: tuple[Path, ...]) -> int:
    if _run([python, "-m", "pip", "install", *map(str, wheels)]) != 0:
        sys.stdout.write(f"::error::installing {wheels[0].name} into a deep prefix failed\n")
        return 1
    if _run([python, "-I", "-c", "import litellm; import litellm.types.utils"]) != 0:
        sys.stdout.write("::error::litellm did not import after install (half-unpacked package)\n")
        return 1

    checker: Final = os.path.abspath(os.path.join("tests", "base_sdk_tests", "check_base_sdk_install.py"))
    for rust in ("0", "1"):
        result: Final = subprocess.run(
            [python, "-I", checker, "--profile", "native"],
            env={**os.environ, "LITELLM_RUST": rust, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
            check=False,
        )
        if result.returncode != 0:
            return result.returncode

    sys.stdout.write(f"ok: {wheels[0].name} installs into a worst-case prefix and imports\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
