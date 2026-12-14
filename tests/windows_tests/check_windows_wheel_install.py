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
from pathlib import Path
from typing import Final

from packaging.metadata import Metadata
from packaging.utils import canonicalize_name, parse_wheel_filename

MAX_PATH = 260
MAX_DIRECTORY_PATH = 248
STORE_PYTHON_SITE_PACKAGES = (
    "C:\\Users\\{profile}\\AppData\\Local\\Packages\\PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0"
    "\\LocalCache\\local-packages\\Python312\\site-packages\\"
)
WORST_CASE_PREFIX = len(STORE_PYTHON_SITE_PACKAGES.format(profile="x" * 15))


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


def _metadata(wheel: Path) -> Metadata:
    name, version, _, _ = parse_wheel_filename(wheel.name)
    with zipfile.ZipFile(wheel) as archive:
        raw: Final = archive.read(f"{name.replace('-', '_')}-{version}.dist-info/METADATA")
    return Metadata.from_email(raw, validate=False)


def _local_wheels() -> tuple[Path, ...] | str:
    dist: Final = Path("dist")
    sdks: Final = tuple(dist.glob("litellm-*.whl"))
    if len(sdks) != 1:
        return f"Expected one litellm SDK wheel in dist/, found {len(sdks)}. Build into an empty directory."

    sdk: Final = sdks[0]
    metadata: Final = _metadata(sdk)
    version: Final = str(metadata.version)
    if canonicalize_name(metadata.name) != "litellm" or not sdk.name.startswith(f"litellm-{version}-"):
        return f"SDK metadata does not match {sdk.name}."
    pins: Final = tuple(req for req in metadata.requires_dist or () if canonicalize_name(req.name) == "litellm-runtime")
    if not pins:
        return (sdk,)
    if len(pins) != 1 or pins[0].marker is not None or str(pins[0].specifier) != f"=={version}":
        return f"{sdk.name} must require litellm-runtime=={version} unconditionally, found {pins}."

    runtimes: Final = tuple(dist.glob(f"litellm_runtime-{version}-*.whl"))
    if len(runtimes) != 1:
        return f"Expected one local litellm-runtime=={version} wheel in dist/, found {len(runtimes)}."
    runtime: Final = _metadata(runtimes[0])
    if canonicalize_name(runtime.name) != "litellm-runtime" or str(runtime.version) != version:
        return f"Runtime metadata does not match {runtimes[0].name}."
    return sdk, runtimes[0]


def main(argv: list[str]) -> int:
    try:
        wheels: Final = _local_wheels()
    except (KeyError, ValueError, zipfile.BadZipFile) as error:
        sys.stdout.write(f"::error::Cannot read wheel metadata: {error}\n")
        return 1
    if isinstance(wheels, str):
        sys.stdout.write(f"::error::{wheels}\n")
        return 1

    for wheel in wheels:
        offenders: Final = overlong_install_paths(wheel)
        if offenders:
            sys.stdout.write(
                f"::error::{len(offenders)} path(s) in {wheel.name} bust the Windows MAX_PATH limit "
                f"at a {WORST_CASE_PREFIX}-char install prefix (Store Python, 15-char profile name):\n"
            )
            for name in offenders[:15]:
                sys.stdout.write(f"  on-disk {WORST_CASE_PREFIX + len(name):4}  {name}\n")
            return 1
    if "--lengths-only" in argv:
        sys.stdout.write(
            f"ok: every path in {', '.join(w.name for w in wheels)} fits MAX_PATH at a {WORST_CASE_PREFIX}-char prefix\n"
        )
        return 0

    root: Final = Path(Path.cwd().anchor) / "lmwin"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as parent:
        venv: Final = _deep_venv_dir(parent)
        if _run([sys.executable, "-m", "venv", venv]) != 0:
            return 1
        return _check_install(os.path.join(venv, "Scripts", "python.exe"), wheels)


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
