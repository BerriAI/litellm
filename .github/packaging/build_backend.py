import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import maturin
from cli_package import PACKAGE_DIR, map_wheel
from maturin import (
    build_sdist as build_sdist,
)
from maturin import (
    get_requires_for_build_editable as get_requires_for_build_editable,
)
from maturin import (
    get_requires_for_build_sdist as get_requires_for_build_sdist,
)
from maturin import (
    get_requires_for_build_wheel as get_requires_for_build_wheel,
)
from maturin import (
    prepare_metadata_for_build_editable as prepare_metadata_for_build_editable,
)
from maturin import (
    prepare_metadata_for_build_wheel as prepare_metadata_for_build_wheel,
)

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
_UI_SRC: Final = _REPO_ROOT / "litellm" / "ui" / "litellm-dashboard"
_UI_OUT: Final = _REPO_ROOT / "litellm" / "proxy" / "_experimental" / "out"


def _run(args: list[str], cwd: Path) -> None:
    result: Final = subprocess.run(args, cwd=cwd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{args[0]} exited with code {result.returncode}")


def _build_admin_ui() -> None:
    if (_UI_OUT / "index.html").exists():
        return
    if not (_UI_SRC / "node_modules").exists():
        _run(["npm", "ci"], _UI_SRC)
    _run(["npm", "run", "build"], _UI_SRC)
    npm_out: Final = _UI_SRC / "out"
    if not npm_out.exists():
        raise RuntimeError(f"Expected npm build output at {npm_out} but it was not created")
    _UI_OUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(npm_out, _UI_OUT, dirs_exist_ok=True)


def build_wheel(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    _build_admin_ui()
    filename: Final = maturin.build_wheel(wheel_directory, config_settings, metadata_directory)
    map_wheel(Path(wheel_directory) / filename)
    return filename


def build_editable(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    filename: Final = maturin.build_editable(wheel_directory, config_settings, metadata_directory)
    map_wheel(Path(wheel_directory) / filename, source=Path(__file__).resolve().parents[2] / PACKAGE_DIR)
    return filename


if __name__ == "__main__":
    build_editable(sys.argv[1])
