import os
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

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

RUST_TOOLCHAIN: Final = Path(__file__).resolve().parents[2] / "litellm/rust/rust-toolchain.toml"


def _use_pinned_rust_toolchain() -> None:
    os.environ.setdefault("RUSTUP_TOOLCHAIN", tomllib.loads(RUST_TOOLCHAIN.read_text())["toolchain"]["channel"])


def build_wheel(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    _use_pinned_rust_toolchain()
    filename: Final = maturin.build_wheel(wheel_directory, config_settings, metadata_directory)
    map_wheel(Path(wheel_directory) / filename)
    return filename


def build_editable(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    _use_pinned_rust_toolchain()
    filename: Final = maturin.build_editable(wheel_directory, config_settings, metadata_directory)
    map_wheel(Path(wheel_directory) / filename, source=Path(__file__).resolve().parents[2] / PACKAGE_DIR)
    return filename


if __name__ == "__main__":
    build_editable(sys.argv[1])
