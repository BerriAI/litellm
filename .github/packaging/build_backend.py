from collections.abc import Mapping
from pathlib import Path
from typing import Final

import uv_build
from cli_package import PACKAGE_DIR, map_wheel
from uv_build import (
    build_sdist as build_sdist,
)
from uv_build import (
    get_requires_for_build_editable as get_requires_for_build_editable,
)
from uv_build import (
    get_requires_for_build_sdist as get_requires_for_build_sdist,
)
from uv_build import (
    get_requires_for_build_wheel as get_requires_for_build_wheel,
)
from uv_build import (
    prepare_metadata_for_build_editable as prepare_metadata_for_build_editable,
)
from uv_build import (
    prepare_metadata_for_build_wheel as prepare_metadata_for_build_wheel,
)


def build_wheel(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    filename: Final = uv_build.build_wheel(wheel_directory, config_settings, metadata_directory)
    map_wheel(Path(wheel_directory) / filename)
    return filename


def build_editable(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    filename: Final = uv_build.build_editable(wheel_directory, config_settings, metadata_directory)
    map_wheel(Path(wheel_directory) / filename, source=Path.cwd() / PACKAGE_DIR)
    return filename
