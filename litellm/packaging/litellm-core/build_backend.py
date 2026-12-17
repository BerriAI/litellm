import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

PACKAGE: Final = Path(__file__).resolve().parent
ROOT: Final = PACKAGE.parents[2]
sys.path.insert(0, str(PACKAGE.parent))

from staging import stage_standalone_distribution


def build_from_staged_sources(hook: str, pattern: str, directory: str) -> str:
    with TemporaryDirectory(prefix="litellm-core-") as temporary:
        stage: Final = Path(temporary) / "source"
        built: Final = Path(temporary) / "built"
        stage_standalone_distribution(ROOT, stage, package="litellm-core")
        built.mkdir()
        subprocess.run(
            [sys.executable, "-c", f"import sys, uv_build; uv_build.{hook}(sys.argv[1])", str(built)],
            cwd=stage,
            check=True,
        )
        (distribution,) = built.glob(pattern)
        shutil.move(distribution, Path(directory) / distribution.name)
        return distribution.name


def build_sdist(sdist_directory: str, config_settings: Mapping[str, str | list[str]] | None = None) -> str:
    return build_from_staged_sources("build_sdist", "*.tar.gz", sdist_directory)


def build_wheel(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    return build_from_staged_sources("build_wheel", "*.whl", wheel_directory)
