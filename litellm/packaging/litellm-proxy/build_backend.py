import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

from maturin import (
    build_editable as build_editable,
)
from maturin import (
    build_wheel as build_wheel,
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

PACKAGE: Final = Path(__file__).resolve().parent
ROOT: Final = PACKAGE.parents[2]
sys.path.insert(0, str(PACKAGE.parent))

from staging import stage_standalone_distribution


def build_sdist(sdist_directory: str, config_settings: Mapping[str, str | list[str]] | None = None) -> str:
    with TemporaryDirectory(prefix="litellm-proxy-") as temporary:
        stage: Final = Path(temporary)
        stage_standalone_distribution(ROOT, stage, package="litellm-proxy")
        subprocess.run(
            [sys.executable, "-c", "import sys, maturin; maturin.build_sdist(sys.argv[1])", "dist"],
            cwd=stage,
            check=True,
        )
        (archive,) = (stage / "dist").glob("*.tar.gz")
        shutil.move(archive, Path(sdist_directory) / archive.name)
        return archive.name
