import os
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
    build_wheel as maturin_build_wheel,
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

PACKAGE: Final = Path(__file__).resolve().parent
ROOT: Final = PACKAGE.parents[2]
CHECKOUT_BACKEND: Final = 'build-backend = "build_backend"\nbackend-path = ["."]'


def stage_runtime(stage: Path, rust: str) -> None:
    template: Final = (PACKAGE / "pyproject.toml").read_text()
    manifest: Final = staged_manifest(template, rust)
    version: Final = tomllib.loads(manifest)["project"]["version"]
    (stage / "pyproject.toml").write_text(manifest)
    shutil.copyfile(ROOT / "LICENSE", stage / "LICENSE")
    package: Final = stage / "litellm_runtime"
    package.mkdir()
    shutil.copyfile(PACKAGE / "litellm_runtime/__init__.py", package / "__init__.py")
    (package / "_release.py").write_text(f"version = {version!r}\n")


def build_wheel(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    destination: Final = str(Path(wheel_directory).resolve())
    metadata: Final = str(Path(metadata_directory).resolve()) if metadata_directory else None
    with TemporaryDirectory(prefix="litellm-runtime-") as directory:
        stage_runtime(Path(directory), (ROOT / "litellm/rust").as_posix())
        previous: Final = Path.cwd()
        try:
            os.chdir(directory)
            return maturin_build_wheel(destination, config_settings, metadata)
        finally:
            os.chdir(previous)


def staged_manifest(template: str, rust: str) -> str:
    manifest, _, checkout_only = template.partition("\n[tool.uv]\n")
    if CHECKOUT_BACKEND not in manifest or "\n[" in checkout_only:
        raise SystemExit(
            "Cannot write the source archive manifest. pyproject.toml must keep "
            + CHECKOUT_BACKEND.replace("\n", " directly above ")
            + " and must end with the [tool.uv] table, which the archive leaves out."
        )
    return manifest.replace("../../rust/", f"{rust}/").replace(CHECKOUT_BACKEND, 'build-backend = "maturin"')


def build_sdist(sdist_directory: str, config_settings: Mapping[str, str | list[str]] | None = None) -> str:
    with TemporaryDirectory(prefix="litellm-runtime-") as directory:
        stage: Final = Path(directory)
        stage_runtime(stage, "litellm/rust")
        crates: Final = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "litellm/rust/crates"], cwd=ROOT, text=True
        ).split("\0")
        sources: Final = (
            *(
                (ROOT / name, stage / name)
                for name in (
                    "model_prices_and_context_window.json",
                    "litellm/rust/Cargo.toml",
                    "litellm/rust/Cargo.lock",
                    *filter(None, crates),
                )
            ),
            *((ROOT / "litellm/rust" / name, stage / name) for name in ("rust-toolchain.toml", ".cargo/config.toml")),
        )
        for source, target in sources:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        subprocess.run(
            [sys.executable, "-c", "import sys, maturin; maturin.build_sdist(sys.argv[1])", "dist"],
            cwd=stage,
            check=True,
        )
        (archive,) = (stage / "dist").glob("*.tar.gz")
        shutil.move(archive, Path(sdist_directory) / archive.name)
        return archive.name
