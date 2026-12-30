import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from zipfile import ZipFile

sdk, wheels = sys.argv[1:]
(wheel,) = Path(wheels).glob("litellm_runtime-*.whl")
runtime: Final = wheel.name.split("-")[1]

with TemporaryDirectory() as directory:
    shutil.copytree(
        distribution("litellm-runtime").locate_file("litellm_runtime"),
        Path(directory) / "litellm_runtime",
        ignore=shutil.ignore_patterns("_rust.*"),
    )
    with ZipFile(wheel) as archive:
        for member in archive.namelist():
            if member.startswith("litellm_runtime/_rust."):
                archive.extract(member, directory)
    sys.path.insert(0, directory)  # test-quality-ok: shadow only the binary and retain the installed metadata
    try:
        from litellm._version import version
    except ImportError as error:
        repair: Final = f"python -m pip install --force-reinstall litellm-runtime==={sdk}"
        if str(error) != f"Incompatible litellm-runtime {runtime}. Run '{repair}'.":
            raise
    else:
        raise AssertionError(f"SDK {version} accepted runtime {runtime} with stale matching metadata")
    assert "litellm.rust_bridge._rust" not in sys.modules
