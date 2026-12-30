import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from zipfile import ZipFile

sdk, wheels = sys.argv[1:]
(wheel,) = Path(wheels).glob("litellm_runtime-*.whl")
runtime: Final = wheel.name.split("-")[1]

with TemporaryDirectory() as directory:
    with ZipFile(wheel) as archive:
        for member in archive.namelist():
            if member.startswith("litellm_runtime/"):
                archive.extract(member, directory)
    sys.path.insert(0, directory)  # test-quality-ok: shadow only the runtime package and retain its stale metadata
    try:
        from litellm._version import version
    except ImportError as error:
        if (
            str(error)
            != f"Incompatible litellm-runtime {runtime}. Run 'python -m pip install litellm-runtime==={sdk}'."
        ):
            raise
    else:
        raise AssertionError(f"SDK {version} accepted runtime {runtime} with stale matching metadata")
    assert "litellm_runtime._rust" not in sys.modules
