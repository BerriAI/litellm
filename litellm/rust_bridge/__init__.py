"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Final

from litellm._version import version as _sdk_version
from litellm.rust_bridge.configuration import rust
from litellm.rust_bridge.runtime_release import judge, refusal, release_on_disk


def _installed_runtime() -> str | None:
    try:
        return version("litellm-runtime")
    except PackageNotFoundError:
        return None


def _sdk_on_disk() -> str:
    package: Final = Path(__file__).parents[1]
    return release_on_disk(package, "litellm") or release_on_disk(package, "litellm-core") or _sdk_version


def _runtime_on_disk() -> str | None:
    spec: Final = find_spec("litellm_runtime")
    if spec is None or not spec.submodule_search_locations:
        return _installed_runtime()
    return release_on_disk(Path(spec.submodule_search_locations[0]), "litellm-runtime") or _installed_runtime()


if TYPE_CHECKING:
    from . import _rust as _rust
else:
    _sdk: Final = _sdk_on_disk()
    _refusal: Final = refusal(_sdk, judge(_sdk, _runtime_on_disk(), find_spec("litellm_runtime") is not None))
    if _refusal is not None:
        raise _refusal

    import litellm_runtime._rust

    _rust: Final = import_module("litellm_runtime._rust")
    __path__ = [*litellm_runtime.__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
