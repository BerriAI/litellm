"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Final

from litellm import _version
from litellm.rust_bridge.configuration import rust
from litellm.rust_bridge.runtime_release import judge, refusal


def _installed_runtime() -> str | None:
    try:
        return version("litellm-runtime")
    except PackageNotFoundError:
        return None


if TYPE_CHECKING:
    from . import _rust as _rust
else:

    def _wheel_runtime() -> str | None:
        try:
            from litellm_runtime._release import version as release
        except ModuleNotFoundError:
            return None
        return release

    _runtime: Final = _wheel_runtime() if _version.WHEEL_VERSION is not None else _installed_runtime()
    _refusal: Final = refusal(_version.version, judge(_version.version, _runtime))
    if _refusal is not None:
        raise _refusal

    import litellm_runtime._rust

    _rust: Final = import_module("litellm_runtime._rust")
    __path__ = [*litellm_runtime.__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
