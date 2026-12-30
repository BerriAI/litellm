"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING, Final

from litellm._version import Release, WheelRelease, installed_release, release
from litellm.rust_bridge.configuration import rust
from litellm.rust_bridge.runtime_release import refusal

if TYPE_CHECKING:
    from . import _rust as _rust
else:

    def _runtime_release() -> Release | None:
        try:
            from litellm_runtime._release import version as runtime_version
        except ModuleNotFoundError as error:
            return None if error.name == "litellm_runtime" else installed_release("litellm-runtime")
        return WheelRelease(runtime_version)

    _refusal: Final = refusal(release, _runtime_release())
    if _refusal is not None:
        raise _refusal

    import litellm_runtime._rust

    _rust: Final = import_module("litellm_runtime._rust")
    __path__ = [*litellm_runtime.__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
