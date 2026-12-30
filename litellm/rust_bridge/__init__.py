"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING, Final

from litellm.rust_bridge.configuration import rust
from litellm.rust_bridge.runtime_release import check_runtime

if TYPE_CHECKING:
    from . import _rust as _rust
else:

    def _wheel_runtime() -> str | None:
        try:
            from litellm_runtime._release import version as release
        except ModuleNotFoundError:
            return None
        return release

    _refusal: Final = check_runtime(_wheel_runtime())
    if _refusal is not None:
        raise _refusal

    import litellm_runtime._rust

    _rust: Final = import_module("litellm_runtime._rust")
    __path__ = [*litellm_runtime.__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
