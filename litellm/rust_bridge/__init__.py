"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Final

from litellm._version import version as _sdk_version
from litellm.rust_bridge.configuration import rust
from litellm.rust_bridge.runtime_release import checked_runtime


def _load_runtime() -> ModuleType | None:
    try:
        return import_module("litellm_runtime._rust")
    except ModuleNotFoundError as error:
        if error.name not in ("litellm_runtime", "litellm_runtime._rust"):
            raise
        return None


if TYPE_CHECKING:
    from . import _rust as _rust
else:
    _checked: Final = checked_runtime(_sdk_version, _load_runtime())
    if isinstance(_checked, ImportError):
        raise _checked

    import litellm_runtime._rust

    _rust: Final = _checked
    __path__ = [*litellm_runtime.__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
