"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Final

from litellm._version import WHEEL_VERSION
from litellm._version import version as _sdk_version
from litellm.rust_bridge.configuration import rust
from litellm.rust_bridge.runtime_release import judge, refusal


def _installed_runtime() -> str | None:
    if WHEEL_VERSION is not None and not TYPE_CHECKING:
        try:
            from litellm_runtime._release import version as release
        except ModuleNotFoundError:
            return None
        return release
    try:
        return version("litellm-runtime")
    except PackageNotFoundError:
        return None


if TYPE_CHECKING:
    from . import _rust as _rust
else:
    _refusal: Final = refusal(_sdk_version, judge(_sdk_version, _installed_runtime()))
    if _refusal is not None:
        raise _refusal

    import litellm_runtime._rust

    _rust: Final = import_module("litellm_runtime._rust")
    __path__ = [*litellm_runtime.__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
