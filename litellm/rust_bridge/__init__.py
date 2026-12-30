"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Final

from litellm._version import version as _sdk_version
from litellm.rust_bridge.configuration import rust
from litellm.rust_bridge.runtime_release import judge, refusal, releases_recorded_beside


def _installed_runtime() -> str | None:
    try:
        return version("litellm-runtime")
    except PackageNotFoundError:
        return None


def _sdk_records(package: Path) -> frozenset[str]:
    return releases_recorded_beside(package, "litellm") | releases_recorded_beside(package, "litellm-core")


def _runtime_records() -> frozenset[str]:
    spec: Final = find_spec("litellm_runtime")
    if spec is None or not spec.submodule_search_locations:
        return frozenset()
    return releases_recorded_beside(Path(spec.submodule_search_locations[0]), "litellm-runtime")


if TYPE_CHECKING:
    from . import _rust as _rust
else:
    _refusal: Final = refusal(
        _sdk_version,
        judge(
            _sdk_version,
            _installed_runtime(),
            _sdk_records(Path(__file__).parents[1]),
            _runtime_records(),
            find_spec("litellm_runtime") is not None,
        ),
    )
    if _refusal is not None:
        raise _refusal

    import litellm_runtime._rust

    _rust: Final = import_module("litellm_runtime._rust")
    __path__ = [*litellm_runtime.__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
