"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution, distributions, version
from importlib.util import find_spec
from typing import TYPE_CHECKING, Final

from litellm._version import version as _sdk_version
from litellm.rust_bridge.configuration import rust
from litellm.rust_bridge.runtime_release import NoRuntime, OtherRelease, Verdict, judge, judge_again, refusal


def _installed_runtime() -> str | None:
    try:
        return version("litellm-runtime")
    except PackageNotFoundError:
        return None


def _releases_beside(name: str) -> frozenset[str]:
    try:
        home: Final = str(distribution(name).locate_file(""))
    except PackageNotFoundError:
        return frozenset()
    return frozenset(release.version for release in distributions(name=name, path=[home]))


def _verdict() -> Verdict:
    first: Final = judge(_sdk_version, _installed_runtime())
    if not isinstance(first, (NoRuntime, OtherRelease)):
        return first
    return judge_again(
        first,
        importable=find_spec("litellm_runtime") is not None,
        sdk_beside=_releases_beside("litellm") | _releases_beside("litellm-core"),
        runtime_beside=_releases_beside("litellm-runtime"),
    )


if TYPE_CHECKING:
    from . import _rust as _rust
else:
    _refusal: Final = refusal(_sdk_version, _verdict())
    if _refusal is not None:
        raise _refusal

    import litellm_runtime._rust

    _rust: Final = import_module("litellm_runtime._rust")
    __path__ = [*litellm_runtime.__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
