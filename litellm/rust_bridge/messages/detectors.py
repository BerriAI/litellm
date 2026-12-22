from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.rust_bridge.catalog import Feature
from litellm.rust_bridge.detectors import Detector
from litellm.rust_bridge.public_call import NativeCall


def names_github_copilot_session(request: Mapping[str, object]) -> bool:
    """``utils.wrapper_async`` attaches a session for these before the Python handler runs."""
    return any(
        value is not None
        for name, value in request.items()
        if name == "litellm_credential_name" or name.startswith("github_copilot_")
    )


def github_copilot_session(request: NativeCall) -> bool:
    return names_github_copilot_session(request.resolved)


PYTHON_SERVED: Final[Mapping[Feature, Detector]] = MappingProxyType(
    {Feature.GITHUB_COPILOT_SESSION: github_copilot_session}
)
"""Features whose calls Python serves for a provider that otherwise runs only on Rust."""
