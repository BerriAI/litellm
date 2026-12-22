"""Which Decisions calls Python serves because Rust would answer them differently."""

from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import Final

from pydantic import ValidationError

from litellm.decisions.call import (
    DecisionsTarget,
    decisions_outbound_headers,
    get_decisions_provider_config,
)
from litellm.decisions.google_format import GOOGLE_REQUEST_KEY
from litellm.decisions.native_body import is_system_one, native_body
from litellm.llms.strands_decider.decisions.transformation import agentcore_runtime
from litellm.rust_bridge import _rust, detectors
from litellm.rust_bridge.api_base import is_unsendable_api_base
from litellm.rust_bridge.catalog import Feature
from litellm.rust_bridge.public_call import NativeCall, optional_str
from litellm.secret_managers.main import (
    _should_read_secret_from_secret_manager,  # pyright: ignore[reportPrivateUsage]  # canonical resolver is private
)


def provider_resolution(target: DecisionsTarget, request: NativeCall) -> bool:
    """Rust reads the model as another provider's, or does not serve it."""
    served: Final = _rust.decisions_resolve(
        str(request.resolved["model"]), optional_str(request.resolved.get("custom_llm_provider"))
    )
    return served != (target.custom_llm_provider, target.model)


def unreadable_body(target: DecisionsTarget, request: NativeCall) -> bool:
    """Python words the refusal of an invalid body or header, or drops the part that breaks a rule."""
    try:
        _ = decisions_outbound_headers(
            request.resolved.get("extra_headers"), target.custom_llm_provider, request.resolved
        )
    except ValidationError:
        return True
    return not _rust.decisions_reads_body(
        is_system_one(request.resolved),
        native_body(request.resolved),
        str(request.resolved["model"]),
        optional_str(request.resolved.get("custom_llm_provider")),
    )


def unsendable_api_base(target: DecisionsTarget, _request: NativeCall) -> bool:
    """The native URL parser could read another host out of the base than Python does, and send it the key.

    A base a secret manager supplies is left to Rust, which refuses one it cannot send, since reading it here would
    hold the caller's event loop."""
    if not target.api_base and _should_read_secret_from_secret_manager():
        return False
    config: Final = get_decisions_provider_config(target.model, target.custom_llm_provider)
    api_base: Final = config.resolve_api_base(target.api_base)
    if target.custom_llm_provider == "strands_decider" and api_base is not None and agentcore_runtime(api_base):
        return False
    return is_unsendable_api_base(api_base)


def google_request(request: NativeCall) -> bool:
    """Python sends the caller's own Google body, and names the parts of it another provider cannot take."""
    return request.resolved.get(GOOGLE_REQUEST_KEY) is not None


def timeout_variants(request: NativeCall) -> bool:
    """Python's client reads phase timeouts, and a timeout that is not a positive number of seconds."""
    timeout: Final = request.resolved.get("timeout")
    return detectors.timeout_variants(request) or (
        timeout is not None and not (isinstance(timeout, int | float) and timeout > 0)
    )


def features(target: DecisionsTarget) -> detectors.Detectors:
    return MappingProxyType(
        {
            Feature.TIMEOUT_VARIANTS: timeout_variants,
            Feature.TLS_POLICY: detectors.tls_policy,
            Feature.PROVIDER_RESOLUTION: partial(provider_resolution, target),
            Feature.UNREADABLE_BODY: partial(unreadable_body, target),
            Feature.UNSENDABLE_API_BASE: partial(unsendable_api_base, target),
            Feature.GOOGLE_REQUEST: google_request,
        }
    )
