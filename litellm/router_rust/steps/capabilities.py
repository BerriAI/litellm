"""
What a request needs from the deployment that serves it, as the names the Rust core's
``lacks_capabilities`` stage carries.

A name is a cost map flag, such as ``supports_persistent_reasoning``, or ``anthropic-beta:`` followed
by the comma-separated betas, any one of which carries a Messages feature the request uses. A beta
the request only sends, without using a feature it gates, narrows nothing, so clients that send a
fixed set of betas on every call keep load balancing.
"""

from collections.abc import Mapping
from itertools import product
from typing import Final

from litellm._logging import verbose_router_logger
from litellm.anthropic_beta_gated_fields import BETA_GATED_FIELDS, FALLBACKS, strip_beta_gated_request_fields
from litellm.anthropic_beta_headers_manager import read_beta_headers_config_without_fetching
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.reasoning_effort_utils import requests_persistent_reasoning
from litellm.llms.anthropic.messages.native.utils import provider_messages_config
from litellm.router_rust.steps.precall import capability_model_and_provider, declares_no_support
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES
from litellm.types.router import GenericLiteLLMParams

ANTHROPIC_BETA_CAPABILITY: Final = "anthropic-beta:"
MESSAGES_HANDLERS: Final = frozenset({"anthropic_messages", "aanthropic_messages"})

_PERSISTENT_REASONING_FIELDS: Final = ("reasoning", "reasoning_effort")
_MESSAGE_THREADS: Final = (ANTHROPIC_BETA_HEADER_VALUES.MESSAGE_THREADS_2026_08_12.value,)


def requested_capabilities(request: Mapping[str, object], handler: str | None) -> tuple[str, ...]:
    """Chat Completions asks for persistent reasoning in ``reasoning_effort`` and Responses in
    ``reasoning``, either one at the top level or in ``extra_body``. Only a Messages ``handler``
    asks for betas."""
    features: Final = _messages_features(request) if handler in MESSAGES_HANDLERS else ()
    return (
        *_persistent_reasoning(request),
        *(ANTHROPIC_BETA_CAPABILITY + ",".join(betas) for betas in features),
    )


def _persistent_reasoning(request: Mapping[str, object]) -> tuple[str, ...]:
    bodies: Final = (request, as_str_mapping(request.get("extra_body")) or {})
    persistent: Final = any(
        requests_persistent_reasoning(body.get(field)) for body, field in product(bodies, _PERSISTENT_REASONING_FIELDS)
    )
    return ("supports_persistent_reasoning",) if persistent else ()


def _betas_unlocking(field: str) -> tuple[str, ...]:
    return tuple(sorted(beta for beta, fields in BETA_GATED_FIELDS.items() if field in fields))


def _messages_features(request: Mapping[str, object]) -> tuple[tuple[str, ...], ...]:
    """For each beta-gated feature the request uses, the betas that carry it: ``thread``, and every
    field a provider leg sending none of the betas would strip. The router reads a request's
    ``fallbacks`` as its own, so they never name the server-side fallback feature here."""
    gated: Final = strip_beta_gated_request_fields(request, frozenset(), drop_params=True).stripped
    unlocking: Final = (_betas_unlocking(field) for field in gated if field != FALLBACKS)
    threads: Final = (_MESSAGE_THREADS,) if request.get("thread") is not None else ()
    return tuple(sorted(frozenset((*threads, *(betas for betas in unlocking if betas)))))


def lacks_capability(deployment: Mapping[str, object], group: str, capability: str) -> bool:
    betas: Final = capability.removeprefix(ANTHROPIC_BETA_CAPABILITY)
    if betas == capability:
        return declares_no_support(deployment, group, capability)
    return not any(_forwards_anthropic_beta(deployment, group, beta) for beta in betas.split(","))


def _forwards_anthropic_beta(deployment: Mapping[str, object], group: str, beta: str) -> bool:
    """The deployment's Messages config keeps ``beta`` on the request it sends. A deployment with no
    Messages config, or one whose provider does not resolve, is not narrowed."""
    params: Final = as_str_mapping(deployment.get("litellm_params"))
    if not params:
        return True
    try:
        model, provider = capability_model_and_provider(params, group)
    except Exception as e:  # noqa: BLE001  # best-effort filter: an unresolvable provider must not narrow the request
        verbose_router_logger.debug("capabilities: keeping deployment for model=%s beta=%s. Got - %s", group, beta, e)
        return True
    api_base: Final = params.get("api_base")
    config: Final = provider_messages_config(model, provider, api_base if isinstance(api_base, str) else None)
    if config is None:
        return True
    litellm_params: Final = GenericLiteLLMParams(**{**params, "model_info": deployment.get("model_info")})
    return read_beta_headers_config_without_fetching(
        lambda: config.forwards_anthropic_beta(beta, model, litellm_params)
    )


__all__ = ["ANTHROPIC_BETA_CAPABILITY", "MESSAGES_HANDLERS", "lacks_capability", "requested_capabilities"]
