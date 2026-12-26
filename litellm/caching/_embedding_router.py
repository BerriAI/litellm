"""Shared selection of the embedding path for semantic caches.

Both the Redis and qdrant semantic caches need the same decision: when the
configured embedding model is a proxy Router deployment, embeddings must run
through the Router so per-deployment auth (e.g. Bedrock aws_role_name) is
applied. Otherwise fall back to a direct litellm embedding call.

This module is dependency-injected: callers pass the proxy ``llm_router`` and
``llm_model_list`` in, so the decision logic is unit-testable without importing
``litellm.proxy.proxy_server``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

import litellm
from litellm.constants import (
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    KUBERNETES_POD_ROUTING_KEY,
    SEMANTIC_CACHE_EMBEDDING_MARKER,
    SEMANTIC_CACHE_EMBEDDING_MARKER_METADATA_KEY,
    SEMANTIC_CACHE_EMBEDDING_METADATA_KEY,
    SEMANTIC_CACHE_EMBEDDING_TIMEOUT_SECONDS,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.initialize_dynamic_callback_params import initialize_standard_callback_dynamic_params
from litellm.litellm_core_utils.internal_call_metadata import (
    IO_TOKEN_RESERVATION_KEYS,
    MODEL_ACCESS_GROUP_METADATA_KEY,
    SOCKET_TURN_CAPACITY_RESERVATION_ID_KEY,
    SOCKET_TURN_TPM_RESERVATION_ID_KEY,
    without_budget_reservation,
)
from litellm.types.utils import SEMANTIC_CACHE_EMBEDDING_CALL_ORIGIN, StandardCallbackDynamicParams

if TYPE_CHECKING:
    from litellm.router import Router

_LOGGING_SETTINGS: Final = TypeAdapter(StandardCallbackDynamicParams)
_PARENT_CALL_RESERVATION_KEYS: Final = IO_TOKEN_RESERVATION_KEYS | {
    SOCKET_TURN_TPM_RESERVATION_ID_KEY,
    SOCKET_TURN_CAPACITY_RESERVATION_ID_KEY,
}
_PARENT_DEPLOYMENT_KEYS: Final = frozenset(
    {
        "model_group",
        "model_group_alias",
        "original_model_group",
        "deployment",
        "model_info",
        "api_base",
        "deployment_model_name",
        KUBERNETES_POD_ROUTING_KEY,
    }
)
_PARENT_ACCESS_GROUP_KEYS: Final = frozenset({MODEL_ACCESS_GROUP_METADATA_KEY})
_PARENT_GUARDRAIL_RESULT_KEYS: Final = frozenset({"standard_logging_guardrail_information", "applied_guardrails"})
_PARENT_LOGGING_RECORD_ID_KEYS: Final = frozenset(
    {"generation_id", "id", "run_id", "parent_run_id", "dotted_order", "span_id", "step_id", "gcs_log_id"}
)
_PARENT_TRACE_UPDATE_KEYS: Final = frozenset({"update_trace_keys"})
_PARENT_ROUTING_DECISION_KEYS: Final = frozenset(
    {"routing_decision", "autorouter_savings", "autorouter_savings_estimate"}
)
_PARENT_CALL_ONLY_KEYS: Final = (
    _PARENT_CALL_RESERVATION_KEYS
    | _PARENT_DEPLOYMENT_KEYS
    | _PARENT_ACCESS_GROUP_KEYS
    | _PARENT_GUARDRAIL_RESULT_KEYS
    | _PARENT_LOGGING_RECORD_ID_KEYS
    | _PARENT_TRACE_UPDATE_KEYS
    | _PARENT_ROUTING_DECISION_KEYS
)


def resolve_embedding_router(
    embedding_model: str,
    llm_router: Router | None,
    llm_model_list: Sequence[Mapping[str, object]] | None,
) -> Router | None:
    """Return ``llm_router`` iff it serves ``embedding_model`` as a deployment."""
    if llm_router is None:
        return None
    router_model_names: Final[Sequence[object]] = (
        [m["model_name"] for m in llm_model_list if "model_name" in m] if llm_model_list is not None else []
    )
    if embedding_model in router_model_names:
        return llm_router
    return None


def _proxy_stamped_metadata(request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    litellm_metadata: Final = as_str_mapping(request_kwargs.get("litellm_metadata"))
    if litellm_metadata is not None and "user_api_key_auth" in litellm_metadata:
        return litellm_metadata
    return as_str_mapping(request_kwargs.get("metadata")) or {}


def _auth_without_matched_access_groups(auth: object) -> object:
    auth_fields: Final = as_str_mapping(auth)
    if auth_fields is not None:
        return {k: v for k, v in auth_fields.items() if k != "matched_model_access_groups"}
    model_copy: Final[object] = getattr(auth, "model_copy", None)
    if getattr(auth, "matched_model_access_groups", None) is None or not callable(model_copy):
        return auth
    return model_copy(update={"matched_model_access_groups": None})


def build_router_embedding_metadata(request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    """The proxy-stamped request metadata minus the parent call's reservations, deployment, matched access
    groups, guardrail results, logging record ids and routing decision, marked as the request's own cache
    embedding sub-call.

    ``/v1/messages`` and ``/v1/responses`` stamp ``litellm_metadata`` and leave ``metadata`` to the caller.
    """
    forwarded: Final = without_budget_reservation(_proxy_stamped_metadata(request_kwargs))
    return {
        k: _auth_without_matched_access_groups(v) if k == "user_api_key_auth" else v
        for k, v in forwarded.items()
        if k not in _PARENT_CALL_ONLY_KEYS
    } | {
        SEMANTIC_CACHE_EMBEDDING_METADATA_KEY: True,
        SEMANTIC_CACHE_EMBEDDING_MARKER_METADATA_KEY: SEMANTIC_CACHE_EMBEDDING_MARKER,
        INTERNAL_CALL_ORIGIN_METADATA_KEY: SEMANTIC_CACHE_EMBEDDING_CALL_ORIGIN,
    }


def build_embedding_logging_params(request_kwargs: Mapping[str, object]) -> StandardCallbackDynamicParams:
    """The request's own logging settings that litellm consumes, so the cache embedding logs where and how its
    request does. Validation drops the supported settings litellm does not own, which would reach the provider."""
    return _LOGGING_SETTINGS.validate_python(initialize_standard_callback_dynamic_params(dict(request_kwargs)))


def resolve_embedding_max_input_tokens(
    configured_max_input_tokens: int | None,
    embedding_model: str,
    router: Router | None,
) -> int | None:
    """Explicit cache setting first, else the Router deployment's configured ``max_input_tokens``."""
    if configured_max_input_tokens is not None:
        return configured_max_input_tokens
    if router is None:
        return None
    deployment_max_input_tokens, _ = router.registry().group(embedding_model, field="token_limits")
    return deployment_max_input_tokens


def resolve_embedding_timeout(configured_timeout: float | None) -> float:
    """Explicit cache setting first, else the short semantic-cache default."""
    if configured_timeout is not None:
        return configured_timeout
    return SEMANTIC_CACHE_EMBEDDING_TIMEOUT_SECONDS


def truncate_embedding_input(prompt: str, embedding_model: str, max_input_tokens: int | None) -> str:
    """Keep only the first ``max_input_tokens`` tokens of ``prompt`` for the embedding call."""
    if max_input_tokens is None:
        return prompt
    tokens: Final[Sequence[int]] = litellm.encode(model=embedding_model, text=prompt)
    if len(tokens) <= max_input_tokens:
        return prompt
    truncated: Final[str] = litellm.decode(model=embedding_model, tokens=tokens[:max_input_tokens])
    return truncated
