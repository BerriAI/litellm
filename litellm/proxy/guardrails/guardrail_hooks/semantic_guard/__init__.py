"""
Semantic Guard guardrail — embedding-based prompt injection detection.

Uses semantic-router to match user prompts against known attack patterns.
"""

from typing import TYPE_CHECKING, Final, Optional

from pydantic import TypeAdapter

import litellm
from litellm.constants import (
    DEFAULT_SEMANTIC_GUARD_EMBEDDING_MODEL,
    DEFAULT_SEMANTIC_GUARD_SIMILARITY_THRESHOLD,
)
from litellm.proxy.guardrails.guardrail_hooks.semantic_guard.semantic_guard import (
    SemanticGuardrail,
)
from litellm.types.guardrails import SupportedGuardrailIntegrations

if TYPE_CHECKING:
    from litellm import Router
    from litellm.types.guardrails import Guardrail, LitellmParams


_ROUTE_TEMPLATE_LIST_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_DEFAULT_ROUTE_TEMPLATES: Final[tuple[str, ...]] = ("prompt_injection",)


def _normalize_route_templates(raw: object) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parsed: Final = tuple(item.strip() for item in raw.split(",") if item.strip())
        return parsed or None
    if isinstance(raw, (list, tuple)):
        validated: Final = _ROUTE_TEMPLATE_LIST_ADAPTER.validate_python(raw)
        items: Final = tuple(str(item).strip() for item in validated if str(item).strip())
        return items or None
    return None


def initialize_guardrail(
    litellm_params: "LitellmParams",
    guardrail: "Guardrail",
    llm_router: Optional["Router"] = None,
):
    """
    Initialize the Semantic Guard guardrail.

    Args:
        litellm_params: Guardrail configuration parameters
        guardrail: Guardrail metadata
        llm_router: LiteLLM Router instance (required for embeddings)

    Returns:
        Initialized SemanticGuardrail instance
    """
    guardrail_name: Final = guardrail.get("guardrail_name")
    if not guardrail_name:
        raise ValueError("SemanticGuard: guardrail_name is required")

    if llm_router is None:
        raise ValueError(
            "SemanticGuard requires llm_router for embeddings. Configure a model_list with an embedding model."
        )

    raw_similarity_threshold: Final = getattr(litellm_params, "similarity_threshold", None)
    similarity_threshold: Final = (
        DEFAULT_SEMANTIC_GUARD_SIMILARITY_THRESHOLD if raw_similarity_threshold is None else raw_similarity_threshold
    )
    custom_routes_file: Final = getattr(litellm_params, "custom_routes_file", None)
    custom_routes: Final = getattr(litellm_params, "custom_routes", None)
    normalized_route_templates: Final = _normalize_route_templates(getattr(litellm_params, "route_templates", None))
    route_templates: Final = (
        _DEFAULT_ROUTE_TEMPLATES
        if normalized_route_templates is None and not custom_routes_file and not custom_routes
        else normalized_route_templates
    )

    semantic_guardrail: Final = SemanticGuardrail(
        guardrail_name=guardrail_name,
        llm_router=llm_router,
        embedding_model=getattr(litellm_params, "embedding_model", None) or DEFAULT_SEMANTIC_GUARD_EMBEDDING_MODEL,
        similarity_threshold=similarity_threshold,
        route_templates=route_templates,
        custom_routes_file=custom_routes_file,
        custom_routes=custom_routes,
        on_flagged_action=getattr(litellm_params, "on_flagged_action", None) or "block",
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on or False,
    )

    litellm.logging_callback_manager.add_litellm_callback(semantic_guardrail)

    return semantic_guardrail


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.SEMANTIC_GUARD.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.SEMANTIC_GUARD.value: SemanticGuardrail,
}
