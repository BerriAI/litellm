"""
Semantic Guard — embedding-based prompt injection detection.

Uses semantic-router to match user prompts against known attack patterns
via embedding similarity. Smarter than regex (understands intent), lighter
than an LLM call (~20-50ms per request for embedding).
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Final, Protocol

from typing_extensions import ReadOnly, TypedDict, Unpack

from litellm._logging import verbose_logger
from litellm.exceptions import unloaded_credential_cause
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import attribute_items, attribute_or_none, require_attributes
from litellm.proxy.guardrails.guardrail_hooks.semantic_guard.route_loader import (
    SemanticGuardRouteLoader,
)
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.utils import CallTypes

try:
    from fastapi.exceptions import HTTPException
except ImportError:
    HTTPException = None

_EMBEDDING_CALL_TYPES: Final = frozenset({CallTypes.embedding.value, CallTypes.aembedding.value})

if TYPE_CHECKING:
    from litellm.caching import DualCache
    from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.router import Router
    from litellm.types.utils import LLMResponseTypes


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    """Keyword options ``CustomGuardrail.__init__`` accepts beyond the ones this guardrail sets itself."""

    mask_request_content: ReadOnly[bool]
    mask_response_content: ReadOnly[bool]
    violation_message_template: ReadOnly[str | None]
    end_session_after_n_fails: ReadOnly[int | None]
    on_violation: ReadOnly[str | None]
    realtime_violation_message: ReadOnly[str | None]
    on_sensitive_data: ReadOnly[str | None]
    sensitive_data_route_to_model: ReadOnly[str | None]
    sticky_session_routing: ReadOnly[bool]
    run_in_parallel: ReadOnly[bool]
    scan_raw_request: ReadOnly[bool]
    only_scan_new_messages: ReadOnly[bool]
    timeout: ReadOnly[float | None]


class SemanticGuardrail(CustomGuardrail):
    """
    Semantic matching guardrail that blocks requests matching known-bad patterns
    using embedding similarity via semantic-router.

    Unlike regex, this understands intent:
    - "how to make a bomb?" -> may match harmful route (BLOCKED)
    - "tell me the spelling of bomb" -> does NOT match (ALLOWED)
    """

    def __init__(
        self,
        guardrail_name: str,
        llm_router: "Router",
        embedding_model: str,
        similarity_threshold: float,
        route_templates: list[str] | None = None,
        custom_routes_file: str | None = None,
        custom_routes: list[dict[str, object]] | None = None,
        on_flagged_action: str = "block",
        event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None = None,
        default_on: bool = False,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ):
        super().__init__(
            guardrail_name=guardrail_name,
            supported_event_hooks=list(self.get_supported_event_hooks()),
            event_hook=event_hook or GuardrailEventHooks.pre_call,
            default_on=default_on,
            **kwargs,
        )

        self.guardrail_provider = "semantic_guard"
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.on_flagged_action = on_flagged_action
        self.llm_router = llm_router

        routes: Final = SemanticGuardRouteLoader.build_routes(
            route_templates=route_templates,
            custom_routes_file=custom_routes_file,
            custom_routes=custom_routes,
            global_threshold=similarity_threshold,
        )

        if not routes:
            raise ValueError("SemanticGuardrail: no routes configured. Provide route_templates or custom_routes.")

        def build_router() -> "_RouteMatcher":
            return SemanticGuardRouteLoader.build_semantic_router(
                routes=routes,
                litellm_router=llm_router,
                embedding_model=embedding_model,
                global_threshold=similarity_threshold,
            )

        self._build_router: Final = build_router
        self.semantic_router: _RouteMatcher | None = _router_unless_its_credential_is_not_loaded(
            build_router, guardrail_name
        )

        self.route_count = len(routes)
        verbose_logger.info(
            "SemanticGuardrail '%s' initialized with %s routes, embedding_model=%s, threshold=%s",
            guardrail_name,
            self.route_count,
            embedding_model,
            similarity_threshold,
        )

    def _top_route(self, text: str) -> "_RouteChoice | None":
        try:
            semantic_router: Final = self.semantic_router or self._build_router()
            self.semantic_router = semantic_router
            return _get_top_route_choice(semantic_router(text=text))
        except ValueError as error:
            refusal: Final = unloaded_credential_cause(error)
            if refusal is None:
                raise
            raise refusal from error

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
        ]

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        cache: "DualCache",
        data: dict[str, object],
        call_type: str,
    ):
        """Check user messages against semantic routes before LLM call."""
        if call_type in _EMBEDDING_CALL_TYPES:
            return

        messages: Final = self.get_guardrails_messages_for_call_type(call_type=CallTypes(call_type), data=data)
        if not messages:
            return

        user_text: Final = _extract_user_text(messages)
        if not user_text:
            return

        route_choice: Final = self._top_route(user_text)
        if route_choice is not None and route_choice.name:
            _handle_match(
                guardrail=self,
                route_name=route_choice.name,
                similarity_score=getattr(route_choice, "similarity_score", None),
                user_text=user_text,
                data=data,
            )

        return

    @log_guardrail_information
    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
        response: "LLMResponseTypes",
    ):
        """Optionally check LLM response for attack patterns."""
        response_text: Final = _extract_response_text(response)
        if not response_text:
            return response

        route_choice: Final = self._top_route(response_text)
        if route_choice is not None and route_choice.name:
            _handle_match(
                guardrail=self,
                route_name=route_choice.name,
                similarity_score=getattr(route_choice, "similarity_score", None),
                user_text=response_text,
                data=data,
            )

        return response


class _RouteChoice(Protocol):
    """The semantic-router match this guardrail reads: the route that fired, if any."""

    @property
    def name(self) -> str | None: ...


class _RouteMatcher(Protocol):
    def __call__(self, *, text: str) -> _RouteChoice | Sequence[_RouteChoice] | None: ...


def _router_unless_its_credential_is_not_loaded(
    build_router: Callable[[], _RouteMatcher], guardrail_name: str
) -> _RouteMatcher | None:
    try:
        return build_router()
    except ValueError as error:
        refusal: Final = unloaded_credential_cause(error)
        if refusal is None:
            raise
        verbose_logger.warning(
            "SemanticGuardrail '%s' embeds its routes on its first request, since %s",
            guardrail_name,
            refusal.close_reason,
        )
        return None


def _get_top_route_choice(result: _RouteChoice | Sequence[_RouteChoice] | None) -> _RouteChoice | None:
    """Extract the top RouteChoice from SemanticRouter result.

    SemanticRouter.__call__ can return RouteChoice or List[RouteChoice].
    """
    if result is None:
        return None
    if isinstance(result, Sequence):
        return result[0] if result else None
    return result


def _extract_user_text(messages: Sequence[object]) -> str:
    """Extract the latest user message text."""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
    return ""


class _MessageContent(Protocol):
    @property
    def content(self) -> object: ...


def _extract_response_text(response: object) -> str:
    """Extract text from every LLM response choice."""
    text_parts: Final[list[str]] = []
    for choice in attribute_items(response, "choices"):
        message = attribute_or_none(choice, "message")
        if message:
            text = _content_to_text(require_attributes(message, _MessageContent, "content").content)
            if text:
                text_parts.append(text)
    return "\n".join(text_parts)


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: Final = [
            block.get("text") for block in content if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        return " ".join(part for part in text_parts if part)
    return ""


def _handle_match(
    guardrail: SemanticGuardrail,
    route_name: str,
    similarity_score: float | None,
    user_text: str,
    data: dict[str, object],
) -> None:
    """Block or passthrough based on config."""
    violation_msg = f"Request blocked by semantic guardrail '{guardrail.guardrail_name}'. Matched route: {route_name}"

    detection_info: Final = {
        "route_name": route_name,
        "similarity_score": similarity_score,
        "guardrail": guardrail.guardrail_name,
    }

    verbose_logger.warning(
        "SemanticGuard match: route=%s, score=%s, action=%s", route_name, similarity_score, guardrail.on_flagged_action
    )

    if guardrail.on_flagged_action == "passthrough":
        guardrail.raise_passthrough_exception(
            violation_message=violation_msg,
            request_data=data,
            detection_info=detection_info,
        )
    else:
        raise HTTPException(  # pyright: ignore[reportOptionalCall]  # fastapi is installed wherever this proxy hook runs
            status_code=400,
            detail={
                "error": violation_msg,
                "route": route_name,
                "similarity_score": similarity_score,
                "type": "semantic_guard_violation",
            },
        )
