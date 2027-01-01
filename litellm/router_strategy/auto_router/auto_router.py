"""
Auto-Routing Strategy that works with a Semantic Router Config
"""

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, NamedTuple, Optional

from pydantic import ConfigDict, TypeAdapter

from litellm._logging import verbose_router_logger
from litellm.constants import DEFAULT_AUTO_ROUTER_INPUT_TRUNCATION, DEFAULT_AUTO_ROUTER_MAX_INPUT_CHARS
from litellm.exceptions import Timeout as LiteLLMTimeout
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import decoded_json_object, iter_items
from litellm.litellm_core_utils.harness_context import (
    SYSTEM_REMINDER_MARKERS,
    MarkerPairs,
    human_text,
    reminder_markers_for_request,
)
from litellm.litellm_core_utils.internal_call_metadata import (
    effective_turn_off_message_logging,
    forwarded_internal_call_metadata,
    parent_session_kwargs,
)
from litellm.router_deprecated import RenamedRouterAttribute, renamed_router_param
from litellm.types.litellm_params import AutoRouterInputTruncation
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import (
    AUTOROUTER_CLASSIFIER_CALL_ORIGIN,
    ClassifierFailureReason,
    RoutingDecisionCause,
    StandardLoggingRoutingDecision,
)

if TYPE_CHECKING:
    from semantic_router.routers import SemanticRouter
    from semantic_router.routers.base import Route

    from litellm.router_api import RoutingContext
    from litellm.router_strategy.auto_router.litellm_encoder import LiteLLMRouterEncoder
    from litellm.types.router import PreRoutingHookResponse
else:
    RoutingContext = Any
    PreRoutingHookResponse = Any
    Route = Any
    SemanticRouter = Any
    LiteLLMRouterEncoder = Any


_DECODED_JSON: Final = TypeAdapter(object)


def load_inline_semantic_router_routes(auto_router_config: str) -> list[Route]:  # pyright: ignore[reportUnknownParameterType]  # optional semantic-router extra
    from semantic_router.routers.base import (
        Route,  # pyright: ignore[reportUnknownVariableType]  # optional semantic-router extra
    )

    loaded_config: Final = decoded_json_object(_DECODED_JSON.validate_python(json.loads(auto_router_config)))
    return [  # pyright: ignore[reportUnknownVariableType]  # optional semantic-router extra
        Route(
            name=route_config.get("name"),
            description=route_config.get("description"),
            utterances=route_config.get("utterances", []),
            score_threshold=route_config.get("score_threshold"),
        )
        for route_config in (decoded_json_object(route) for route in iter_items(loaded_config.get("routes", [])))
    ]


class _CallerMetadata(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    metadata: Mapping[str, object] | None = None
    litellm_metadata: Mapping[str, object] | None = None


class _SemanticMatchOutcome(NamedTuple):
    route_name: str | None = None
    failure_reason: ClassifierFailureReason | None = None
    error_type: str | None = None


_NON_TEXT_MEDIA_PART_TYPES: Final = frozenset(
    {"image_url", "image", "input_image", "input_audio", "audio_url", "video_url", "file", "document"}
)


def _has_non_text_media_part(content: object) -> bool:
    return isinstance(content, list) and any(
        isinstance(part, Mapping) and part.get("type") in _NON_TEXT_MEDIA_PART_TYPES for part in content
    )


class AutoRouter(CustomLogger):
    DEFAULT_AUTO_SYNC_VALUE = "local"
    litellm_router_instance: Final = RenamedRouterAttribute()  # deprecated: the router attribute before ``ctx``

    @renamed_router_param("litellm_router_instance")
    def __init__(
        self,
        model_name: str,
        default_model: str,
        embedding_model: str,
        ctx: "RoutingContext",
        auto_router_config_path: str | None = None,
        auto_router_config: str | None = None,
        max_input_chars: int = DEFAULT_AUTO_ROUTER_MAX_INPUT_CHARS,
        input_truncation: AutoRouterInputTruncation = DEFAULT_AUTO_ROUTER_INPUT_TRUNCATION,
    ):
        """
        Auto-Router class that uses a semantic router to route requests to the appropriate model.

        Args:
            model_name: The name of the model to use for the auto-router. eg. if model = "auto-router1" then us this router.
            auto_router_config_path: The path to the router config file.
            auto_router_config: The config to use for the auto-router. You can either use this or auto_router_config_path, not both.
            default_model: The default model to use if no route is found.
            embedding_model: The embedding model to use for the auto-router.
            ctx: The routing context of the owning router.
            max_input_chars: Longest prompt, in characters, handed to the embedding model. Longer
                prompts are cut to this length so an embedding context window far smaller than the
                routed model's never fails the request.
            input_truncation: Which end of an over-long prompt to preserve when cutting to
                ``max_input_chars`` (``"head"`` or ``"tail"``, defaulting to ``"head"``).
        """
        from semantic_router.routers import SemanticRouter

        from litellm.router_strategy.auto_router.litellm_encoder import (
            LiteLLMRouterEncoder,
            validate_auto_router_input_truncation,
        )

        validated_truncation: Final = validate_auto_router_input_truncation(input_truncation)
        self.model_name: Final = model_name
        self.auto_router_config_path: str | None = auto_router_config_path
        self.auto_router_config: str | None = auto_router_config
        self.auto_sync_value = self.DEFAULT_AUTO_SYNC_VALUE
        self.loaded_routes: list[Route] = self._load_semantic_routing_routes()
        self.routelayer: SemanticRouter | None = None
        self._routelayer_lock = asyncio.Lock()
        self._routelayer_build_task: asyncio.Task[SemanticRouter] | None = None
        self.default_model = default_model
        self.embedding_model: str = embedding_model
        self.max_input_chars: int = max_input_chars
        self.input_truncation: AutoRouterInputTruncation = validated_truncation
        self.ctx: Final = ctx
        self.encoder: LiteLLMRouterEncoder = LiteLLMRouterEncoder(
            ctx=ctx,
            model_name=embedding_model,
            max_input_chars=max_input_chars,
            input_truncation=validated_truncation,
        )

    def _load_semantic_routing_routes(self) -> list[Route]:
        from semantic_router.routers import SemanticRouter

        if self.auto_router_config_path:
            return SemanticRouter.from_json(self.auto_router_config_path).routes
        elif self.auto_router_config:
            return load_inline_semantic_router_routes(self.auto_router_config)
        else:
            raise ValueError("No router config provided")

    def _build_routelayer(self) -> "SemanticRouter":
        """Synchronous (embeds every route's utterances); run only via `_ensure_routelayer`."""
        if self.routelayer is not None:
            return self.routelayer

        from semantic_router.routers import SemanticRouter

        routelayer: Final = SemanticRouter(
            routes=self.loaded_routes,
            encoder=self.encoder,
            auto_sync=self.auto_sync_value,
        )
        self.routelayer = routelayer
        return routelayer

    def _clear_build_task_on_failure(self, build_task: "asyncio.Task[SemanticRouter]") -> None:
        """Runs even with no caller left awaiting, so a failure never stays cached forever."""
        if build_task is self._routelayer_build_task and (build_task.cancelled() or build_task.exception() is not None):
            self._routelayer_build_task = None

    async def _ensure_routelayer(self) -> "SemanticRouter":
        """Build the route layer once, off the event loop, shared across concurrent callers.

        A shared task (not a bare `asyncio.to_thread` awaited under the lock) survives one
        caller's cancellation, so `cancel_on_disconnect` can't free a second caller into
        starting a duplicate build.
        """
        if self.routelayer is not None:
            return self.routelayer
        async with self._routelayer_lock:
            if self.routelayer is not None:
                return self.routelayer
            build_task = self._routelayer_build_task
            task_failed: Final = (
                build_task is not None
                and build_task.done()
                and (build_task.cancelled() or build_task.exception() is not None)
            )
            if build_task is None or task_failed:
                build_task = asyncio.ensure_future(asyncio.to_thread(self._build_routelayer))
                build_task.add_done_callback(self._clear_build_task_on_failure)
                self._routelayer_build_task = build_task
        return await asyncio.shield(build_task)

    @staticmethod
    def _extract_text_from_messages(
        messages: Sequence[Mapping[str, object]],
        marker_pairs: MarkerPairs = SYSTEM_REMINDER_MARKERS,
    ) -> str:
        """
        Extract the newest human ask from user messages for routing.

        Strips complete harness reminder blocks and skips user turns that only
        carry tool results or harness context, matching ComplexityRouter.
        Stops at media-only user turns (e.g. image-only follow-ups) so they
        fall back to `default_model` instead of routing on an earlier text turn.
        """
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if text := human_text(content, marker_pairs):
                return text
            if _has_non_text_media_part(content):
                return ""
        return ""

    async def async_pre_routing_hook(
        self,
        model: str,
        request_kwargs: dict[str, object],
        messages: list[dict[str, object]] | None = None,
        input: str | Sequence[object] | None = None,
        specific_deployment: bool | None = False,
        call_type: str | None = None,
    ) -> Optional["PreRoutingHookResponse"]:
        """
        This hook is called before the routing decision is made.

        Used for the litellm auto-router to modify the request before the routing decision is made.
        """
        from litellm.litellm_core_utils.prompt_templates.factory import resolve_structured_messages
        from litellm.types.router import PreRoutingHookResponse

        resolved_messages: Final = (
            messages
            if messages is not None
            else resolve_structured_messages(messages=None, request_kwargs=request_kwargs)
        )
        if resolved_messages is None:
            return None

        marker_pairs: Final = reminder_markers_for_request(request_kwargs)
        message_content: Final = self._extract_text_from_messages(resolved_messages, marker_pairs=marker_pairs)
        outcome: Final = (
            await self._match_route(message_content, request_kwargs) if message_content else _SemanticMatchOutcome()
        )
        routed_model: Final = outcome.route_name or self.default_model
        cause: Final[RoutingDecisionCause] = (
            "semantic_error"
            if outcome.failure_reason is not None
            else "semantic_match"
            if outcome.route_name
            else "semantic_no_match"
        )
        decision: Final[StandardLoggingRoutingDecision] = {
            "router_model_name": self.model_name,
            "router_type": "semantic",
            "routed_model": routed_model,
            "cause": cause,
            "classifier_model": self.embedding_model,
            **({"classifier_failure_reason": outcome.failure_reason} if outcome.failure_reason is not None else {}),
            **({"classifier_error_type": outcome.error_type} if outcome.error_type is not None else {}),
        }

        return PreRoutingHookResponse(
            model=routed_model,
            messages=messages,
            routing_decision=decision,
        )

    async def _match_route(self, text: str, request_kwargs: Mapping[str, object]) -> _SemanticMatchOutcome:
        """Matched route or the reason a default model will serve the request.

        `text` is embedded here rather than by `routelayer(text=...)` so the caller's metadata reaches
        `aembedding()` and the embedding's spend lands on the key/team that sent the request;
        SemanticRouter has no way to pass kwargs through to its encoder. Both the cold-start route
        layer build and the query embedding call can fail (context limit, timeout, provider error).
        Choosing a model is a routing decision, so a failure here falls back to the default model
        rather than failing the user's request.
        """
        from semantic_router.schema import RouteChoice

        try:
            routelayer: Final = (  # pyright: ignore[reportUnknownVariableType]  # optional semantic-router extra
                await self._ensure_routelayer()
            )
            caller: Final = _CallerMetadata.model_validate(request_kwargs)
            query_vector: Final = (
                await self.encoder.aencode_queries(
                    [text],
                    metadata=forwarded_internal_call_metadata(caller.metadata, AUTOROUTER_CLASSIFIER_CALL_ORIGIN),
                    litellm_metadata=forwarded_internal_call_metadata(
                        caller.litellm_metadata, AUTOROUTER_CLASSIFIER_CALL_ORIGIN
                    ),
                    proxy_server_request={"body": {"model": self.embedding_model, "input": [text]}},
                    turn_off_message_logging=effective_turn_off_message_logging(request_kwargs),
                    **parent_session_kwargs(request_kwargs),
                )
            )[0]
            route_choice: Final = await routelayer.acall(vector=query_vector)
        except Exception as e:  # noqa: BLE001 -- the embedding call behind the route layer can fail many ways (context limit, timeout, provider/network error); none of them may fail the request
            failure: Final = e.__cause__ if isinstance(e, ValueError) and e.__cause__ is not None else e
            verbose_router_logger.warning(
                "AutoRouter: semantic routing failed (%s), falling back to default model %s",
                type(failure).__name__,
                self.default_model,
            )
            return _SemanticMatchOutcome(
                failure_reason="timeout"
                if isinstance(failure, (TimeoutError, asyncio.TimeoutError, LiteLLMTimeout))
                else "classifier_error",
                error_type=type(failure).__name__,
            )
        verbose_router_logger.debug("route_choice: %s", route_choice)
        if isinstance(route_choice, RouteChoice):
            return _SemanticMatchOutcome(route_name=route_choice.name)
        if isinstance(route_choice, list) and route_choice:
            return _SemanticMatchOutcome(route_name=route_choice[0].name)
        return _SemanticMatchOutcome()
