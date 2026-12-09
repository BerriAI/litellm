"""Re-orders a search shortlist with a rerank model from model_list, keeping the caller's order when it fails."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, TypeVar

from pydantic import ConfigDict

from litellm.constants import LITELLM_CLIENT_DISCONNECT_DETAIL
from litellm.litellm_core_utils.redact_messages import MESSAGE_REDACTION_ENABLE_HEADERS
from litellm.litellm_core_utils.total_deadline import within_deadline
from litellm.proxy.common_utils.semantic_text_index import (
    SearchSpendMetadata,
    embedding_spend_metadata,
    search_spend_scope,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import CallTypes

if TYPE_CHECKING:
    from litellm.llms.anthropic.messages.caller_model_checks import CallerModelVerdict
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging
    from litellm.router import Router

_T = TypeVar("_T")

RERANK_SHORTLIST_SIZE: Final = 50
"""Fewest base-ranked candidates one rerank call sees, so it can promote ones below top_k.

A larger top_k is reranked whole."""


@dataclass(frozen=True, slots=True)
class RerankScore:
    index: int
    score: float


@dataclass(frozen=True, slots=True)
class RerankFailed:
    reason: str


class Reranker(Protocol):
    def __call__(self, query: str, documents: Sequence[str]) -> Awaitable[Sequence[RerankScore] | RerankFailed]: ...


class CallerModelGate(Protocol):
    def __call__(self, model: str) -> Awaitable[CallerModelVerdict]: ...


class RerankRoute(Protocol):
    def __call__(self, request: Mapping[str, object]) -> Awaitable[object]: ...


class _RerankResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    index: int
    relevance_score: float


class _RerankData(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    results: tuple[_RerankResult, ...]


class _RerankRequest(LiteLLMBaseModel):
    """The /rerank-shaped request as the pre-call hooks (rate limits, budgets, guardrails) hand it back."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    model: str
    query: str
    documents: tuple[str, ...]
    metadata: dict[str, object]  # mutable-ok: the router mutates the metadata dict it is handed


RERANK_TIMEOUT_SECONDS: Final = 10.0


def _routable_model(router: Router, model: str) -> bool:
    """Whether some caller's /rerank could reach the model, by the same lookups the proxy's request routing makes."""
    registry: Final = router.registry()
    settings: Final = router.settings()
    return (
        model in registry.names(kind="group_set")
        or model in registry.names(kind="team_public")
        or model in registry.names(kind="deployment_names")
        or registry.resolve(model, kind="recognized")
        or bool(registry.patterns().get_pattern(model))
        or settings.default_deployment is not None
        or settings.router_general_settings.pass_through_all_models
    )


def rerank_model_warning(router: Router | None, model: str) -> str | None:
    """Why tool search cannot rerank with the model an admin saved, or None when it can."""
    if router is None:
        return f"rerank_model {model} needs a model_list, so tool search returns an error until the proxy has one"
    if not _routable_model(router, model):
        return (
            f"rerank_model {model} is not a model on this proxy, so tool search keeps "
            "its base order until it is added to the model list"
        )
    if not router.registry().resolve(model, kind="recognized"):
        return None
    group: Final = router.registry().group(model, field="info")
    mode: Final = None if group is None else group.mode
    if mode is None or mode == "rerank":
        return None
    return f"rerank_model {model} is a {mode} model, so its rerank calls fail and tool search keeps its base order"


def proxy_rerank_route(router: Router, user_api_key_dict: UserAPIKeyAuth) -> RerankRoute:
    """Routes like /rerank does, so team model aliases and blocked models apply to the sub-call too."""

    async def route(request: Mapping[str, object]) -> object:
        from litellm.proxy.route_llm_request import ProxyModelNotFoundError, route_request

        try:
            call: Final = await route_request(
                data=dict(request),
                llm_router=router,
                user_model=None,
                route_type="arerank",
                user_api_key_dict=user_api_key_dict,
            )
        except ProxyModelNotFoundError as exc:
            raise ValueError(exc.spend_log_error_message) from exc
        return await call

    return route


def caller_model_gate(router: Router, user_api_key_dict: UserAPIKeyAuth) -> CallerModelGate:
    """The model allowlists and per-model budgets the caller meets on a direct call, like compaction's sub-call."""

    async def gate(model: str) -> CallerModelVerdict:
        from litellm.llms.anthropic.messages.caller_model_checks import (
            caller_can_call_model,
            caller_within_model_budget,
        )

        access: Final = await caller_can_call_model(
            user_api_key_auth=user_api_key_dict,
            model=model,
            llm_router=router,
            parent_litellm_metadata=embedding_spend_metadata(user_api_key_dict),
        )
        if access != "allowed":
            return access
        return await caller_within_model_budget(user_api_key_auth=user_api_key_dict, model=model)

    return gate


class _ModelBudgets(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    model_max_budget: Mapping[str, object] | None = None
    team_model_max_budget: Mapping[str, object] | None = None
    user_model_max_budget: Mapping[str, object] | None = None
    team_member_model_max_budget: Mapping[str, object] | None = None
    end_user_model_max_budget: Mapping[str, object] | None = None


def _model_budget_metadata(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, object]:
    budgets: Final = _ModelBudgets.model_validate(user_api_key_dict)
    return {
        "user_api_key_model_max_budget": budgets.model_max_budget,
        "user_api_key_team_model_max_budget": budgets.team_model_max_budget,
        "user_api_key_user_model_max_budget": budgets.user_model_max_budget,
        "user_api_key_team_member_model_max_budget": budgets.team_member_model_max_budget,
        "user_api_key_end_user_model_max_budget": budgets.end_user_model_max_budget,
    }


def _caller_request_metadata(
    user_api_key_dict: UserAPIKeyAuth, request_headers: Mapping[str, str]
) -> Mapping[str, object]:
    """The key, team and project tags and the redaction opt-in a direct /rerank call routes and logs with.

    Only the enable headers pass, as on every MCP path, so a client cannot turn off redaction an admin configured."""
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    tags: Final = LiteLLMProxyRequestSetup.get_inherited_tags(user_api_key_dict)
    redaction_headers: Final = {
        name.lower(): value
        for name, value in request_headers.items()
        if name.lower() in MESSAGE_REDACTION_ENABLE_HEADERS
    }
    return {
        **({"tags": list(tags)} if tags else {}),
        "inherited_tags": list(tags),
        **({"headers": redaction_headers} if redaction_headers else {}),
    }


def router_reranker(
    route: RerankRoute,
    caller_gate: CallerModelGate,
    rerank_model: str,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    request_headers: Mapping[str, str],
    logging_fields: Mapping[str, object],
    timeout_seconds: float = RERANK_TIMEOUT_SECONDS,
    *,
    spend_metadata_for: SearchSpendMetadata | None = None,
) -> Reranker:
    """Reranks once the caller may use the model, running the pre-call and failure hooks /rerank runs.

    One timeout covers the caller checks, the guardrails and the provider call together."""

    async def report_failure(error: Exception, request_data: Mapping[str, object]) -> None:
        await proxy_logging_obj.post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict
            user_api_key_dict=user_api_key_dict,
            original_exception=error,
            request_data=dict(request_data),
            dispatched_call_type=CallTypes.arerank.value,
        )

    async def report_disconnect(request_data: Mapping[str, object]) -> None:
        from fastapi import HTTPException

        from litellm.responses.streaming_iterator import spawn_logging_task

        await asyncio.shield(
            spawn_logging_task(
                asyncio.get_running_loop(),
                report_failure(HTTPException(status_code=499, detail=LITELLM_CLIENT_DISCONNECT_DETAIL), request_data),
                task_name="tool search rerank failure report",
            )
        )

    async def reported(step: Awaitable[_T], request_data: Mapping[str, object]) -> _T:
        try:
            return await step
        except Exception as exc:
            await report_failure(exc, request_data)
            raise
        except asyncio.CancelledError:
            await report_disconnect(request_data)
            raise

    async def rerank(query: str, documents: Sequence[str]) -> Sequence[RerankScore] | RerankFailed:
        from litellm.proxy.litellm_pre_call_utils import (
            move_guardrails_to_metadata,  # pyright: ignore[reportUnknownVariableType]  # it takes an untyped request dict
        )

        deadline: Final = asyncio.get_running_loop().time() + timeout_seconds
        verdict: Final = await within_deadline(deadline, caller_gate(rerank_model))
        if verdict != "allowed":
            return RerankFailed(reason=f"the caller may not use {rerank_model} ({verdict})")
        inference: Final = {"model": rerank_model, "query": query, "documents": list(documents)}
        async with AsyncExitStack() as spend_scope:
            spend_metadata: Final = await within_deadline(
                deadline,
                spend_scope.enter_async_context(search_spend_scope(spend_metadata_for, rerank_model, inference)),
            )
            request: Final = {
                **logging_fields,
                **inference,
                "metadata": {
                    **embedding_spend_metadata(user_api_key_dict),
                    **_model_budget_metadata(user_api_key_dict),
                    **_caller_request_metadata(user_api_key_dict, request_headers),
                    **spend_metadata,
                },
            }
            await within_deadline(
                deadline,
                move_guardrails_to_metadata(
                    data=request, _metadata_variable_name="metadata", user_api_key_dict=user_api_key_dict
                ),
            )
            hooked: Final = await reported(  # pyright: ignore[reportUnknownVariableType]  # pre_call_hook returns an untyped dict
                within_deadline(
                    deadline,
                    proxy_logging_obj.pre_call_hook(  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # its overloads take and return an untyped dict
                        user_api_key_dict=user_api_key_dict, data=request, call_type="arerank"
                    ),
                ),
                request,
            )

            async def call_route() -> object:
                processed: Final = _RerankRequest.model_validate(hooked)
                region: Final = user_api_key_dict.allowed_model_region
                return await within_deadline(
                    deadline,
                    route(
                        {
                            **logging_fields,
                            "model": processed.model,
                            "query": processed.query,
                            "documents": list(processed.documents),
                            "top_n": len(processed.documents),
                            "metadata": processed.metadata,
                            **({} if region is None else {"allowed_model_region": region}),
                        }
                    ),
                )

            response: Final = await reported(call_route(), hooked)  # pyright: ignore[reportUnknownArgumentType]  # pre_call_hook returns an untyped dict
        return tuple(
            RerankScore(index=result.index, score=result.relevance_score)
            for result in _RerankData.model_validate(response).results
        )

    return rerank


def _invalid_answer(scores: Sequence[RerankScore], document_count: int) -> str | None:
    if len(scores) != document_count or frozenset(score.index for score in scores) != frozenset(range(document_count)):
        return f"rerank model did not score each of the {document_count} documents exactly once"
    if not all(math.isfinite(score.score) for score in scores):
        return "rerank model returned a score that is not a finite number"
    return None


async def rerank_order(
    query: str, documents: Sequence[str], rerank: Reranker
) -> tuple[RerankScore, ...] | RerankFailed:
    """Scores best first, ties in document order."""
    try:
        answer: Final = await rerank(query, documents)
    except Exception as exc:  # noqa: BLE001  # guardrails raise bare Exception subclasses and any rerank failure keeps the base order
        return RerankFailed(reason=f"rerank call failed: {str(exc) or type(exc).__name__}")
    if isinstance(answer, RerankFailed):
        return answer
    scores: Final = tuple(answer)
    invalid: Final = _invalid_answer(scores, len(documents))
    if invalid is not None:
        return RerankFailed(reason=invalid)
    return tuple(sorted(scores, key=lambda score: (-score.score, score.index)))
