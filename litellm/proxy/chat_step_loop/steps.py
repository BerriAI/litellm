import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

from fastapi import Request, Response
from pydantic import BaseModel, TypeAdapter
from typing_extensions import Never

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import SpecialHeaders, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    _guardrail_entries_for_headers,  # pyright: ignore[reportPrivateUsage]  # exploration reuses the live path's helper
    _override_openai_response_model,  # pyright: ignore[reportPrivateUsage]  # exploration reuses the live path's helper
    create_response,
    get_hidden_params_dict,
    get_or_create_metadata_bucket,  # pyright: ignore[reportUnknownVariableType]  # takes the untyped request dict
    guardrail_information_cost,
    should_return_raw_model_name,
)
from litellm.proxy.common_utils.http_parsing_utils import (
    read_request_body,  # pyright: ignore[reportUnknownVariableType]  # returns a bare dict
)
from litellm.proxy.route_llm_request import route_request
from litellm.proxy.spend_tracking.cost_finalization import finalize_proxy_response_cost, prepare_response_cost
from litellm.proxy.utils import ProxyLogging, model_dump_with_preserved_fields
from litellm.router import Router
from litellm.types.utils import LLMResponseTypes

if TYPE_CHECKING:
    from litellm.proxy.proxy_server import ProxyConfig

_KEY_IDENTITY_METADATA: Final = (
    ("user_id", "user_api_key_user_id"),
    ("team_id", "user_api_key_team_id"),
    ("org_id", "user_api_key_org_id"),
    ("organization_alias", "user_api_key_org_alias"),
    ("agent_id", "agent_id"),
)
_T = TypeVar("_T")


_REQUEST_BODY: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])  # mutable-ok: hooks edit the body
_LLM_RESPONSE: Final[TypeAdapter[LLMResponseTypes]] = TypeAdapter(LLMResponseTypes)


class ChatProcessing(ProxyBaseLLMRequestProcessing):
    """Public names for the pieces of the live chat path the steps reuse."""

    @property
    def body(self) -> dict[str, object]:  # mutable-ok: hooks and the router edit the request body in place
        return self.data  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # base class holds a bare dict

    async def prepare(self, request: Request, key: UserAPIKeyAuth, proxy: "Proxy") -> Logging:
        self.route_type = "acompletion"
        self.data, logging_obj = await self._pre_call_with_fallbacks(  # pyright: ignore[reportUnknownMemberType]  # returns a bare dict
            request=request,
            general_settings=proxy.general_settings,
            proxy_logging_obj=proxy.logging,
            user_api_key_dict=key,
            version=proxy.version,
            proxy_config=proxy.config,
            user_model=proxy.user_model,
            user_temperature=proxy.user_temperature,
            user_request_timeout=proxy.user_request_timeout,
            user_max_tokens=proxy.user_max_tokens,
            user_api_base=proxy.user_api_base,
            model=None,
            route_type="acompletion",
            llm_router=proxy.router,
        )
        return logging_obj

    def served_model_id(self, hidden_params: Mapping[str, object]) -> str:
        return self._get_model_id_from_response(hidden_params, self.body)

    @classmethod
    def flush(cls, logging_obj: Logging, failed: bool) -> None:
        cls._flush_deferred_async_logging(logging_obj=logging_obj, exception_raised=failed)


@dataclass(frozen=True, slots=True)
class Proxy:
    """The proxy-wide singletons the steps need, read once per step from proxy_server."""

    general_settings: dict[str, object]  # mutable-ok: proxy_server owns and reloads this dict
    logging: ProxyLogging
    config: "ProxyConfig"
    router: Router | None
    version: str | None
    user_model: str | None
    user_temperature: float | None
    user_request_timeout: float | None
    user_max_tokens: int | None
    user_api_base: str | None
    select_data_generator: Callable[..., AsyncGenerator[str | bytes, None]]


def _proxy() -> Proxy:
    from litellm.proxy import proxy_server

    return Proxy(
        general_settings=proxy_server.general_settings,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # module global is a bare dict
        logging=proxy_server.proxy_logging_obj,
        config=proxy_server.proxy_config,
        router=proxy_server.llm_router,
        version=proxy_server.version,
        user_model=proxy_server.user_model,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # module global has no annotation
        user_temperature=proxy_server.user_temperature,
        user_request_timeout=proxy_server.user_request_timeout,
        user_max_tokens=proxy_server.user_max_tokens,
        user_api_base=proxy_server.user_api_base,
        select_data_generator=proxy_server.select_data_generator,
    )


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """Everything one chat request has accumulated so far. Each step returns a copy with its result added."""

    request: Request
    fastapi_response: Response
    key: UserAPIKeyAuth | None = None
    processor: ChatProcessing | None = None
    requested_model: str | None = None
    logging_obj: Logging | None = None
    streams: bool = False
    llm_call: Awaitable[object] | None = None
    llm_response: object = None
    client_response: object = None
    failed: bool = False


Step: TypeAlias = Callable[[ChatRequest], Awaitable[ChatRequest]]


def _set(value: _T | None) -> _T:
    if value is None:
        raise RuntimeError("a chat step ran before the step that produces its input")
    return value


def as_chat_completions_request(request: Request) -> Request:
    """Auth and logging decide by route, so the exploration path presents itself as the real one."""
    return Request(scope={**request.scope, "path": "/v1/chat/completions"}, receive=request.receive)


async def authenticate(state: ChatRequest) -> ChatRequest:
    headers: Final = state.request.headers
    key: Final[UserAPIKeyAuth] = await user_api_key_auth(  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # tracer.wrap erases the signature
        request=state.request,
        api_key=headers.get(SpecialHeaders.openai_authorization.value) or "",
        azure_api_key_header=headers.get(SpecialHeaders.azure_authorization.value),
        anthropic_api_key_header=headers.get(SpecialHeaders.anthropic_authorization.value),
        google_ai_studio_api_key_header=headers.get(SpecialHeaders.google_ai_studio_authorization.value),
        azure_apim_header=headers.get(SpecialHeaders.azure_apim_authorization.value),
        custom_litellm_key_header=headers.get(SpecialHeaders.custom_litellm_api_key.value),
    )
    return replace(state, key=key)


async def read_body(state: ChatRequest) -> ChatRequest:
    key: Final = _set(state.key)
    body: Final = _REQUEST_BODY.validate_python(await read_request_body(request=state.request))
    client_metadata: Final = body.get("metadata")
    identity: Final = {
        metadata_name: getattr(key, attribute)
        for attribute, metadata_name in _KEY_IDENTITY_METADATA
        if getattr(key, attribute, None) is not None
    }
    metadata: Final = _REQUEST_BODY.validate_python(client_metadata) if isinstance(client_metadata, dict) else {}
    data: Final = {**body, "metadata": {**metadata, **identity}}
    requested_model: Final = body.get("model")
    return replace(
        state,
        processor=ChatProcessing(data=data),
        requested_model=requested_model if isinstance(requested_model, str) else None,
        streams=body.get("stream") is True,
    )


async def prepare_and_enforce_limits(state: ChatRequest) -> ChatRequest:
    logging_obj: Final = await _set(state.processor).prepare(state.request, _set(state.key), _proxy())
    logging_obj.defer_async_logging = not state.streams
    return replace(state, logging_obj=logging_obj)


async def route(state: ChatRequest) -> ChatRequest:
    proxy: Final = _proxy()
    llm_call: Final = await route_request(
        data=_set(state.processor).body,
        llm_router=proxy.router,
        user_model=proxy.user_model,
        route_type="acompletion",
        user_api_key_dict=_set(state.key),
    )
    return replace(state, llm_call=llm_call)


async def call_model(state: ChatRequest) -> ChatRequest:
    _, llm_response = await asyncio.gather(
        _proxy().logging.during_call_hook(
            data=_set(state.processor).body,
            user_api_key_dict=_set(state.key),
            call_type="acompletion",
        ),
        _set(state.llm_call),
    )
    return replace(state, llm_response=llm_response)


async def price_response(state: ChatRequest) -> ChatRequest:
    if state.streams:
        return state
    prepare_response_cost(_set(state.logging_obj), state.llm_response, datetime.now(timezone.utc))
    return state


async def run_post_call_guardrails(state: ChatRequest) -> ChatRequest:
    if state.streams:
        return state
    guarded: Final = await _proxy().logging.post_call_success_hook(
        data=_set(state.processor).body,
        user_api_key_dict=_set(state.key),
        response=_LLM_RESPONSE.validate_python(state.llm_response),
    )
    return replace(state, llm_response=guarded)


async def record_spend(state: ChatRequest) -> ChatRequest:
    if state.streams:
        return state
    logging_obj: Final = _set(state.logging_obj)
    guardrail_cost: Final = guardrail_information_cost(
        _guardrail_entries_for_headers(get_or_create_metadata_bucket(_set(state.processor).body)[1], logging_obj)  # pyright: ignore[reportUnknownArgumentType]  # bucket comes from the untyped request dict
    )
    await finalize_proxy_response_cost(logging_obj, state.llm_response, guardrail_cost)
    return state


async def respond(state: ChatRequest) -> ChatRequest:
    proxy: Final = _proxy()
    processor: Final = _set(state.processor)
    logging_obj: Final = _set(state.logging_obj)
    key: Final = _set(state.key)
    hidden_params: Final = get_hidden_params_dict(state.llm_response)
    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=key,
        call_id=logging_obj.litellm_call_id,
        model_id=processor.served_model_id(hidden_params),
        cache_key=str(hidden_params.get("cache_key") or ""),
        api_base=str(hidden_params.get("api_base") or ""),
        version=proxy.version,
        response_cost=logging_obj.finalized_cost.amount if logging_obj.finalized_cost is not None else None,
        request_data=processor.body,
        hidden_params=hidden_params,
        litellm_logging_obj=logging_obj,
    )
    if state.streams:
        stream: Final = await create_response(
            generator=proxy.select_data_generator(
                response=state.llm_response,
                user_api_key_dict=key,
                request_data={**processor.body, "_litellm_client_requested_model": state.requested_model},
                request=state.request,
            ),
            media_type="text/event-stream",
            headers=headers,
            request=state.request,
            general_settings=proxy.general_settings,
        )
        return replace(state, client_response=stream)

    state.fastapi_response.headers.update(headers)
    named: Final = (
        _override_openai_response_model(
            response_obj=state.llm_response,
            requested_model=state.requested_model,
            log_context=f"litellm_call_id={logging_obj.litellm_call_id}",
            return_raw_model_name=should_return_raw_model_name(processor.body),
        )
        if state.requested_model
        else state.llm_response
    )
    body: Final = model_dump_with_preserved_fields(named, exclude_unset=True) if isinstance(named, BaseModel) else named
    return replace(state, client_response=body)


async def fail(state: ChatRequest, error: Exception) -> Never:
    if state.key is None or state.processor is None:
        raise error
    if state.logging_obj is not None:
        ChatProcessing.flush(state.logging_obj, failed=True)
    raise await state.processor.handle_llm_api_exception(
        e=error,
        user_api_key_dict=state.key,
        proxy_logging_obj=_proxy().logging,
        version=_proxy().version,
    )


def flush_logs(state: ChatRequest) -> None:
    if state.logging_obj is not None:
        ChatProcessing.flush(state.logging_obj, failed=False)
