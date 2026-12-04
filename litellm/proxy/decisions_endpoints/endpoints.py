from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import ORJSONResponse  # pyright: ignore[reportDeprecated]  # required endpoint contract
from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.exceptions import BadRequestError
from litellm.llms.base_llm.decisions.transformation import without_raw_prompt_cache_breakpoints
from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.types.decisions import (
    DecisionsRequest,
    DecisionsRequestBody,
    DecisionsResponse,
    OpenAIDecisionRequest,
    OpenAIDecisionRequestBody,
    OpenAIDecisionResponse,
)

router: Final = APIRouter()
_REQUEST_DATA_ADAPTER: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_DECISIONS_REQUEST_BODY_ADAPTER: Final[TypeAdapter[DecisionsRequestBody]] = TypeAdapter(DecisionsRequestBody)
_OPENAI_DECISION_REQUEST_BODY_ADAPTER: Final[TypeAdapter[OpenAIDecisionRequestBody]] = TypeAdapter(
    OpenAIDecisionRequestBody
)
_GENERAL_SETTINGS_ADAPTER: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])
_OPTIONAL_STRING_ADAPTER: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
_OPTIONAL_FLOAT_ADAPTER: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)
_SYSTEMONE_REQUEST_BODY: Final = inline_request_body(
    DecisionsRequest,
    {
        "model": "jev",
        "state": "Customer wrote: I was charged twice for order #4411 and want one charge refunded today.",
        "questions": {
            "is_refund_request": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
            "urgency": {
                "type": "choice",
                "instructions": "How urgent is this?",
                "criteria": {"low": "can wait a week", "high": "needs action today"},
            },
            "frustration": {
                "type": "score",
                "instructions": "How frustrated is the customer?",
                "criteria": ["calm", "mildly annoyed", "angry"],
            },
        },
    },
)
_DECISIONS_REQUEST_BODY: Final = inline_request_body(
    OpenAIDecisionRequest,
    {
        "model": "luna",
        "input": "Customer wrote: I was charged twice for order #4411 and want one charge refunded today.",
        "questions": [
            {"type": "predicate", "name": "is_refund_request", "instructions": "Is the customer asking for a refund?"},
            {
                "type": "choice",
                "name": "urgency",
                "instructions": "How urgent is this?",
                "choices": [
                    {"value": "low", "description": "can wait a week"},
                    {"value": "high", "description": "needs action today"},
                ],
            },
            {
                "type": "score",
                "name": "frustration",
                "instructions": "How frustrated is the customer?",
                "levels": [{"label": "calm"}, {"label": "mildly annoyed"}, {"label": "angry"}],
            },
        ],
    },
)


async def _invalid_request(
    raw_data: Mapping[str, object], error: ValidationError, user_api_key_dict: UserAPIKeyAuth
) -> Exception:
    from litellm.proxy.proxy_server import proxy_logging_obj, version

    return await ProxyBaseLLMRequestProcessing(data=dict(raw_data)).handle_llm_api_exception(
        e=BadRequestError(
            message=f"Invalid Decisions request: {error}",
            model=str(raw_data.get("model", "")),
            llm_provider="",
        ),
        user_api_key_dict=user_api_key_dict,
        proxy_logging_obj=proxy_logging_obj,
        version=version,
    )


_FIELDS_CHECKED_AFTER_ROUTING: Final = frozenset(
    {"safety_identifier", "prompt_cache_key", "prompt_cache_options", "images", "assets", "audio", "videos"}
)


def _fields_checked_before_routing(data: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(
        {
            key: without_raw_prompt_cache_breakpoints(value) if key == "input" else value
            for key, value in data.items()
            if key not in _FIELDS_CHECKED_AFTER_ROUTING
        }
    )


_DEPLOYMENT_ONLY_FIELDS: Final = frozenset({"model_info", "use_litellm_proxy"})
_FALLBACK_FIELDS: Final = frozenset({"fallbacks", "context_window_fallbacks", "content_policy_fallbacks"})


def _without_deployment_only_fields(params: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return {
        key: _routing_value_without_deployment_only_fields(key, value)
        for key, value in params.items()
        if key not in _DEPLOYMENT_ONLY_FIELDS
    }


def _routing_value_without_deployment_only_fields(key: str, value: JsonValue) -> JsonValue:
    if key in _FALLBACK_FIELDS:
        return _fallback_entries_without_deployment_only_fields(value)
    if key == "router_settings_override" and isinstance(value, dict):
        return dict(_without_deployment_only_fields(value))
    return value


def _fallback_entries_without_deployment_only_fields(entries: JsonValue) -> JsonValue:
    if not isinstance(entries, list):
        return entries
    return [_fallback_entry_without_deployment_only_fields(entry) for entry in entries]


def _fallback_entry_without_deployment_only_fields(entry: JsonValue) -> JsonValue:
    if not isinstance(entry, dict):
        return entry
    if isinstance(entry.get("model"), str):
        return dict(_without_deployment_only_fields(entry))
    return {
        group: _fallback_entries_without_deployment_only_fields(targets)
        for group, targets in entry.items()
        if group not in _DEPLOYMENT_ONLY_FIELDS
    }


async def _request_data(request: Request, user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, JsonValue]:
    body: Final = await request.body()
    try:
        data: Final = _REQUEST_DATA_ADAPTER.validate_json(body)
    except ValidationError as error:
        raise await _invalid_request(raw_data={}, error=error, user_api_key_dict=user_api_key_dict)
    return _without_deployment_only_fields(data)


async def _process_decisions(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    body_adapter: TypeAdapter[DecisionsRequestBody] | TypeAdapter[OpenAIDecisionRequestBody],
    route_type: Literal["adecisions", "asystemone"],
) -> object:
    from litellm.proxy.proxy_server import (
        general_settings as proxy_general_settings,
    )
    from litellm.proxy.proxy_server import (
        llm_router,
        proxy_config,
        proxy_logging_obj,
        user_max_tokens,
        user_request_timeout,
        version,
    )
    from litellm.proxy.proxy_server import (
        user_api_base as proxy_user_api_base,
    )
    from litellm.proxy.proxy_server import (
        user_model as proxy_user_model,
    )
    from litellm.proxy.proxy_server import (
        user_temperature as proxy_user_temperature,
    )

    data: Final = await _request_data(request, user_api_key_dict)
    try:
        body_adapter.validate_python(_fields_checked_before_routing(data))
    except ValidationError as error:
        raise await _invalid_request(raw_data=data, error=error, user_api_key_dict=user_api_key_dict)
    general_settings: Final = _GENERAL_SETTINGS_ADAPTER.validate_python(proxy_general_settings)
    user_api_base: Final = _OPTIONAL_STRING_ADAPTER.validate_python(proxy_user_api_base)
    user_model: Final = _OPTIONAL_STRING_ADAPTER.validate_python(proxy_user_model)
    user_temperature: Final = _OPTIONAL_FLOAT_ADAPTER.validate_python(proxy_user_temperature)
    processor: Final = ProxyBaseLLMRequestProcessing(data=dict(data))
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type=route_type,
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=None,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as error:
        raise await processor.handle_llm_api_exception(
            e=error,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.post(
    "/v1/systemone",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["decisions"],
    summary="Ask named questions about a state (System One format)",
    responses={200: {"model": DecisionsResponse}},
    openapi_extra={"requestBody": _SYSTEMONE_REQUEST_BODY},
)
@router.post(
    "/systemone",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["decisions"],
    summary="Ask named questions about a state (System One format)",
    responses={200: {"model": DecisionsResponse}},
    openapi_extra={"requestBody": _SYSTEMONE_REQUEST_BODY},
)
async def systemone(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Judge a `state` against 1 to 128 named `questions` and get one calibrated answer per question name.

    Question types are `noul` (probability the answer is yes), `choice` (one label out of `criteria`, with
    `confidence` and `probabilities`), `score` (an index into the `criteria` levels, with `confidence`,
    `legend` and `probabilities`) and `box` (the image region the `instructions` describe, with `confidence`).
    TypeSafe models also take images in `assets`, each one referenced by its key in `state`. Requests that break
    these rules are rejected with a 400 before any provider is called. `model` is any decision model in the proxy model list. OpenAI decision models accept this format
    too, LiteLLM translates it and keeps the answers keyed by question name. Streaming is not supported.

    [Docs](https://docs.litellm.ai/docs/decisions)
    """
    return await _process_decisions(
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        body_adapter=_DECISIONS_REQUEST_BODY_ADAPTER,
        route_type="asystemone",
    )


@router.post(
    "/v1/decisions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["decisions"],
    summary="Ask questions about an input (OpenAI Decisions format)",
    responses={200: {"model": OpenAIDecisionResponse}},
    openapi_extra={"requestBody": _DECISIONS_REQUEST_BODY},
)
@router.post(
    "/decisions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["decisions"],
    summary="Ask questions about an input (OpenAI Decisions format)",
    responses={200: {"model": OpenAIDecisionResponse}},
    openapi_extra={"requestBody": _DECISIONS_REQUEST_BODY},
)
async def decisions(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Judge an `input` against 1 to 128 `questions` and get the answers back in the same order.

    Question types are `predicate` (yes/no with `probability`), `choice` (one of the `choices`, with
    `probabilities`), `score` (an index into `levels`, with `probabilities`) and `box` (the image region the
    `instructions` describe, with `confidence`). Requests that break these rules are rejected with a 400 before
    any provider is called. `model` is any decision model in the proxy
    model list. System One decision models accept this format too, LiteLLM translates the request and the
    answers. Streaming is not supported.

    [Docs](https://docs.litellm.ai/docs/decisions)
    """
    return await _process_decisions(
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        body_adapter=_OPENAI_DECISION_REQUEST_BODY_ADAPTER,
        route_type="adecisions",
    )
