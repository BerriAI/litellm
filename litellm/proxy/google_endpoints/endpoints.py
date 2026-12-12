import json
from collections.abc import AsyncIterable, AsyncIterator, Mapping
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal, NamedTuple

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from litellm.interactions.id_utils import decode_interaction_id, encode_interaction_id
from litellm.litellm_core_utils.json_validation_rule import normalize_json_schema_types
from litellm.proxy._types import *
from litellm.proxy._types import ProxyException, TokenCountRequest
from litellm.proxy.auth.auth_utils import MODEL_ROUTING_HEADER_NAME
from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_auth
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    log_llm_api_exception,
    proxy_exception_from_http_exception,
    resolve_litellm_call_id,
)
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.common_utils.meteorjson_response import MeteorJSONResponse
from litellm.proxy.common_utils.openai_error_payload import LITELLM_CALL_ID_HEADER
from litellm.proxy.common_utils.token_count_log import answered_with_litellm_call_id, rejected_token_count
from litellm.proxy.common_utils.token_count_settings import count_source_fields
from litellm.router_rust.invoke.endpoints import PINNED_DEPLOYMENT_KEY
from litellm.types.llms.vertex_ai import TokenCountDetailsResponse

if TYPE_CHECKING:
    from litellm.router import Router
    from litellm.types.router import Deployment

_DECODED_JSON: Final = TypeAdapter(object)
_REQUEST_BODY: Final = TypeAdapter(Mapping[str, object])


def _google_repeated_field(value: JsonValue) -> JsonValue:
    match value:
        case None:
            return []
        case dict():
            return [value]
        case list():
            return [item for item in value if item is not None]
        case _:
            return value


def _google_content(value: JsonValue) -> JsonValue:
    match value:
        case {"parts": parts}:
            return {**value, "parts": _google_repeated_field(parts)}
        case _:
            return value


def _google_contents(value: JsonValue) -> JsonValue:
    match _google_repeated_field(value):
        case list() as contents:
            return [_google_content(content) for content in contents]
        case other:
            return other


_GOOGLE_PART_TEXT_AND_METADATA_FIELDS: Final = frozenset(
    {"text", "thought", "thoughtSignature", "thought_signature", "partMetadata", "part_metadata"}
)


def _google_part_has_non_text_content(part: Mapping[str, JsonValue]) -> bool:
    return any(field is not None for key, field in part.items() if key not in _GOOGLE_PART_TEXT_AND_METADATA_FIELDS)


def _is_media_only_part(part: JsonValue) -> bool:
    return isinstance(part, dict) and part.get("text") is None and _google_part_has_non_text_content(part)


def _google_system_part(value: JsonValue) -> JsonValue:
    match value:
        case dict() if _is_media_only_part(value):
            return {key: field for key, field in value.items() if key != "text"}
        case dict():
            return {"text": None, **value}
        case _:
            return value


_GOOGLE_REPEATED_FIELD: Final = BeforeValidator(_google_repeated_field)


class _GoogleCountTokensTextPart(BaseModel):
    model_config = ConfigDict(frozen=True)
    text: str | None


class _GoogleCountTokensSystemInstruction(BaseModel):
    model_config = ConfigDict(frozen=True)
    parts: Annotated[
        tuple[Annotated[_GoogleCountTokensTextPart, BeforeValidator(_google_system_part)], ...],
        _GOOGLE_REPEATED_FIELD,
    ] = ()


class _GoogleCountTokensFunctionDeclaration(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)
    name: str
    description: str | None = None
    parameters: JsonValue | None = None
    parameters_json_schema: JsonValue | None = Field(default=None, alias="parametersJsonSchema")


class _GoogleCountTokensTool(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)
    function_declarations: Annotated[tuple[_GoogleCountTokensFunctionDeclaration, ...], _GOOGLE_REPEATED_FIELD] = Field(
        default=(), alias="functionDeclarations"
    )


class _GoogleContentShape(BaseModel):
    model_config = ConfigDict(frozen=True)
    parts: tuple[JsonValue, ...] = ()


_GOOGLE_CONTENTS_SHAPE: Final[TypeAdapter[tuple[_GoogleContentShape, ...]]] = TypeAdapter(
    Annotated[tuple[_GoogleContentShape, ...], BeforeValidator(_google_contents)]
)


class _GoogleCountTokensRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)
    contents: Annotated[tuple[Mapping[str, JsonValue], ...], BeforeValidator(_google_contents)] = ()
    system_instruction: _GoogleCountTokensSystemInstruction | None = Field(default=None, alias="systemInstruction")
    tools: Annotated[tuple[_GoogleCountTokensTool, ...], _GOOGLE_REPEATED_FIELD] = ()


router: Final = APIRouter(
    tags=["google genai endpoints"],
)


def _input_schema(declaration: _GoogleCountTokensFunctionDeclaration) -> object:
    if declaration.parameters_json_schema is not None:
        return declaration.parameters_json_schema
    if declaration.parameters is not None:
        return normalize_json_schema_types(declaration.parameters)
    return {"type": "object", "properties": {}}


_COUNT_REQUEST_FIELDS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_GOOGLE_RPC_STATUS: Final = MappingProxyType(
    {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        409: "ABORTED",
        429: "RESOURCE_EXHAUSTED",
        499: "CANCELLED",
        501: "UNIMPLEMENTED",
        503: "UNAVAILABLE",
        504: "DEADLINE_EXCEEDED",
    }
)


def _google_error_response(request: Request, error: ProxyException) -> JSONResponse:
    from litellm.proxy.proxy_server import (
        _close_dangling_otel_server_span,  # pyright: ignore[reportPrivateUsage]  # proxy_server keeps the span-close helper private; error JSONResponses returned by the route must stamp the OTel server span like the global ProxyException handler does
    )

    status_code: Final = int(error.code) if error.code is not None and error.code.isdigit() else 500
    _close_dangling_otel_server_span(request, status_code, exc=error)
    status: Final = _GOOGLE_RPC_STATUS.get(status_code, "INTERNAL" if status_code >= 500 else "FAILED_PRECONDITION")
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": status_code, "message": error.message, "status": status}},
        headers=error.headers,
    )


_EXPECTED_JSON_KIND: Final = MappingProxyType(
    {
        "tuple_type": "a list",
        "list_type": "a list",
        "model_type": "an object",
        "model_attributes_type": "an object",
        "dict_type": "an object",
        "string_type": "a string",
    }
)


def _json_path(loc: tuple[int | str, ...]) -> str:
    return "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in loc).removeprefix(".")


def _google_body_error(error: ValidationError) -> ProxyException:
    detail: Final = error.errors()[0]
    kind: Final = _EXPECTED_JSON_KIND.get(detail["type"])
    reason: Final = f"expected {kind}" if kind else detail["msg"]
    match detail["loc"]:
        case (int(), *_):
            return ProxyException(
                message=f"Invalid {_json_path(('contents', *detail['loc']))}: {reason}",
                type="invalid_request_error",
                param="contents",
                code=400,
            )
        case (field, *_):
            return ProxyException(
                message=f"Invalid {_json_path(detail['loc'])}: {reason}",
                type="invalid_request_error",
                param=str(field),
                code=400,
            )
        case _:
            return ProxyException(
                message=f"Invalid request body: {detail['msg']}", type="invalid_request_error", param=None, code=400
            )


def _is_google_tool(tool: Mapping[str, JsonValue]) -> bool:
    return tool.keys().isdisjoint(("type", "name", "function"))


class _TokenCountExtras(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    tools: tuple[Mapping[str, JsonValue], ...] | None = None
    system: JsonValue = None


def _countable_system_instruction(value: JsonValue) -> JsonValue:
    match value:
        case {"parts": parts} if isinstance(items := _google_repeated_field(parts), list):
            return {**value, "parts": [part for part in items if not _is_media_only_part(part)]}
        case _:
            return value


def google_token_count_request(request: TokenCountRequest) -> TokenCountRequest | ProxyException:
    if request.contents is None or request.messages is not None:
        return request
    caller: Final = _TokenCountExtras.model_validate(request)
    try:
        google_request: Final = _google_count_tokens_request(
            request.model,
            {
                "contents": request.contents,
                "systemInstruction": _countable_system_instruction(request.system_instruction),
                "tools": caller.tools or (),
            },
        )
    except ValidationError as error:
        return _google_body_error(error)
    translated: Final = _TokenCountExtras.model_validate(google_request)
    return request.model_copy(
        update={
            "messages": google_request.messages,
            "system": caller.system if caller.system is not None else translated.system,
            "tools": [
                *(dict(tool) for tool in caller.tools or () if not _is_google_tool(tool)),
                *(dict(tool) for tool in translated.tools or ()),
            ]
            or None,
        }
    )


def _google_count_tokens_model(model_name: str, data: object) -> str:
    if model_name:
        return model_name
    body_model: Final = _REQUEST_BODY.validate_python(data).get("model")
    return body_model if isinstance(body_model, str) else ""


def _google_count_tokens_request(model_name: str, data: object) -> TokenCountRequest:
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    validated_data: Final = TypeAdapter(_GoogleCountTokensRequest).validate_python(data)
    _GOOGLE_CONTENTS_SHAPE.validate_python(validated_data.contents)
    counted_model: Final = _google_count_tokens_model(model_name, data)
    contents: Final = [dict(content) for content in validated_data.contents]
    messages: Final = _DECODED_JSON.validate_python(
        GoogleGenAIAdapter().translate_generate_content_to_completion(counted_model, contents).get("messages", [])
    )
    system: Final = (
        [
            {"type": "text", "text": part.text}
            for part in validated_data.system_instruction.parts
            if part.text is not None
        ]
        if validated_data.system_instruction is not None
        else None
    )
    declarations: Final = chain.from_iterable(tool.function_declarations for tool in validated_data.tools)
    tools: Final = [
        {
            "name": declaration.name,
            **({"description": declaration.description} if declaration.description is not None else {}),
            "input_schema": _input_schema(declaration),
        }
        for declaration in declarations
    ]
    return TokenCountRequest.model_validate(
        {
            "model": counted_model,
            "contents": contents,
            "messages": messages,
            "system": system,
            "tools": tools or None,
        }
    )


@router.post(
    "/v1beta/models/{model_name:path}:generateContent",
    dependencies=[Depends(user_api_key_auth)],
)
@router.post(
    "/models/{model_name:path}:generateContent",
    dependencies=[Depends(user_api_key_auth)],
)
async def google_generate_content(
    request: Request,
    model_name: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = await read_request_body(request=request)
    if "model" not in data:
        data["model"] = model_name

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="agenerate_content",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=model_name,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.post(
    "/v1beta/models/{model_name:path}:streamGenerateContent",
    dependencies=[Depends(user_api_key_auth)],
)
@router.post(
    "/models/{model_name:path}:streamGenerateContent",
    dependencies=[Depends(user_api_key_auth)],
)
async def google_stream_generate_content(
    request: Request,
    model_name: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = await read_request_body(request=request)
    if "model" not in data:
        data["model"] = model_name
    data["stream"] = True
    # google-genai SDK (?alt=sse) must not receive OpenAI's data: [DONE] terminator.
    data["_litellm_skip_openai_stream_done"] = True
    data["_litellm_raw_sse_stream"] = True

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="agenerate_content_stream",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=model_name,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.post(
    "/v1beta/models/{model_name:path}:countTokens",
    dependencies=[Depends(user_api_key_auth)],
    response_model=TokenCountDetailsResponse,
)
@router.post(
    "/models/{model_name:path}:countTokens",
    dependencies=[Depends(user_api_key_auth)],
    response_model=TokenCountDetailsResponse,
)
async def google_count_tokens(
    request: Request,
    model_name: str,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    ```json
    return {
        "totalTokens": 31,
        "totalBillableCharacters": 96,
        "promptTokensDetails": [
            {
            "modality": "TEXT",
            "tokenCount": 31
            }
        ]
    }
    ```
    """
    litellm_call_id: Final = resolve_litellm_call_id(request.headers.get(LITELLM_CALL_ID_HEADER))
    return await answered_with_litellm_call_id(
        _google_count_tokens(request, model_name, litellm_call_id, user_api_key_dict),
        litellm_call_id,
        request,
        fastapi_response,
    )


async def _google_count_tokens(
    request: Request, model_name: str, litellm_call_id: str, caller: UserAPIKeyAuth
) -> JSONResponse | TokenCountDetailsResponse:
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.proxy.litellm_pre_call_utils import request_routing_metadata
    from litellm.proxy.proxy_server import count_request_tokens

    data: Final = await read_request_body(request=request)
    try:
        token_request: Final = _google_count_tokens_request(model_name, data)
    except ValidationError:
        return rejected_token_count(
            _google_error_response(
                request,
                ProxyException(
                    message="Invalid Google countTokens request body",
                    type="invalid_request_error",
                    param=None,
                    code=400,
                ),
            ),
            litellm_call_id,
            model_name,
        )

    try:
        token_response: Final = await count_request_tokens(
            request=token_request,
            call_endpoint=True,
            litellm_call_id=litellm_call_id,
            caller=caller,
            request_routing=request_routing_metadata(request, _COUNT_REQUEST_FIELDS.validate_python(data), caller),
        )
    except ProxyException as error:
        return _google_error_response(request, error)
    except HTTPException as error:
        return _google_error_response(request, proxy_exception_from_http_exception(error, {}))
    except Exception as error:
        log_llm_api_exception(error, litellm_call_id)
        return _google_error_response(
            request,
            ProxyException(message="Internal server error", type="internal_server_error", param=None, code=500),
        )
    original_response: Final[dict] = token_response.original_response or {}
    counted: Final[TokenCountDetailsResponse] = {
        "totalTokens": original_response.get("totalTokens") or token_response.total_tokens or 0,
        "promptTokensDetails": original_response.get("promptTokensDetails", []),
        **count_source_fields(token_response),
    }
    return counted


# ============================================================
# Google Interactions API Endpoints
# Per OpenAPI spec: https://ai.google.dev/static/api/interactions.openapi.json
# ============================================================


@router.post(
    "/v1beta/interactions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["interactions"],
)
@router.post(
    "/interactions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["interactions"],
)
async def create_interaction(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a new interaction using Google\x27s Interactions API.

    Per OpenAPI spec: POST /{api_version}/interactions

    Supports both model interactions and agent interactions:
    - Model: Provide `model` parameter (e.g., "gemini-2.5-flash")
    - Agent: Provide `agent` parameter (e.g., "deep-research-pro-preview-12-2025")

    Example:
    ```bash
    curl -X POST "http://localhost:4000/v1beta/interactions" \\
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \\
        -H "Content-Type: application/json" \\
        -d \x27{
            "model": "gemini/gemini-2.5-flash",
            "input": "Hello, how are you?"
        }\x27
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = await read_request_body(request=request)

    # Default to gemini provider for interactions
    if "custom_llm_provider" not in data:
        data["custom_llm_provider"] = "gemini"

    if PINNED_DEPLOYMENT_KEY in data:
        del data[PINNED_DEPLOYMENT_KEY]
    prepared: Final = _prepare_create_interaction_routing(data, llm_router, user_api_key_dict)
    if prepared.previous_interaction_id is not None:
        data["previous_interaction_id"] = prepared.previous_interaction_id
    if prepared.model_override is not None:
        data["model"] = prepared.model_override
    if prepared.pinned_deployment_id is not None:
        data[PINNED_DEPLOYMENT_KEY] = prepared.pinned_deployment_id
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        response: Final = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="acreate_interaction",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=prepared.routing_model,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        return _encode_interaction_payload(response, _routed_deployment_id(response, fastapi_response))


class _ResolvedInteractionTarget(NamedTuple):
    routing_model: str | None
    pinned_deployment_id: str | None = None


class _PreparedInteractionRouting(NamedTuple):
    routing_model: str | None
    previous_interaction_id: str | None = None
    model_override: str | None = None
    pinned_deployment_id: str | None = None


def _effective_allowed_models(user_api_key_dict: UserAPIKeyAuth) -> tuple[str, ...]:
    raw_models: Final = tuple(user_api_key_dict.models or ())
    raw_team_models: Final = tuple(user_api_key_dict.team_models or ())
    effective: Final = (
        raw_team_models if SpecialModelNames.all_team_models.value in raw_models else (*raw_models, *raw_team_models)
    )
    return tuple(dict.fromkeys(m for m in effective if m != SpecialModelNames.all_team_models.value))


def _assert_interaction_deployment_accessible(
    *,
    deployment: "Deployment",
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: "Router",
) -> None:
    allowed: Final = _effective_allowed_models(user_api_key_dict)
    if not allowed or SpecialModelNames.all_proxy_models.value in allowed:
        return

    group: Final = deployment.model_name
    team_public: Final = deployment.model_info.team_public_model_name
    deployment_id: Final = deployment.model_info.id
    if group in allowed or (team_public is not None and team_public in allowed) or deployment_id in allowed:
        return

    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    group_access_groups: Final = llm_router.registry().access_groups(
        model_name=group, team_id=user_api_key_dict.team_id
    )
    patterns: Final = tuple(model for model in allowed if model not in group_access_groups)
    if model_matches_any_wildcard_pattern_in_list(group, patterns) or (
        team_public is not None and model_matches_any_wildcard_pattern_in_list(team_public, patterns)
    ):
        return

    matched_groups: Final = frozenset(group_access_groups).intersection(allowed)
    dep_groups: Final = frozenset(deployment.model_info.access_groups or ())
    if matched_groups and dep_groups.intersection(matched_groups):
        return

    raise HTTPException(status_code=400, detail=f"Deployment '{deployment_id}' is not accessible")


def _resolve_interaction_target(
    *,
    selector: str | None,
    encoded_deployment_id: str | None,
    llm_router: object,
    user_api_key_dict: UserAPIKeyAuth,
) -> _ResolvedInteractionTarget:
    from litellm.router import Router  # noqa: PLC0415  # cycle-avoidance inline import

    if encoded_deployment_id is None:
        return _ResolvedInteractionTarget(routing_model=selector)

    if not isinstance(llm_router, Router):
        return _ResolvedInteractionTarget(routing_model=selector or encoded_deployment_id)

    deployment: Final = llm_router.registry().deployment(encoded_deployment_id)
    if deployment is None:
        if not selector:
            raise HTTPException(status_code=400, detail=f"Deployment '{encoded_deployment_id}' not found")
        return _ResolvedInteractionTarget(routing_model=selector)

    matches_group: Final = not selector or selector in (
        deployment.model_name,
        deployment.model_info.team_public_model_name,
    )
    if not matches_group:
        return _ResolvedInteractionTarget(routing_model=selector)

    _assert_interaction_deployment_accessible(
        deployment=deployment,
        user_api_key_dict=user_api_key_dict,
        llm_router=llm_router,
    )
    routing_model: Final = (
        selector
        if selector
        and selector == deployment.model_info.team_public_model_name
        and selector not in llm_router.registry().index("model_name")
        else deployment.model_name
    )
    return _ResolvedInteractionTarget(
        routing_model=routing_model,
        pinned_deployment_id=encoded_deployment_id,
    )


def _prepare_create_interaction_routing(
    data: Mapping[str, object],
    llm_router: object,
    user_api_key_dict: UserAPIKeyAuth,
) -> _PreparedInteractionRouting:
    typed_data: Final = _REQUEST_BODY.validate_python(data)
    raw_model: Final = typed_data.get("model")
    explicit_model: Final = raw_model if isinstance(raw_model, str) else None
    raw_prev: Final = typed_data.get("previous_interaction_id")
    if not isinstance(raw_prev, str):
        return _PreparedInteractionRouting(routing_model=explicit_model)
    decoded_prev: Final = decode_interaction_id(raw_prev)
    prev_deployment_id: Final = decoded_prev["deployment_id"]
    if prev_deployment_id is None:
        return _PreparedInteractionRouting(routing_model=explicit_model)
    raw_prev_id: Final = decoded_prev["interaction_id"]
    target: Final = _resolve_interaction_target(
        selector=explicit_model,
        encoded_deployment_id=prev_deployment_id,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
    )
    return _PreparedInteractionRouting(
        routing_model=target.routing_model,
        previous_interaction_id=raw_prev_id,
        model_override=target.routing_model if target.pinned_deployment_id is not None else None,
        pinned_deployment_id=target.pinned_deployment_id,
    )


def _interaction_model_group(request: Request) -> str | None:
    return request.query_params.get("model") or request.headers.get(MODEL_ROUTING_HEADER_NAME)


def _routed_deployment_id(response: object, fastapi_response: Response) -> str | None:
    header_id: Final = fastapi_response.headers.get("x-litellm-model-id")
    if header_id:
        return header_id
    if isinstance(response, Response):
        resp_header_id: Final = response.headers.get("x-litellm-model-id")
        if resp_header_id:
            return resp_header_id
    hidden_params: Final[object] = getattr(response, "hidden_params", None)
    if isinstance(hidden_params, Mapping):
        try:
            typed_hidden: Final = _REQUEST_BODY.validate_python(hidden_params)
        except ValidationError:
            return None
        model_id: Final = typed_hidden.get("model_id")
        if isinstance(model_id, str) and model_id:
            return model_id
    return None


def _validate_mapping(value: object) -> Mapping[str, object] | None:
    try:
        return _REQUEST_BODY.validate_python(value)
    except ValidationError:
        return None


def _rewrite_interaction_mapping_ids(payload: Mapping[str, object], deployment_id: str) -> Mapping[str, object]:
    updates: Final[dict[str, object]] = {}  # mutable-ok: built locally and returned as Mapping
    raw_id: Final = payload.get("id")
    if isinstance(raw_id, str) and raw_id:
        updates["id"] = encode_interaction_id(raw_id, deployment_id)
    raw_iid: Final = payload.get("interaction_id")
    if isinstance(raw_iid, str) and raw_iid:
        updates["interaction_id"] = encode_interaction_id(raw_iid, deployment_id)
    typed_nested: Final = _validate_mapping(payload.get("interaction"))
    if typed_nested is not None:
        nested_id: Final = typed_nested.get("id")
        if isinstance(nested_id, str) and nested_id:
            updates["interaction"] = {**typed_nested, "id": encode_interaction_id(nested_id, deployment_id)}
    return {**payload, **updates} if updates else payload


def _rewrite_sse_line(line: str, deployment_id: str) -> str:
    if not line.startswith("data: "):
        return line
    body: Final = line.removeprefix("data: ")
    stripped: Final = body.strip()
    if not stripped.startswith("{"):
        return line
    try:
        parsed: Final = _REQUEST_BODY.validate_json(stripped)
    except ValidationError:
        return line
    rewritten: Final = _rewrite_interaction_mapping_ids(parsed, deployment_id)
    if rewritten is parsed:
        return line
    trailing: Final = "\r\n" if body.endswith("\r\n") else ("\n" if body.endswith("\n") else "")
    encoded_json: Final = json.dumps(rewritten, separators=(",", ":"))
    return f"data: {encoded_json}{trailing}"


async def _encode_interaction_sse_stream(
    body_iterator: AsyncIterable[str | bytes | memoryview], deployment_id: str
) -> AsyncIterator[str]:
    buffer = ""  # rebind-ok: incremental SSE line buffering across stream chunks
    async for raw_chunk in body_iterator:
        if isinstance(raw_chunk, bytes):
            text = raw_chunk.decode("utf-8", errors="replace")
        elif isinstance(raw_chunk, memoryview):
            text = bytes(raw_chunk).decode("utf-8", errors="replace")
        else:
            text = raw_chunk
        buffer += text
        while "\n" in buffer:
            idx = buffer.index("\n") + 1
            line = buffer[:idx]
            buffer = buffer[idx:]
            yield _rewrite_sse_line(line, deployment_id)
    if buffer:
        yield _rewrite_sse_line(buffer, deployment_id)


def _encode_interaction_payload(payload: object, deployment_id: str | None) -> object:
    if not deployment_id:
        return payload
    if isinstance(payload, StreamingResponse):
        passthrough_headers: Final = {k: v for k, v in payload.headers.items() if k.lower() != "content-type"}
        return StreamingResponse(
            content=_encode_interaction_sse_stream(payload.body_iterator, deployment_id),
            status_code=payload.status_code,
            headers=passthrough_headers,
            media_type=payload.media_type,
            background=payload.background,
        )
    typed_payload: Final = _validate_mapping(payload)
    if typed_payload is not None:
        return _rewrite_interaction_mapping_ids(typed_payload, deployment_id)
    if isinstance(payload, BaseModel) and hasattr(payload, "id"):
        raw_id: Final[object] = getattr(payload, "id", None)
        if isinstance(raw_id, str) and raw_id:
            return payload.model_copy(update={"id": encode_interaction_id(raw_id, deployment_id)})
    return payload


async def _run_interaction_by_id(
    *,
    request: Request,
    interaction_id: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    route_type: Literal["aget_interaction", "adelete_interaction", "acancel_interaction"],
) -> object:
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    decoded: Final = decode_interaction_id(interaction_id)
    encoded_deployment_id: Final = decoded["deployment_id"]
    target: Final = _resolve_interaction_target(
        selector=_interaction_model_group(request),
        encoded_deployment_id=encoded_deployment_id,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
    )
    data: Final = {
        "interaction_id": decoded["interaction_id"],
        "custom_llm_provider": "gemini",
        "model": target.routing_model,
        **({PINNED_DEPLOYMENT_KEY: target.pinned_deployment_id} if target.pinned_deployment_id is not None else {}),
    }

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        response: Final = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type=route_type,
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=target.routing_model,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        if encoded_deployment_id is not None and route_type in ("aget_interaction", "acancel_interaction"):
            return _encode_interaction_payload(
                response, _routed_deployment_id(response, fastapi_response) or encoded_deployment_id
            )
        return response


@router.get(
    "/v1beta/interactions/{interaction_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["interactions"],
)
@router.get(
    "/interactions/{interaction_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["interactions"],
)
async def get_interaction(
    request: Request,
    interaction_id: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get an interaction by ID.

    Per OpenAPI spec: GET /{api_version}/interactions/{interaction_id}
    """
    return await _run_interaction_by_id(
        request=request,
        interaction_id=interaction_id,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        route_type="aget_interaction",
    )


@router.delete(
    "/v1beta/interactions/{interaction_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["interactions"],
)
@router.delete(
    "/interactions/{interaction_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["interactions"],
)
async def delete_interaction(
    request: Request,
    interaction_id: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete an interaction by ID.

    Per OpenAPI spec: DELETE /{api_version}/interactions/{interaction_id}
    """
    return await _run_interaction_by_id(
        request=request,
        interaction_id=interaction_id,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        route_type="adelete_interaction",
    )


@router.post(
    "/v1beta/interactions/{interaction_id}/cancel",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["interactions"],
)
@router.post(
    "/interactions/{interaction_id}/cancel",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["interactions"],
)
async def cancel_interaction(
    request: Request,
    interaction_id: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Cancel an interaction by ID.

    Per OpenAPI spec: POST /{api_version}/interactions/{interaction_id}/cancel
    """
    return await _run_interaction_by_id(
        request=request,
        interaction_id=interaction_id,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        route_type="acancel_interaction",
    )
