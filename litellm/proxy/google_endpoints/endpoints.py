from collections.abc import Callable, Mapping
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.types import DecoratedCallable
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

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
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.proxy.common_utils.google_error_payload import google_error_body
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    dispatches_url_model,
    read_request_body,
)
from litellm.proxy.common_utils.meteorjson_response import MeteorJSONResponse
from litellm.proxy.common_utils.openai_error_payload import LITELLM_CALL_ID_HEADER
from litellm.proxy.common_utils.token_count_log import answered_with_litellm_call_id, rejected_token_count
from litellm.proxy.common_utils.token_count_settings import count_source_fields
from litellm.proxy.google_endpoints.embeddings import (
    BATCH_EMBED_BODY,
    EMBED_BODY,
    BatchEmbedContentsResponse,
    EmbedContentResponse,
    embedding_request,
    embedding_response,
)
from litellm.types.interactions import CancelInteractionResult, DeleteInteractionResult, InteractionsAPIResponse
from litellm.types.llms.vertex_ai import GenerateContentResponseBody, TokenCountDetailsResponse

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


class _GoogleGenerateContentRequest(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)
    contents: tuple[Mapping[str, JsonValue], ...]
    system_instruction: Mapping[str, JsonValue] | None = Field(default=None, alias="systemInstruction")
    tools: tuple[Mapping[str, JsonValue], ...] = ()
    tool_config: Mapping[str, JsonValue] | None = Field(default=None, alias="toolConfig")
    safety_settings: tuple[Mapping[str, JsonValue], ...] = Field(default=(), alias="safetySettings")
    generation_config: Mapping[str, JsonValue] | None = Field(default=None, alias="generationConfig")
    cached_content: str | None = Field(default=None, alias="cachedContent")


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


def _google_error_response(request: Request, error: ProxyException) -> JSONResponse:
    from litellm.proxy.proxy_server import (
        _close_dangling_otel_server_span,  # pyright: ignore[reportPrivateUsage]  # proxy_server keeps the span-close helper private; error JSONResponses returned by the route must stamp the OTel server span like the global ProxyException handler does
    )

    status_code: Final = int(error.code) if error.code is not None and error.code.isdigit() else 500
    _close_dangling_otel_server_span(request, status_code, exc=error)
    return JSONResponse(
        status_code=status_code,
        content=google_error_body(status_code, error.message),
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


_GOOGLE_EXAMPLE_CONTENTS: Final = ({"role": "user", "parts": [{"text": "Say hi in three words"}]},)
_GENERATE_CONTENT_REQUEST_BODY: Final = inline_request_body(
    _GoogleGenerateContentRequest, {"contents": _GOOGLE_EXAMPLE_CONTENTS}
)
_COUNT_TOKENS_REQUEST_BODY: Final = inline_request_body(
    _GoogleCountTokensRequest, {"contents": _GOOGLE_EXAMPLE_CONTENTS}
)


@router.post(
    "/v1beta/models/{model_name:path}:generateContent",
    dependencies=[Depends(user_api_key_auth)],
    openapi_extra={"requestBody": _GENERATE_CONTENT_REQUEST_BODY},
    responses={200: {"model": GenerateContentResponseBody}},
)
@router.post(
    "/v1/models/{model_name:path}:generateContent",
    dependencies=[Depends(user_api_key_auth)],
    openapi_extra={"requestBody": _GENERATE_CONTENT_REQUEST_BODY},
    responses={200: {"model": GenerateContentResponseBody}},
)
@router.post(
    "/models/{model_name:path}:generateContent",
    dependencies=[Depends(user_api_key_auth)],
    openapi_extra={"requestBody": _GENERATE_CONTENT_REQUEST_BODY},
    responses={200: {"model": GenerateContentResponseBody}},
)
@dispatches_url_model("model_name", "completion", group_alias="applied")
async def google_generate_content(
    request: Request,
    model_name: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Run one Gemini API generateContent request against any proxy model and return a GenerateContentResponse"""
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
    openapi_extra={"requestBody": _GENERATE_CONTENT_REQUEST_BODY},
    responses={
        200: {
            "description": "Server-sent events, each data line one GenerateContentResponse",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
@router.post(
    "/v1/models/{model_name:path}:streamGenerateContent",
    dependencies=[Depends(user_api_key_auth)],
    openapi_extra={"requestBody": _GENERATE_CONTENT_REQUEST_BODY},
    responses={
        200: {
            "description": "Server-sent events, each data line one GenerateContentResponse",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
@router.post(
    "/models/{model_name:path}:streamGenerateContent",
    dependencies=[Depends(user_api_key_auth)],
    openapi_extra={"requestBody": _GENERATE_CONTENT_REQUEST_BODY},
    responses={
        200: {
            "description": "Server-sent events, each data line one GenerateContentResponse",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
@dispatches_url_model("model_name", "completion", group_alias="applied")
async def google_stream_generate_content(
    request: Request,
    model_name: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Stream a Gemini API generateContent request as server-sent events, one GenerateContentResponse per event"""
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
    "/v1beta/models/{model_name:path}:embedContent",
    tags=["embeddings"],
    response_model=EmbedContentResponse,
    openapi_extra={"requestBody": EMBED_BODY},
)
@router.post(
    "/v1/models/{model_name:path}:embedContent",
    tags=["embeddings"],
    response_model=EmbedContentResponse,
    openapi_extra={"requestBody": EMBED_BODY},
)
@router.post(
    "/models/{model_name:path}:embedContent",
    tags=["embeddings"],
    response_model=EmbedContentResponse,
    openapi_extra={"requestBody": EMBED_BODY},
)
@dispatches_url_model("model_name", "completion", group_alias="applied")
async def google_embed_content(
    request: Request,
    model_name: str,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """Embed all parts of a Gemini content together as one vector."""
    return await _google_embeddings(request, model_name, fastapi_response, user_api_key_dict, batch=False)


@router.post(
    "/v1beta/models/{model_name:path}:batchEmbedContents",
    tags=["embeddings"],
    response_model=BatchEmbedContentsResponse,
    openapi_extra={"requestBody": BATCH_EMBED_BODY},
)
@router.post(
    "/v1/models/{model_name:path}:batchEmbedContents",
    tags=["embeddings"],
    response_model=BatchEmbedContentsResponse,
    openapi_extra={"requestBody": BATCH_EMBED_BODY},
)
@router.post(
    "/models/{model_name:path}:batchEmbedContents",
    tags=["embeddings"],
    response_model=BatchEmbedContentsResponse,
    openapi_extra={"requestBody": BATCH_EMBED_BODY},
)
@dispatches_url_model("model_name", "completion", group_alias="applied")
async def google_batch_embed_contents(
    request: Request,
    model_name: str,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """Return one embedding per Gemini content in request order."""
    return await _google_embeddings(request, model_name, fastapi_response, user_api_key_dict, batch=True)


async def _dispatch_embedding(
    processor: ProxyBaseLLMRequestProcessing,
    request: Request,
    model: str,
    fastapi_response: Response,
    caller: UserAPIKeyAuth,
) -> object:
    from litellm.proxy import proxy_server

    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=caller,
            route_type="aembedding",
            proxy_logging_obj=proxy_server.proxy_logging_obj,
            llm_router=proxy_server.llm_router,
            general_settings=dict(proxy_server.general_settings_view()),
            proxy_config=proxy_server.proxy_config,
            select_data_generator=proxy_server.select_data_generator,
            model=model,
            user_model=proxy_server.user_model_view(),
            user_request_timeout=proxy_server.user_request_timeout,
            user_api_base=proxy_server.user_api_base,
            version=proxy_server.version,
        )
    except Exception as error:
        raise await processor.handle_llm_api_exception(
            e=error,
            user_api_key_dict=caller,
            proxy_logging_obj=proxy_server.proxy_logging_obj,
            version=proxy_server.version,
        ) from error


async def _google_embeddings(
    request: Request, model: str, fastapi_response: Response, caller: UserAPIKeyAuth, *, batch: bool
) -> Response:
    body: Final = _DECODED_JSON.validate_python(await read_request_body(request=request))
    parsed: Final = embedding_request(model, body, batch=batch)
    if isinstance(parsed, ValidationError):
        return _google_error_response(request, _google_body_error(parsed))
    if isinstance(parsed, str):
        return JSONResponse(status_code=400, content=google_error_body(400, parsed))
    data, count = parsed
    processor: Final = ProxyBaseLLMRequestProcessing(data=dict(data), route_type="aembedding")
    try:
        result: Final = await _dispatch_embedding(processor, request, model, fastapi_response, caller)
    except ProxyException as exc:
        return _google_error_response(request, exc)
    translated: Final = embedding_response(result, count, batch=batch)
    if translated is None:
        return JSONResponse(status_code=502, content=google_error_body(502, "Expected one embedding per content."))
    return MeteorJSONResponse(content=translated, headers=fastapi_response.headers)


@router.post(
    "/v1beta/models/{model_name:path}:countTokens",
    dependencies=[Depends(user_api_key_auth)],
    response_model=TokenCountDetailsResponse,
    openapi_extra={"requestBody": _COUNT_TOKENS_REQUEST_BODY},
)
@router.post(
    "/v1/models/{model_name:path}:countTokens",
    dependencies=[Depends(user_api_key_auth)],
    response_model=TokenCountDetailsResponse,
    openapi_extra={"requestBody": _COUNT_TOKENS_REQUEST_BODY},
)
@router.post(
    "/models/{model_name:path}:countTokens",
    dependencies=[Depends(user_api_key_auth)],
    response_model=TokenCountDetailsResponse,
    openapi_extra={"requestBody": _COUNT_TOKENS_REQUEST_BODY},
)
@dispatches_url_model("model_name", "path", group_alias="ignored")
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
    from litellm.litellm_core_utils.core_helpers import canonical_drop_params, normalize_drop_params
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.proxy.litellm_pre_call_utils import request_routing_metadata, should_auto_drop_params_for_agentic_cli
    from litellm.proxy.proxy_server import count_request_tokens, proxy_config

    data: Final = await read_request_body(request=request)
    body: Final = canonical_drop_params(_REQUEST_BODY.validate_python(data))
    sent_drop_params: Final = (
        {"drop_params": True}
        if should_auto_drop_params_for_agentic_cli(
            request.headers.get("user-agent", ""), "drop_params" in body, proxy_config
        )
        else {"drop_params": normalize_drop_params(body["drop_params"])}
        if "drop_params" in body
        else {}
    )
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
            request_litellm_params=MappingProxyType(sent_drop_params),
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


_INTERACTIONS_COLLECTIONS: Final = ("/interactions", "/v1/interactions", "/v1beta/interactions")


def _interactions_route(
    method: str, suffix: str, response: type[BaseModel]
) -> Callable[[DecoratedCallable], DecoratedCallable]:
    def register(endpoint: DecoratedCallable) -> DecoratedCallable:
        for collection in _INTERACTIONS_COLLECTIONS:
            router.add_api_route(
                f"{collection}{suffix}",
                endpoint,
                methods=[method],
                dependencies=[Depends(user_api_key_auth)],
                response_class=MeteorJSONResponse,
                responses={200: {"model": response}},
                tags=["interactions"],
            )
        return endpoint

    return register


@_interactions_route("POST", "", InteractionsAPIResponse)
async def create_interaction(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a new interaction using Google's Interactions API.
    
    Per OpenAPI spec: POST /{api_version}/interactions
    
    Supports both model interactions and agent interactions:
    - Model: Provide `model` parameter (e.g., "gemini-2.5-flash")
    - Agent: Provide `agent` parameter (e.g., "deep-research-pro-preview-12-2025")
    
    Example:
    ```bash
    curl -X POST "http://localhost:4000/v1beta/interactions" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "gemini/gemini-2.5-flash",
            "input": "Hello, how are you?"
        }'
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

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="acreate_interaction",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=data.get("model"),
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


def _interaction_model_group(request: Request) -> str | None:
    return request.query_params.get("model") or request.headers.get(MODEL_ROUTING_HEADER_NAME)


@_interactions_route("GET", "/{interaction_id}", InteractionsAPIResponse)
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

    model: Final = _interaction_model_group(request)
    data: Final = {"interaction_id": interaction_id, "custom_llm_provider": "gemini", "model": model}

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="aget_interaction",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=model,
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


@_interactions_route("DELETE", "/{interaction_id}", DeleteInteractionResult)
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

    model: Final = _interaction_model_group(request)
    data: Final = {"interaction_id": interaction_id, "custom_llm_provider": "gemini", "model": model}

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="adelete_interaction",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=model,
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


@_interactions_route("POST", "/{interaction_id}/cancel", CancelInteractionResult)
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

    model: Final = _interaction_model_group(request)
    data: Final = {"interaction_id": interaction_id, "custom_llm_provider": "gemini", "model": model}

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="acancel_interaction",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=model,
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
