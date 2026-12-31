import base64
import copy
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias

from fastapi import APIRouter, Depends, Request, Response, Security
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from python_multipart.multipart import parse_options_header
from starlette.datastructures import FormData, UploadFile

from litellm.decisions.google_format import (
    GOOGLE_REQUEST_KEY,
    GoogleDecisionsRequest,
    GoogleDecisionsResponse,
    InvalidGoogleDecisionsRequest,
    google_response,
    systemone_request,
)
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.token_counter import get_image_type
from litellm.llms.base_llm.decisions.transformation import without_raw_prompt_cache_breakpoints
from litellm.proxy._types import ProxyException
from litellm.proxy.auth.user_api_key_auth import (
    UserAPIKeyAuth,
    api_key_header,
    custom_litellm_key_header,
    run_pre_body_auth_checks,
    user_api_key_auth,
)
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.custom_openapi_spec import FormJsonPart, inline_request_body
from litellm.proxy.common_utils.http_parsing_utils import (
    FORM_JSON_PART,
    cache_form_as_served_body,
    is_form_content_type,
    is_multipart_content_type,
    read_request_body,
)
from litellm.proxy.common_utils.meteorjson_response import MeteorJSONResponse
from litellm.types.decisions import (
    DecisionsFormRequest,
    DecisionsRequest,
    DecisionsRequestBody,
    DecisionsResponse,
    OpenAIDecisionInput,
    OpenAIDecisionRequest,
    OpenAIDecisionResponse,
)
from litellm.types.extraction import ExtractionRequest, ExtractionRequestBody, ExtractionResponse

router: Final = APIRouter()
_REQUEST_DATA_ADAPTER: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_FORM_ASSETS_ADAPTER: Final[TypeAdapter[Mapping[str, Mapping[str, JsonValue]]]] = TypeAdapter(
    Mapping[str, Mapping[str, JsonValue]]
)
_DECISIONS_REQUEST_BODY_ADAPTER: Final[TypeAdapter[DecisionsRequestBody]] = TypeAdapter(DecisionsRequestBody)


class _OpenAIFormatBody(BaseModel):
    input: OpenAIDecisionInput
    state: None = None

    model_config = ConfigDict(extra="allow", frozen=True, title="OpenAI format Decisions request")


_OPENAI_FORMAT_BODY_ADAPTER: Final[TypeAdapter[_OpenAIFormatBody]] = TypeAdapter(_OpenAIFormatBody)
_EXTRACTION_REQUEST_BODY_ADAPTER: Final[TypeAdapter[ExtractionRequestBody]] = TypeAdapter(ExtractionRequestBody)
_DECISIONS_RESPONSE_ADAPTER: Final[TypeAdapter[DecisionsResponse]] = TypeAdapter(DecisionsResponse)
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
    form_json_part=FormJsonPart(FORM_JSON_PART, DecisionsFormRequest),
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
_GOOGLE_REQUEST_BODY: Final = inline_request_body(
    GoogleDecisionsRequest,
    {
        "model": "gemini-decision-2",
        "input": [
            {
                "type": "text",
                "text": "Customer wrote: I was charged twice for order #4411 and want one charge refunded.",
            }
        ],
        "questions": {
            "is_refund_request": {
                "type": "noul",
                "instructions": "Is the customer asking for a refund?",
                "criteria": {"true_description": "asks for money back", "false_description": "anything else"},
            },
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
_EXTRACTION_REQUEST_BODY: Final = inline_request_body(
    ExtractionRequest,
    {
        "model": "clairic",
        "state": "Invoice #4471 from Acme Tools, dated 2026-03-03. 12 hammers. Total $174. Payment due in 30 days.",
        "fields": {
            "vendor": {"type": "text", "instructions": "Who sent the invoice?"},
            "invoice_date": {"type": "date"},
            "total": {"type": "number", "unit": "USD"},
            "items": {"type": "list", "items": "text", "instructions": "What was bought?"},
            "days_to_pay": {"type": "estimate", "min": 0, "max": 90},
        },
    },
)
_ApiName: TypeAlias = Literal["Decisions", "Extraction"]
_RouteType: TypeAlias = Literal["adecisions", "asystemone", "aextraction"]


def _api_name(route_type: _RouteType) -> _ApiName:
    return "Extraction" if route_type == "aextraction" else "Decisions"


async def _invalid_request(
    raw_data: Mapping[str, object],
    error: ValidationError | str,
    user_api_key_dict: UserAPIKeyAuth,
    route_type: _RouteType,
) -> Exception:
    from litellm.proxy.proxy_server import proxy_logging_obj, version

    return await ProxyBaseLLMRequestProcessing(data=dict(raw_data), route_type=route_type).handle_llm_api_exception(
        e=BadRequestError(
            message=f"Invalid {_api_name(route_type)} request: {error}",
            model=str(raw_data.get("model", "")),
            llm_provider="",
        ),
        user_api_key_dict=user_api_key_dict,
        proxy_logging_obj=proxy_logging_obj,
        version=version,
    )


_FIELDS_CHECKED_AFTER_ROUTING: Final = frozenset(
    {
        "safety_identifier",
        "prompt_cache_key",
        "prompt_cache_options",
        "images",
        "assets",
        "audio",
        "videos",
        "documents",
    }
)


def _fields_checked_before_routing(data: Mapping[str, object], route_type: _RouteType) -> Mapping[str, object]:
    if route_type == "aextraction":
        return data
    return MappingProxyType(
        {
            key: without_raw_prompt_cache_breakpoints(value) if key == "input" else value
            for key, value in data.items()
            if key not in _FIELDS_CHECKED_AFTER_ROUTING
        }
    )


_DEPLOYMENT_ONLY_FIELDS: Final = frozenset({"model_info", "use_litellm_proxy", GOOGLE_REQUEST_KEY})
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


@dataclass(frozen=True, slots=True)
class _FormBody:
    data: Mapping[str, JsonValue]
    files: Mapping[str, UploadFile | bytes]


@dataclass(frozen=True, slots=True)
class _InvalidFormBody:
    message: str


_SystemOneFormBody: TypeAlias = _FormBody | _InvalidFormBody | None


async def _part_bytes(part: UploadFile | str) -> bytes:
    if isinstance(part, str):
        return part.encode()
    return await part.read()


def _form_charset(content_type: str) -> str:
    _, params = parse_options_header(content_type)
    charset: Final = params.get(b"charset")
    return "utf-8" if charset is None else charset.decode("latin-1")


def _encoded(text: str, charset: str) -> bytes | None:
    try:
        return text.encode(charset)
    except (UnicodeError, LookupError):
        return None


def _decodes(data: bytes, charset: str) -> bool:
    try:
        data.decode(charset)
    except (UnicodeError, LookupError):
        return False
    return True


def _text_part_bytes(text: str, charset: str) -> bytes:
    # Starlette decodes a part sent without a filename with the request's charset, or as Latin-1 when that fails
    latin1: Final = _encoded(text, "latin-1")
    if latin1 is not None and not _decodes(latin1, charset):
        return latin1
    declared: Final = _encoded(text, charset)
    return text.encode() if declared is None else declared


async def _asset_bytes(part: UploadFile | bytes) -> bytes:
    return part if isinstance(part, bytes) else await part.read()


def _claimed_part(asset: Mapping[str, JsonValue]) -> str | None:
    part: Final = asset.get("part")
    return part if isinstance(part, str) else None


def _form_assets(assets: JsonValue) -> Mapping[str, Mapping[str, JsonValue]]:
    try:
        return _FORM_ASSETS_ADAPTER.validate_python(assets)
    except ValidationError:
        return {}


async def _inline_asset(
    asset: Mapping[str, JsonValue], files: Mapping[str, UploadFile | bytes]
) -> Mapping[str, JsonValue]:
    part: Final = _claimed_part(asset)
    if part is None:
        return asset
    image: Final = await _asset_bytes(files[part])
    detected_format: Final = get_image_type(image)
    return {
        **{key: value for key, value in asset.items() if key != "part"},
        **({} if detected_format is None else {"format": detected_format}),
        "data_base64": base64.b64encode(image).decode(),
    }


async def _inlined_form_data(
    data: Mapping[str, JsonValue], files: Mapping[str, UploadFile | bytes]
) -> Mapping[str, JsonValue]:
    if len(files) == 0:
        return data
    assets: Final = _form_assets(data.get("assets"))
    return {
        **data,
        "assets": {name: dict(await _inline_asset(asset, files)) for name, asset in assets.items()},
    }


def _paired_form_body(
    body: Mapping[str, JsonValue], parts: tuple[tuple[str, UploadFile | bytes], ...]
) -> _FormBody | _InvalidFormBody:
    repeated: Final = sorted(name for name, count in Counter(name for name, _ in parts).items() if count > 1)
    if len(repeated) > 0:
        return _InvalidFormBody(f"every part after `{FORM_JSON_PART}` needs its own name, but {repeated} repeat")
    assets: Final = _form_assets(body.get("assets"))
    claimed: Final = tuple(part for asset in assets.values() if (part := _claimed_part(asset)) is not None)
    if Counter(claimed) != Counter(name for name, _ in parts):
        return _InvalidFormBody(
            f"every part after `{FORM_JSON_PART}` must be named by exactly one asset's `part`, but the parts are "
            + f"{sorted(name for name, _ in parts)} and the assets name {sorted(claimed)}"
        )
    return _FormBody(body, MappingProxyType(dict(parts)))


async def _form_body(form: FormData, charset: str) -> _FormBody | _InvalidFormBody:
    items: Final = form.multi_items()
    request_parts: Final = tuple(value for name, value in items if name == FORM_JSON_PART)
    if len(request_parts) != 1:
        return _InvalidFormBody(f"a multipart body needs exactly one `{FORM_JSON_PART}` part holding the JSON")
    try:
        body: Final = _REQUEST_DATA_ADAPTER.validate_json(await _part_bytes(request_parts[0]))
    except ValidationError as error:
        return _InvalidFormBody(f"the `{FORM_JSON_PART}` part must be a JSON object: {error}")
    parts: Final = tuple(
        (name, value if isinstance(value, UploadFile) else _text_part_bytes(value, charset))
        for name, value in items
        if name != FORM_JSON_PART
    )
    return _paired_form_body(body, parts)


async def _systemone_form_body(
    request: Request,
    api_key: Annotated[str | None, Security(api_key_header)],
    custom_key_header: Annotated[str | None, Security(custom_litellm_key_header)],
) -> _SystemOneFormBody:
    if not is_multipart_content_type(request.headers.get("content-type", "")):
        return None
    await run_pre_body_auth_checks(request=request, api_key=api_key, custom_litellm_key_header=custom_key_header)
    try:
        await read_request_body(request, uncapped_form_fields=True)
    except ProxyException as unreadable:
        return _InvalidFormBody(unreadable.message)
    form_body: Final = await _form_body(await request.form(), _form_charset(request.headers.get("content-type", "")))
    if isinstance(form_body, _FormBody):
        cache_form_as_served_body(request, copy.deepcopy(form_body.data))
    return form_body


async def _json_request_data(
    request: Request, user_api_key_dict: UserAPIKeyAuth, route_type: _RouteType
) -> Mapping[str, JsonValue]:
    if is_form_content_type(request.headers.get("content-type", "")):
        raise await _invalid_request(
            raw_data={}, error="the body must be JSON", user_api_key_dict=user_api_key_dict, route_type=route_type
        )
    try:
        return _REQUEST_DATA_ADAPTER.validate_json(await request.body())
    except ValidationError as error:
        raise await _invalid_request(
            raw_data={}, error=error, user_api_key_dict=user_api_key_dict, route_type=route_type
        )


def _with_authorized_model(
    sent: Mapping[str, JsonValue], authorized: Mapping[str, JsonValue]
) -> Mapping[str, JsonValue]:
    if "model" not in authorized:
        return sent
    return {**sent, "model": authorized["model"]}


async def _request_body(
    request: Request, form_body: _SystemOneFormBody, user_api_key_dict: UserAPIKeyAuth, route_type: _RouteType
) -> Mapping[str, JsonValue]:
    match form_body:
        case _FormBody(data=data, files=files):
            authorized_data: Final = _REQUEST_DATA_ADAPTER.validate_python(await read_request_body(request))
            return await _inlined_form_data(_with_authorized_model(data, authorized_data), files)
        case _InvalidFormBody(message=message):
            raise await _invalid_request(
                raw_data={}, error=message, user_api_key_dict=user_api_key_dict, route_type=route_type
            )
        case None:
            return await _json_request_data(request, user_api_key_dict, route_type)


async def _request_data(
    request: Request, form_body: _SystemOneFormBody, user_api_key_dict: UserAPIKeyAuth, route_type: _RouteType
) -> Mapping[str, JsonValue]:
    return _without_deployment_only_fields(await _request_body(request, form_body, user_api_key_dict, route_type))


async def _process_decisions(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    body_adapter: (
        TypeAdapter[DecisionsRequestBody] | TypeAdapter[_OpenAIFormatBody] | TypeAdapter[ExtractionRequestBody]
    ),
    route_type: _RouteType,
    form_body: _SystemOneFormBody,
) -> object:
    return await _process_decisions_data(
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        body_adapter=body_adapter,
        route_type=route_type,
        data=await _request_data(request, form_body, user_api_key_dict, route_type),
    )


async def _process_decisions_data(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    body_adapter: (
        TypeAdapter[DecisionsRequestBody] | TypeAdapter[_OpenAIFormatBody] | TypeAdapter[ExtractionRequestBody]
    ),
    route_type: _RouteType,
    data: Mapping[str, JsonValue],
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

    try:
        body_adapter.validate_python(_fields_checked_before_routing(data, route_type))
    except ValidationError as error:
        raise await _invalid_request(
            raw_data=data, error=error, user_api_key_dict=user_api_key_dict, route_type=route_type
        )
    general_settings: Final = _GENERAL_SETTINGS_ADAPTER.validate_python(proxy_general_settings)
    user_api_base: Final = _OPTIONAL_STRING_ADAPTER.validate_python(proxy_user_api_base)
    user_model: Final = _OPTIONAL_STRING_ADAPTER.validate_python(proxy_user_model)
    user_temperature: Final = _OPTIONAL_FLOAT_ADAPTER.validate_python(proxy_user_temperature)
    takes_generation_settings: Final = route_type not in ("adecisions", "aextraction")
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
            user_temperature=user_temperature if takes_generation_settings else None,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens if takes_generation_settings else None,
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
    dependencies=[Depends(_systemone_form_body), Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["decisions"],
    summary="Ask named questions about a state (System One format)",
    responses={200: {"model": DecisionsResponse}},
    openapi_extra={"requestBody": _SYSTEMONE_REQUEST_BODY},
)
@router.post(
    "/systemone",
    dependencies=[Depends(_systemone_form_body), Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["decisions"],
    summary="Ask named questions about a state (System One format)",
    responses={200: {"model": DecisionsResponse}},
    openapi_extra={"requestBody": _SYSTEMONE_REQUEST_BODY},
)
async def systemone(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    form_body: Annotated[_SystemOneFormBody, Depends(_systemone_form_body)],
):
    """
    Judge a `state` against one or more named `questions` and get one calibrated answer per question name.

    Question types are `noul` (probability the answer is yes), `choice` (one label out of `criteria`, with
    `confidence` and `probabilities`, or with `multiple` set the `choices` at 0.5 or above and each one's
    probability), `score` (an index into the `criteria` levels, with `confidence`, `legend` and `probabilities`)
    and `box` (the image region the `instructions` describe with its `confidence`, or null when the model finds
    no such object, plus a `found` score when the provider sends one).
    TypeSafe, Eevo and Bivia models also take images in `assets`, each one referenced by its key in `state`. A
    `multipart/form-data` body works too, the way the TypeSafe SDK sends images: the JSON goes in a `request` part,
    and each asset names the file part holding its image in `part`. Requests that break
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
        form_body=form_body,
    )


@router.post(
    "/v1/decisions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["decisions"],
    summary="Ask questions about an input (OpenAI Decisions format)",
    responses={200: {"model": OpenAIDecisionResponse}},
    openapi_extra={"requestBody": _DECISIONS_REQUEST_BODY},
)
@router.post(
    "/decisions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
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
    Judge an `input` against one or more `questions` and get the answers back in the same order.

    Question types are `predicate` (yes/no with `probability`), `choice` (one of the `choices`, with
    `probabilities`), `score` (an index into `levels`, with `probabilities`) and `box` (the image region the
    `instructions` describe with its `confidence`, or null when the model finds no such object, plus a `found`
    score when the provider sends one). `model` is any decision model in the proxy model list. `input` is
    checked against the schema below, and an item type or item field outside it is rejected with a 400. OpenAI and
    Azure decision models get the request body as sent, minus LiteLLM settings and with `model` set to the
    deployment's model, and return OpenAI's answers as sent, so new top-level fields, question fields and question
    types work without a LiteLLM update. With `drop_params`, chat completion settings such as `temperature` and
    `max_tokens` are left out for them. Other decision models accept this format too and LiteLLM translates the
    request and the answers. A question they cannot hold is rejected with a 400 before the provider is called, and
    with `drop_params` the question fields and instruction parts they cannot hold are dropped instead when the
    question still stands. They also reject assistant messages, tool calls and tool call outputs, or drop them with
    `drop_params` when other input remains. Streaming is not supported.

    [Docs](https://docs.litellm.ai/docs/decisions)
    """
    return await _process_decisions(
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        body_adapter=_OPENAI_FORMAT_BODY_ADAPTER,
        route_type="adecisions",
        form_body=None,
    )


@router.post(
    "/v1beta/decisions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["decisions"],
    summary="Ask named questions about an input (Google Decisions format)",
    responses={200: {"model": GoogleDecisionsResponse}},
    openapi_extra={"requestBody": _GOOGLE_REQUEST_BODY},
)
async def google_decisions(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Mapping[str, JsonValue]:
    """
    Judge an `input` against named `questions` the way Google's Decisions API does, so a google-genai client works
    by pointing its `base_url` at the proxy.

    `model` is any decision model in the proxy model list. Gemini models get the request as sent. Decision models of
    other providers take this format too, and LiteLLM joins the text blocks in order, puts the media after them, and
    translates the answers back. For those, a `document` block, a block field such as `resolution`, or an audio or
    video block given by `uri` is refused with a 400 unless the request, the deployment or the proxy sets
    `drop_params` or `best_effort`. Streaming is not supported.

    [Docs](https://docs.litellm.ai/docs/decisions)
    """
    data: Final = _without_deployment_only_fields(await _json_request_data(request, user_api_key_dict, "asystemone"))
    translated: Final = systemone_request(data)
    if isinstance(translated, InvalidGoogleDecisionsRequest):
        raise await _invalid_request(
            raw_data=data, error=translated.error, user_api_key_dict=user_api_key_dict, route_type="asystemone"
        )
    response: Final = await _process_decisions_data(
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        body_adapter=_DECISIONS_REQUEST_BODY_ADAPTER,
        route_type="asystemone",
        data=translated,
    )
    return google_response(_DECISIONS_RESPONSE_ADAPTER.validate_python(response))


@router.post(
    "/v1/extraction",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["extraction"],
    summary="Extract typed fields from a state",
    responses={200: {"model": ExtractionResponse}},
    response_model=None,
    openapi_extra={"requestBody": _EXTRACTION_REQUEST_BODY},
)
@router.post(
    "/extraction",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,  # pyright: ignore[reportDeprecated]  # required endpoint contract
    tags=["extraction"],
    summary="Extract typed fields from a state",
    responses={200: {"model": ExtractionResponse}},
    response_model=None,
    openapi_extra={"requestBody": _EXTRACTION_REQUEST_BODY},
)
async def extraction(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> object:
    """
    Read a `state` text and up to 4 images and get one typed answer per named field in `fields`.

    Field types are `text`, `number`, `date`, `time`, `datetime`, `duration`, `list` (set `items`), `estimate`
    (set `min` and `max`) and `forecast` (set `min`, `max` and `horizon`). Each answer carries its `value`, which is
    null when the input does not determine it, plus `confidence`, `p_null`, text `span`s into the state and, for
    estimates, `mean`, `median`, `p10` and `p90`. Images are data URLs or `{content_type, base64}` objects, remote
    URLs are not accepted. An unknown field type, a field name that is not 1 to 64 letters, digits, `_`, `.` or `-`
    starting with a letter or `_`, a remote image URL or more than 4 images is rejected with a 400 before any
    provider is called. Any other top-level key, `stream: true` and OpenAI generation settings such as `temperature`
    included, is rejected with a 400 naming it unless `drop_params` or the deployment's `additional_drop_params`
    drops it. Settings inside `fields` and `options` go to the provider as sent, so a field missing a setting its
    type needs or an empty `state` with no images comes back with the provider's own error. `model` is any
    extraction model in the proxy model list, such as Cloudflare Clairic. The request and the answers keep the
    provider's format.
    """
    return await _process_decisions(
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        body_adapter=_EXTRACTION_REQUEST_BODY_ADAPTER,
        route_type="aextraction",
        form_body=None,
    )
