import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, cast

import httpx
from openai.types.responses.response_input_param import ResponseInputItemParam
from pydantic import TypeAdapter

from litellm.exceptions import AuthenticationError
from litellm.litellm_core_utils.core_helpers import process_response_headers, require_get
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR, set_hidden_params
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    safe_convert_created_field,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.responses.transformation import STANDARD_MODE_REASONING_FIELD_VALUES, ReasoningFieldValues
from litellm.llms.custom_httpx.sse_lines import split_sse_lines
from litellm.llms.openai.common_utils import OpenAIError
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.responses.sse_output_recovery import (
    parse_sse_json_chunk,
    record_output_item_chunk,
    record_output_text_chunk,
)
from litellm.types.llms.openai import (
    ResponseInputParam,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
    ResponsesAPIStreamingResponse,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

from ..authenticator import Authenticator, get_chatgpt_auth_file, resolve_chatgpt_authenticator
from ..common_utils import (
    CHATGPT_API_BASE,
    GetAccessTokenError,
    ensure_chatgpt_session_id,
    get_chatgpt_client_credential,
    get_chatgpt_default_headers,
    get_chatgpt_default_instructions,
    strip_chatgpt_client_credential_headers,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

_CHATGPT_SERVICE_TIERS: Final = {"default": "default", "priority": "priority", "fast": "priority"}
CODEX_RESPONSES_LITE_HEADER: Final = "x-openai-internal-codex-responses-lite"
_FALSY_HEADER_VALUES: Final = frozenset({"", "0", "false", "no"})
_OBJECT_DICT: Final = TypeAdapter(dict[str, object])
_OBJECT_LIST: Final = TypeAdapter(list[object])


def _responses_lite_reasoning(reasoning: object) -> Mapping[str, object]:
    # The Codex backend 400s a Responses-Lite request unless reasoning.context is "all_turns",
    # and Codex 0.144.x can omit the reasoning object entirely.
    return {**(_OBJECT_DICT.validate_python(reasoning) if isinstance(reasoning, dict) else {}), "context": "all_turns"}


def is_codex_responses_lite_request(headers: Mapping[str, object] | None) -> bool:
    return any(
        key.lower() == CODEX_RESPONSES_LITE_HEADER and str(value).strip().lower() not in _FALSY_HEADER_VALUES
        for key, value in (headers or {}).items()
    )


def _system_item_as_developer(item: ResponseInputItemParam) -> ResponseInputItemParam:
    # The Codex backend 400s on {"type": "message", "role": "system"} items ("System messages are not
    # allowed") but accepts role=developer in the same position, which is what the Codex CLI sends.
    if item.get("role") != "system":
        return item
    return cast(  # cast-ok: only the role changes, and developer is valid wherever system is
        ResponseInputItemParam, {**item, "role": "developer"}
    )


def _json_object_caller_instructions(request: object, base_instructions: str) -> str | None:
    match request:
        case {
            "text": {"format": {"type": "json_object"}},
            "instructions": str() as instructions,
        } if instructions.startswith(base_instructions):
            caller_text: Final = instructions.removeprefix(base_instructions).removeprefix("\n\n")
            return caller_text if caller_text.strip() else None
        case _:
            return None


def _input_items(request_input: object) -> tuple[object, ...] | None:
    match request_input:
        case str() if request_input:
            return ({"role": "user", "content": request_input},)
        case list() | tuple() if request_input:
            return tuple(_OBJECT_LIST.validate_python(request_input))
        case _:
            return None


def _codex_json_object_request(request: Mapping[str, object], base_instructions: str) -> Mapping[str, object] | None:
    caller_instructions: Final = _json_object_caller_instructions(request, base_instructions)
    items: Final = _input_items(request.get("input"))
    if caller_instructions is None or items is None:
        return None
    return {
        **request,
        "instructions": base_instructions,
        "input": [{"role": "developer", "content": caller_instructions}, *items],
    }


def _is_compact_endpoint(api_base: str) -> bool:
    return httpx.URL(api_base).path.endswith("/compact")


def _httpx_json_body(request: Mapping[str, object]) -> bytes | None:
    try:
        return json.dumps(request, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        return None


def _requested_instructions(logging_obj: "LiteLLMLoggingObj") -> str | None:
    additional_args: Final[object] = logging_obj.model_call_details.get("additional_args")
    match additional_args:
        case {"complete_input_dict": {"instructions": str() as instructions}}:
            return instructions
        case _:
            return None


def _reply_instructions(echoed: object, requested_instructions: str | None) -> object:
    if requested_instructions is None or echoed != get_chatgpt_default_instructions():
        return echoed
    return requested_instructions


def _event_with_requested_instructions(
    event: Mapping[str, object], requested_instructions: str | None
) -> Mapping[str, object]:
    response: Final = event.get("response")
    if not isinstance(response, Mapping):
        return event
    fields: Final = _OBJECT_DICT.validate_python(response)
    return {
        **event,
        "response": {**fields, "instructions": _reply_instructions(fields.get("instructions"), requested_instructions)},
    }


class ChatGPTResponsesAPIConfig(OpenAIResponsesAPIConfig):
    def __init__(self, authenticator: Authenticator | None = None) -> None:
        super().__init__()
        self.authenticator = authenticator if authenticator is not None else Authenticator()

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.CHATGPT

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        litellm_params: GenericLiteLLMParams | None,
    ) -> dict[str, str]:
        session_id: Final = ensure_chatgpt_session_id(litellm_params)
        client_credential: Final = get_chatgpt_client_credential(headers)
        if client_credential is not None:
            return {
                **get_chatgpt_default_headers(client_credential.access_token, client_credential.account_id, session_id),
                **strip_chatgpt_client_credential_headers(headers),
            }
        authenticator: Final = resolve_chatgpt_authenticator(litellm_params, self.authenticator)
        safe_headers: Final = strip_chatgpt_client_credential_headers(headers)
        configured_api_key: Final = litellm_params.api_key if litellm_params is not None else None
        if configured_api_key and not get_chatgpt_auth_file(litellm_params):
            return {
                **get_chatgpt_default_headers(
                    configured_api_key, authenticator.get_account_id(configured_api_key), session_id
                ),
                **safe_headers,
            }
        try:
            access_token: Final = authenticator.get_access_token()
        except GetAccessTokenError as e:
            raise AuthenticationError(
                model=model,
                llm_provider="chatgpt",
                message=str(e),
            )

        account_id: Final = authenticator.get_account_id()
        default_headers: Final = get_chatgpt_default_headers(access_token, account_id, session_id)
        return {**default_headers, **safe_headers}

    def transform_responses_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],
    ) -> dict[str, object]:
        normalized_input: Final = self._validate_input_param(input)
        request: Final = super().transform_responses_api_request(
            model,
            [{"role": "user", "content": normalized_input}]
            if isinstance(normalized_input, str)
            else [_system_item_as_developer(item) for item in normalized_input],
            response_api_optional_request_params,
            litellm_params,
            headers,
        )
        base_instructions: Final = get_chatgpt_default_instructions()
        existing_instructions: Final = request.get("instructions")
        if existing_instructions:
            if base_instructions not in existing_instructions:
                request["instructions"] = f"{base_instructions}\n\n{existing_instructions}"
        else:
            request["instructions"] = base_instructions
        request["store"] = False
        request["stream"] = True
        include: Final = list(request.get("include") or [])
        if "reasoning.encrypted_content" not in include:
            include.append("reasoning.encrypted_content")
        request["include"] = include

        allowed_keys: Final = {
            "model",
            "input",
            "instructions",
            "stream",
            "store",
            "include",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "reasoning",
            "previous_response_id",
            "truncation",
            "text",
            "max_output_tokens",
        }

        service_tier: Final = _CHATGPT_SERVICE_TIERS.get(request.get("service_tier"))
        lite_overrides: Final = (
            {
                "parallel_tool_calls": False,
                "reasoning": _responses_lite_reasoning(_OBJECT_DICT.validate_python(request).get("reasoning")),
            }
            if is_codex_responses_lite_request(_OBJECT_DICT.validate_python(headers or {}))
            else {}
        )
        return {
            **{k: v for k, v in request.items() if k in allowed_keys},
            **({"service_tier": service_tier} if service_tier is not None else {}),
            **lite_overrides,
        }

    def sign_request(
        self,
        headers: dict[str, object],  # mutable-ok: signature fixed by the BaseResponsesAPIConfig override contract
        optional_params: dict[str, object],  # mutable-ok: same
        request_data: dict[str, object],  # mutable-ok: same
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> "tuple[dict[str, object], bytes | None]":  # mutable-ok: signature fixed by the override contract
        """
        The Codex backend looks for JSON mode's required "json" only in input messages, so a json_object request's
        instructions go out as a leading developer item. Only the sent bytes change, so logging, redaction and the
        reply's instructions keep the request as the caller made it. A body httpx's own JSON encoding rejects goes out
        unsigned, so httpx fails on it exactly as it does for every other request. Compact requests go out as on main.
        """
        if _is_compact_endpoint(api_base):
            return headers, None
        codex_request: Final = _codex_json_object_request(request_data, get_chatgpt_default_instructions())
        if codex_request is None:
            return headers, None
        return headers, _httpx_json_body(codex_request)

    def transform_response_api_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> ResponsesAPIResponse:
        requested_instructions: Final = _requested_instructions(logging_obj)
        response: Final = self._transform_codex_response(model, raw_response, logging_obj)
        return response.model_copy(
            update={"instructions": _reply_instructions(response.instructions, requested_instructions)}
        )

    def transform_streaming_response(
        self,
        model: str,
        parsed_chunk: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
    ) -> ResponsesAPIStreamingResponse:
        return super().transform_streaming_response(  # pyright: ignore[reportUnknownMemberType]  # parent types parsed_chunk as a bare dict
            model=model,
            parsed_chunk=dict(_event_with_requested_instructions(parsed_chunk, _requested_instructions(logging_obj))),
            logging_obj=logging_obj,
        )

    def _transform_codex_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> ResponsesAPIResponse:
        body_text: Final = raw_response.text or ""
        if not self._should_parse_as_sse(raw_response=raw_response, body_text=body_text):
            return super().transform_response_api_response(
                model=model,
                raw_response=raw_response,
                logging_obj=logging_obj,
            )

        logging_obj.post_call(
            original_response=raw_response.text,
            additional_args={"complete_input_dict": {}},
        )

        completed_response, error_message = self._extract_completed_response_from_sse(body_text=body_text)
        if completed_response is None:
            raise OpenAIError(
                message=error_message or raw_response.text,
                status_code=raw_response.status_code,
            )

        self._attach_response_headers(completed_response=completed_response, raw_response=raw_response)
        return completed_response

    def _should_parse_as_sse(self, raw_response: httpx.Response, body_text: str) -> bool:
        content_type: Final = (raw_response.headers or {}).get("content-type", "")
        if "text/event-stream" in content_type.lower():
            return True
        trimmed_body: Final = body_text.lstrip()
        return bool(
            trimmed_body.startswith("event:")
            or trimmed_body.startswith("data:")
            or "\nevent:" in body_text
            or "\ndata:" in body_text
        )

    def _extract_completed_response_from_sse(self, body_text: str) -> tuple[ResponsesAPIResponse | None, str | None]:
        completed_response = None
        error_message = None
        streamed_output_items: Final[dict[int, dict[str, object]]] = {}
        text_only_output_items: Final[dict[int, dict[str, object]]] = {}
        for chunk in split_sse_lines(body_text):
            parsed_chunk = parse_sse_json_chunk(chunk)
            if parsed_chunk is None:
                continue

            event_type = parsed_chunk.get("type")
            if event_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE:
                record_output_item_chunk(
                    parsed_chunk=parsed_chunk,
                    output_items=streamed_output_items,
                )
                continue

            if event_type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE:
                record_output_text_chunk(
                    parsed_chunk=parsed_chunk,
                    output_items=streamed_output_items,
                    text_only_items=text_only_output_items,
                )
                continue

            if event_type in (
                ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
            ):
                # Real OUTPUT_ITEM_DONE events take precedence at any given
                # output_index, but text-only items at indices without a
                # matching OUTPUT_ITEM_DONE must still be preserved (e.g.
                # providers that emit only OUTPUT_TEXT_DONE for some indices).
                merged_items: dict[int, dict[str, object]] = {**text_only_output_items}
                merged_items.update(streamed_output_items)
                completed_response = self._build_completed_response_from_chunk(
                    parsed_chunk=parsed_chunk,
                    streamed_output_items=merged_items,
                )
                break

            if event_type in (
                ResponsesAPIStreamEvents.RESPONSE_FAILED,
                ResponsesAPIStreamEvents.ERROR,
            ):
                extracted_error = self._extract_error_message(parsed_chunk)
                if extracted_error is not None:
                    error_message = extracted_error

        return completed_response, error_message

    def _build_completed_response_from_chunk(
        self, parsed_chunk: Mapping[str, object], streamed_output_items: Mapping[int, dict[str, object]]
    ) -> ResponsesAPIResponse | None:
        response_payload = parsed_chunk.get("response")
        if not isinstance(response_payload, dict):
            return None
        response_payload = dict(response_payload)
        if not response_payload.get("output") and streamed_output_items:
            response_payload["output"] = [item for _, item in sorted(streamed_output_items.items())]
        if "created_at" in response_payload:
            response_payload["created_at"] = safe_convert_created_field(response_payload["created_at"])
        try:
            return ResponsesAPIResponse(**response_payload)
        except Exception:
            return ResponsesAPIResponse.model_construct(**response_payload)

    def _extract_error_message(self, parsed_chunk: Mapping[str, object]) -> str | None:
        error_obj: Final = parsed_chunk.get("error") or require_get(parsed_chunk.get("response") or {}).get("error")
        if error_obj is None:
            top_level_message: Final = parsed_chunk.get("message")
            return top_level_message if isinstance(top_level_message, str) else None
        if isinstance(error_obj, dict):
            return error_obj.get("message") or str(error_obj)
        return str(error_obj)

    def _attach_response_headers(
        self,
        completed_response: ResponsesAPIResponse,
        raw_response: httpx.Response,
    ) -> None:
        raw_headers: Final = dict(raw_response.headers)
        processed_headers: Final = process_response_headers(raw_headers)
        if not hasattr(completed_response, HIDDEN_PARAMS_ATTR):
            set_hidden_params(completed_response, {})
        hidden_params: Final = cast(  # cast-ok: preserve dynamic mapping behavior
            dict[str, object], getattr(completed_response, HIDDEN_PARAMS_ATTR)
        )
        hidden_params["additional_headers"] = processed_headers
        hidden_params["headers"] = raw_headers

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        api_base = api_base or self.authenticator.get_api_base() or CHATGPT_API_BASE
        return join_api_base(api_base, "responses")

    def supports_native_websocket(self) -> bool:
        """ChatGPT does not support native WebSocket for Responses API"""
        return False

    def reasoning_field_values(self) -> ReasoningFieldValues:
        return STANDARD_MODE_REASONING_FIELD_VALUES
