import copy
import json
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from types import MappingProxyType
from typing import ClassVar, Final, Literal, TypeAlias

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.constants import XAI_API_BASE
from litellm.litellm_core_utils.llm_response_utils.get_api_base import api_base_or_base_url
from litellm.litellm_core_utils.prompt_templates.chat_template_tools import (
    ChatTemplateToolSection,
    chat_template_tool_section,
)
from litellm.litellm_core_utils.token_counter import REPLY_PRIMER_TOKENS, chat_template_tool_schemas
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.llms.base_llm.base_utils import BaseTokenCounter
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    MaskedHTTPStatusError,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # its params argument is a bare dict
)
from litellm.llms.xai.common_utils import XAIModelInfo, xai_served_model
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import CountContextManagement, LlmProviders, TokenCountMessagesFormat, TokenCountResponse

TOKENIZER_TYPE: Final = "xai_api"
_SEPARATOR: Final = "<|separator|>\n\n"
_TOKEN_ID_KEY: Final = b'"token_id":'
_TOKENIZE_TIMEOUT_SECONDS: Final = 30.0
_ROLE_LABELS: Final = MappingProxyType({"system": "System", "developer": "System", "assistant": "Assistant"})


@dataclass(frozen=True, slots=True)
class _InstructionTokens:
    json_schema: int
    json_object: int


_XAI_INSTRUCTION_TOKENS: Final = _InstructionTokens(json_schema=21, json_object=20)
_OFF_XAI_INSTRUCTION_TOKENS: Final = _InstructionTokens(json_schema=43, json_object=9)


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", hide_input_in_errors=True)


class _TextPart(_Strict):
    type: Literal["text"]
    text: str


class _Function(_Strict):
    name: str
    arguments: str


class _ToolCall(_Strict):
    function: _Function


class _Message(_Strict):
    role: str
    content: str | tuple[_TextPart, ...] | None = None
    tool_calls: tuple[_ToolCall, ...] | None = None

    @property
    def label(self) -> str:
        return _ROLE_LABELS.get(self.role, "Human")

    def text(self, render_call: Callable[[_Function], str]) -> str:
        content: Final = (
            self.content if isinstance(self.content, str) else "\n".join(part.text for part in self.content or ())
        )
        calls: Final = (render_call(call.function) for call in self.tool_calls or ())
        return "\n".join(filter(None, (content.strip(), *calls)))


class _SchemaHolder(_Strict):
    schema_body: Mapping[str, JsonValue] = Field(alias="schema")


class _ChatJsonSchemaFormat(_Strict):
    type: Literal["json_schema"]
    json_schema: _SchemaHolder


class _MessagesJsonSchemaFormat(_SchemaHolder):
    type: Literal["json_schema"]


class _JsonObjectFormat(_Strict):
    type: Literal["json_object"]


class _TranslatedRequest(_Strict):
    messages: tuple[Mapping[str, object], ...]
    tools: tuple[Mapping[str, object], ...] | None = None


_MESSAGES: Final = TypeAdapter(tuple[_Message, ...], config=ConfigDict(hide_input_in_errors=True))
_StructuredOutput: TypeAlias = _ChatJsonSchemaFormat | _MessagesJsonSchemaFormat | _JsonObjectFormat
_STRUCTURED_OUTPUT: Final[TypeAdapter[_StructuredOutput]] = TypeAdapter(
    _StructuredOutput, config=ConfigDict(hide_input_in_errors=True)
)
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_CALL_ARGUMENTS: Final = TypeAdapter(Mapping[str, JsonValue], config=ConfigDict(hide_input_in_errors=True))


def _plain_call(function: _Function) -> str:
    return f"{function.name}({function.arguments})"


def _call_arguments(arguments: str) -> Mapping[str, JsonValue]:
    try:
        return _CALL_ARGUMENTS.validate_json(arguments)
    except ValidationError:
        return {}


def _parameter_value(value: JsonValue) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _function_call_markup(function: _Function) -> str:
    parameters: Final = "".join(
        f'<parameter name="{name}">{_parameter_value(value)}</parameter>\n'
        for name, value in _call_arguments(function.arguments).items()
    )
    return f'<xai:function_call name="{function.name}">\n{parameters}</xai:function_call>'


def _turn(label: str, messages: Iterable[_Message], render_call: Callable[[_Function], str]) -> str:
    return f"{label}: " + "\n".join(message.text(render_call) for message in messages) + _SEPARATOR


def _turn_key(index: int, message: _Message, separate_tool_turns: bool) -> tuple[str, int]:
    return message.label, index if separate_tool_turns and message.role == "tool" else -1


def _mapping(value: object) -> Mapping[str, object] | None:
    try:
        return _OBJECT_MAPPING.validate_python(value)
    except ValidationError:
        return None


def _parameters_without_schema_uri(holder: Mapping[str, object]) -> Mapping[str, object]:
    parameters: Final = _mapping(holder.get("parameters"))
    if parameters is None or "$schema" not in parameters:
        return holder
    return {**holder, "parameters": {key: value for key, value in parameters.items() if key != "$schema"}}


def _without_schema_uri(tool: Mapping[str, object]) -> Mapping[str, object]:
    function: Final = _mapping(tool.get("function"))
    if function is None:
        return _parameters_without_schema_uri(tool)
    return {**tool, "function": _parameters_without_schema_uri(function)}


def _tool_text(tools: Sequence[Mapping[str, object]] | None, tool_section: ChatTemplateToolSection | None) -> str:
    if not tools:
        return ""
    if tool_section is None:
        return f"System: {json.dumps(list(tools), ensure_ascii=False)}{_SEPARATOR}"
    schemas: Final = chat_template_tool_schemas(tools, tool_section)
    return "" if schemas is None else f"{schemas}\n"


def rendered_grok_prompt(
    messages: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]] | None,
    tool_section: ChatTemplateToolSection | None = None,
    off_xai: bool = False,
) -> str | None:
    try:
        parsed: Final = _MESSAGES.validate_python(messages)
    except ValidationError:
        return None
    function_call_markup: Final = (
        off_xai and tool_section is not None and tool_section.off_xai_renders_function_call_markup
    )
    render_call: Final = _function_call_markup if function_call_markup else _plain_call
    grouped: Final = groupby(enumerate(parsed), key=lambda item: _turn_key(*item, function_call_markup))
    turns: Final = (_turn(label, (message for _, message in items), render_call) for (label, _), items in grouped)
    sent_tools: Final = tools if off_xai or tools is None else tuple(map(_without_schema_uri, tools))
    return _tool_text(sent_tools, tool_section) + "".join(turns)


def _structured_output(requested: JsonValue, instruction_tokens: _InstructionTokens) -> tuple[str, int]:
    try:
        parsed: Final = _STRUCTURED_OUTPUT.validate_python(requested)
    except ValidationError:
        return "", 0
    match parsed:
        case _JsonObjectFormat():
            return "", instruction_tokens.json_object
        case _ChatJsonSchemaFormat(json_schema=holder) | (_MessagesJsonSchemaFormat() as holder):
            return json.dumps(holder.schema_body, separators=(",", ":")), instruction_tokens.json_schema


def _openai_shape(
    model: str,
    messages: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]] | None,
    system: object,
    messages_format: TokenCountMessagesFormat,
) -> tuple[Sequence[Mapping[str, object]], Sequence[Mapping[str, object]] | None] | None:
    if messages_format == "openai":
        system_turn: Final[Mapping[str, object]] = {"role": "system", "content": system}
        leading: Final = (system_turn,) if isinstance(system, (str, list)) and system else ()
        return (*leading, *messages), tools
    body: Final = {
        "model": model,
        "max_tokens": 1,
        "messages": copy.deepcopy(list(messages)),
        **({"system": copy.deepcopy(system)} if system else {}),
        **({"tools": copy.deepcopy(list(tools))} if tools else {}),
    }
    try:
        translated, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
            body,  # pyright: ignore[reportArgumentType]  # raw /v1/messages fields
            custom_llm_provider=LlmProviders.XAI.value,
        )
    except Exception:  # noqa: BLE001  # a request the adapter cannot translate falls back to the estimate
        return None
    shaped: Final = _TranslatedRequest.model_validate(translated)
    return shaped.messages, shaped.tools


def _is_xai_deployment(litellm_params: Mapping[str, object]) -> bool:
    model: Final = litellm_params.get("model")
    provider_hint: Final = litellm_params.get("custom_llm_provider")
    if not isinstance(model, str):
        return False
    try:
        _, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=provider_hint if isinstance(provider_hint, str) else None
        )
    except Exception:  # noqa: BLE001  # get_llm_provider raises bare exceptions for unknown models
        return False
    return provider == LlmProviders.XAI.value


async def _count_token_ids_without_parsing(response: httpx.Response) -> int:
    try:
        return await _streamed_key_count(response.aiter_bytes())
    finally:
        await response.aclose()


async def _streamed_key_count(chunks: AsyncIterator[bytes]) -> int:
    overlap: Final = len(_TOKEN_ID_KEY) - 1
    total = 0  # rebind-ok: running count over a reply too large to hold whole
    carry = b""  # rebind-ok: the last chunk's tail, where a key split across chunks starts
    async for chunk in chunks:
        total += (carry + chunk).count(_TOKEN_ID_KEY)
        carry = (carry + chunk)[-overlap:]
    return total


def _non_blank(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


class XAITokenCounter(BaseTokenCounter):
    includes_framing: ClassVar[bool] = False
    estimates_on_any_failure: ClassVar[bool] = True

    def __init__(self, client: AsyncHTTPHandler | None = None) -> None:
        self._client: Final = client

    def should_use_token_counting_api(self, custom_llm_provider: str | None = None) -> bool:
        return True

    def _error(self, request_model: str, model: str, status_code: int, message: str) -> TokenCountResponse:
        verbose_logger.warning("xAI tokenize-text error: status=%s, message=%s", status_code, message)
        return TokenCountResponse(
            total_tokens=0,
            request_model=request_model,
            model_used=model,
            tokenizer_type=TOKENIZER_TYPE,
            error=True,
            error_message=message,
            status_code=status_code,
        )

    async def count_tokens(
        self,
        model_to_use: str,
        messages: Sequence[Mapping[str, object]] | None,
        contents: Sequence[Mapping[str, object]] | None,
        deployment: Mapping[str, object] | None = None,
        request_model: str = "",
        tools: Sequence[Mapping[str, object]] | None = None,
        system: object | None = None,
        messages_format: TokenCountMessagesFormat = "openai",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
        chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> TokenCountResponse | None:
        if not messages or contents:
            return None
        model: Final = model_to_use.removeprefix(f"{LlmProviders.XAI.value}/")
        litellm_params: Final = _OBJECT_MAPPING.validate_python((deployment or {}).get("litellm_params") or {})
        xai_deployment: Final = _is_xai_deployment(litellm_params)
        off_xai: Final = deployment is not None and not xai_deployment
        shaped: Final = _openai_shape(model, messages, tools, system, messages_format)
        template_model: Final = xai_served_model(model) if xai_deployment else model
        prompt: Final = (
            None
            if shaped is None
            else rendered_grok_prompt(
                *shaped, chat_template_tool_section(f"{LlmProviders.XAI.value}/{template_model}"), off_xai
            )
        )
        if not prompt:
            return None
        schema_text, instruction_tokens = _structured_output(
            output_format if output_format is not None else chat_params.get("response_format"),
            _OFF_XAI_INSTRUCTION_TOKENS if off_xai else _XAI_INSTRUCTION_TOKENS,
        )
        credentials: Final[Mapping[str, object]] = litellm_params if xai_deployment else {}
        api_key: Final = XAIModelInfo.get_api_key(_non_blank(credentials.get("api_key")))
        if api_key is None and xai_deployment:
            return None
        if api_key is None:
            return self._error(
                request_model,
                model,
                401,
                f"No xAI API key is set for model {request_model or model}, so tokens can't be counted. "
                "Set XAI_API_KEY in the proxy environment.",
            )
        api_base: Final = (
            _non_blank(api_base_or_base_url(credentials)) or get_secret_str("XAI_API_BASE") or XAI_API_BASE
        )
        client: Final = self._client or get_async_httpx_client(llm_provider=LlmProviders.XAI)
        try:
            response: Final = await client.post(  # pyright: ignore[reportUnknownMemberType]  # post takes bare dicts
                url=join_api_base(api_base, "tokenize-text"),
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"text": prompt + schema_text, "model": model},
                timeout=_TOKENIZE_TIMEOUT_SECONDS,
                stream=True,
            )
            token_count: Final = await _count_token_ids_without_parsing(response)
        except MaskedHTTPStatusError as e:
            status_code: Final = e.response.status_code
            return self._error(
                request_model, model, status_code, e.response.text or f"xAI tokenize-text answered {status_code}"
            )
        except (httpx.RequestError, litellm.Timeout) as e:
            return self._error(request_model, model, 502, f"xAI tokenize-text failed: {type(e).__name__}")
        if token_count == 0:
            return self._error(request_model, model, 502, "xAI tokenize-text answered without token ids")
        return TokenCountResponse(
            total_tokens=token_count + REPLY_PRIMER_TOKENS + instruction_tokens,
            request_model=request_model,
            model_used=model,
            tokenizer_type=TOKENIZER_TYPE,
        )
