from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Final
from urllib.parse import urlsplit

import httpx
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.anthropic.chat.handler import ModelResponseIterator as AnthropicModelResponseIterator
from litellm.llms.anthropic.chat.transformation import AnthropicConfig, JsonModeRequest, request_extra_body
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.chat.transformation import BaseConfig
from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
from litellm.llms.mistral.chat.transformation import MistralChatResponseIterator
from litellm.llms.openai_like.chat.transformation import OpenAILikeChatConfig
from litellm.llms.opencode.common_utils import (
    OPENCODE_GO_PROVIDER,
    OPENCODE_PROVIDER,
    attach_opencode_reported_cost,
    opencode_api_base,
    opencode_api_key,
    opencode_billing_fields,
    opencode_endpoint,
    opencode_headers,
    opencode_model_info,
)
from litellm.llms.vertex_ai.gemini.transformation import (
    _get_equivalent_key,  # pyright: ignore[reportPrivateUsage]  # shared Gemini key matcher
    asks_for_json,
    tools_fit_for_the_sent_request,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.llms.vertex_ai import GenerationConfig
from litellm.types.utils import ModelResponse, Usage

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import ModelResponseIterator
    from litellm.types.llms.vertex_ai import GenerateContentResponseBody
    from litellm.types.utils import ModelResponseStream


class _OpenCodeReportedCostMixin:
    """Record OpenCode's reported cost so response_cost reflects it, not the static rows."""

    usage_key: str = "usage"

    @property
    def custom_llm_provider(self) -> str:
        raise NotImplementedError

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: "Logging",
        request_data: Mapping[str, object],
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: object,
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        response: Final = super().transform_response(  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # mixin precedes a BaseConfig subclass
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=dict(request_data),
            messages=list(messages),
            optional_params=dict(optional_params),
            litellm_params=dict(litellm_params),
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )
        priced: Final = TypeAdapter(ModelResponse).validate_python(response)
        raw_body: Final = TypeAdapter(dict[str, object]).validate_json(raw_response.content)
        attach_opencode_reported_cost(priced, raw_body.get(self.usage_key), provider=self.custom_llm_provider)
        return priced


_CONTENT_BLOCKS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_OBJECT: Final = TypeAdapter(Mapping[str, object])
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_BLOCK_SIGNATURE: Final = "mistral"
_ASSISTANT_MESSAGE: Final[TypeAdapter[AllMessageValues]] = TypeAdapter(dict[str, object])  # pyright: ignore[reportAssignmentType]  # the replayed turn keeps the caller's keys


def _block_text(blocks: object, block_type: str) -> str:
    return "".join(
        text
        for block in _CONTENT_BLOCKS.validate_python(blocks)
        if block.get("type") == block_type and isinstance(text := block.get("text"), str)
    )


def _message_with_text_content(message: Mapping[str, object]) -> Mapping[str, object]:
    content: Final = message.get("content")
    if not isinstance(content, list):
        return message
    blocks: Final = _CONTENT_BLOCKS.validate_python(content)
    reasoning: Final = "".join(
        _block_text(block.get("thinking"), "text") for block in blocks if block.get("type") == "thinking"
    )
    return {
        **message,
        "content": _block_text(blocks, "text"),
        **(
            {
                "reasoning_content": reasoning,
                "thinking_blocks": [{"type": "thinking", "thinking": reasoning, "signature": _BLOCK_SIGNATURE}],
            }
            if reasoning
            else {}
        ),
    }


def _content_block_thinking(message: Mapping[str, object]) -> str:
    thinking_blocks: Final = message.get("thinking_blocks")
    blocks: Final = _CONTENT_BLOCKS.validate_python(thinking_blocks) if isinstance(thinking_blocks, list) else ()
    return (
        ""
        if any(block.get("type") != "thinking" or block.get("signature") != _BLOCK_SIGNATURE for block in blocks)
        else "".join(text for block in blocks if isinstance(text := block.get("thinking"), str))
    )


def _message_with_replayed_thinking(message: AllMessageValues) -> AllMessageValues:
    fields: Final = _OBJECT.validate_python(message)
    thinking: Final = _content_block_thinking(fields)
    text: Final = fields.get("content")
    if fields.get("role") != "assistant" or not thinking or not (text is None or isinstance(text, str)):
        return message
    return _ASSISTANT_MESSAGE.validate_python(
        {
            **{key: value for key, value in fields.items() if key not in ("reasoning_content", "thinking_blocks")},
            "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": thinking}]},
                *([{"type": "text", "text": text}] if text else []),
            ],
        }
    )


def _with_text_content(raw_response: httpx.Response) -> httpx.Response:
    body: Final = TypeAdapter(dict[str, object]).validate_json(raw_response.content)
    raw_choices: Final = body.get("choices")
    choices: Final = _CONTENT_BLOCKS.validate_python(raw_choices) if isinstance(raw_choices, list) else ()
    messages: Final = tuple(
        _OBJECT.validate_python(raw_message) if isinstance(raw_message := choice.get("message"), dict) else None
        for choice in choices
    )
    if not any(message is not None and isinstance(message.get("content"), list) for message in messages):
        return raw_response
    return httpx.Response(
        status_code=raw_response.status_code,
        headers=httpx.Headers(
            tuple(
                (name, value)
                for name, value in raw_response.headers.multi_items()
                if name.lower() not in ("content-length", "content-encoding", "transfer-encoding")
            )
        ),
        json={
            **body,
            "choices": [
                {**choice, "message": _message_with_text_content(message)} if message is not None else choice
                for choice, message in zip(choices, messages, strict=True)
            ],
        },
        request=raw_response.request,
    )


class OpenCodeChatConfig(_OpenCodeReportedCostMixin, OpenAILikeChatConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER

    @property
    def custom_llm_provider(self) -> str:
        return self.llm_provider

    def _get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str, str | None]:
        return (
            opencode_api_base(api_base, provider=self.llm_provider),
            opencode_api_key(api_key, self.llm_provider),
        )

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: matches OpenAIGPTConfig's list return
        supports_reasoning: Final = litellm.supports_reasoning(
            model=model, custom_llm_provider=self.custom_llm_provider
        )
        inherited: Final[list[str]] = super().get_supported_openai_params(model)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # parent returns a bare list  # mutable-ok: same
        extra: Final = ("reasoning_effort",) if supports_reasoning else ()
        responses_only: Final = ("verbosity",) if opencode_endpoint(model, self.llm_provider) == "/v1/responses" else ()
        return [*inherited, *extra, *(param for param in responses_only if param not in inherited)]

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request and headers
        return opencode_headers(headers, litellm_params, api_key, model, self.llm_provider)

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: "Logging",
        request_data: Mapping[str, object],
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: object,
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        return super().transform_response(
            model=model,
            raw_response=_with_text_content(raw_response),
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )

    def transform_request(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request and headers
        raw: Final[object] = super().transform_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # legacy OpenAI transformer accepts untyped mappings
            model,
            [_message_with_replayed_thinking(message) for message in messages]
            if opencode_model_info(model, self.llm_provider).get("opencode_supports_thinking_content_parts") is True
            else list(messages),
            dict(optional_params),
            dict(litellm_params),
            headers if isinstance(headers, dict) else dict(headers),
        )
        return TypeAdapter(dict[str, object]).validate_python(raw)

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> BaseModelResponseIterator:
        return MistralChatResponseIterator(
            streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode
        )

    def get_models(
        self, api_key: str | None = None, api_base: str | None = None
    ) -> list[str]:  # mutable-ok: provider discovery requires a list
        default_base: Final = (
            get_secret_str("OPENCODE_GO_API_BASE") or "https://opencode.ai/inference/go"
            if self.llm_provider == OPENCODE_GO_PROVIDER
            else get_secret_str("OPENCODE_API_BASE") or "https://opencode.ai/inference"
        )
        response: Final = litellm.module_level_client.get(  # pyright: ignore[reportUnknownMemberType]  # legacy HTTP wrapper has untyped query parameters
            url=ensure_api_route(
                (api_base or default_base).rstrip("/").removesuffix("/v1"),
                "v1/models",
            ),
            headers=(
                {"Authorization": f"Bearer {resolved_key}"}
                if (resolved_key := opencode_api_key(api_key, self.llm_provider))
                else {}
            ),
        )
        response.raise_for_status()
        data: Final = TypeAdapter(dict[str, object]).validate_json(response.content)
        models: Final = TypeAdapter(tuple[Mapping[str, object], ...]).validate_python(data["data"])
        return [f"{self.llm_provider}/{entry['id']}" for entry in models if isinstance(entry.get("id"), str)]


class OpenCodeGoChatConfig(OpenCodeChatConfig):
    llm_provider: ClassVar[str] = OPENCODE_GO_PROVIDER


class _OpenCodeMessagesResponseIterator(AnthropicModelResponseIterator, BaseModelResponseIterator):
    http_response: httpx.Response | None = None

    def _handle_usage(self, anthropic_usage_chunk: Mapping[str, object]) -> Usage:
        usage: Final = super()._handle_usage(anthropic_usage_chunk)
        reported_usage: Final = {key: value for key, value in self._cumulative_usage.items() if key == "opencode"}
        return usage.model_copy(update=reported_usage)

    def close(self) -> None:
        BaseModelResponseIterator.close(self)

    async def aclose(self) -> None:
        if self.sync_stream:
            self.close()
            return
        await BaseModelResponseIterator.aclose(self)


class OpenCodeMessagesChatConfig(_OpenCodeReportedCostMixin, AnthropicConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER

    def get_model_response_iterator_for_request(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: "Logging | None" = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> object:
        iterator: Final = _OpenCodeMessagesResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
            response_format_schema=JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode else None,
        )
        return iter(iterator) if sync_stream else iterator

    @property
    def custom_llm_provider(self) -> str:
        return self.llm_provider

    def translates_prompt_cache_breakpoint(self, model: str) -> bool:
        return "claude" in model.lower()

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return ensure_api_route(
            opencode_api_base(api_base, model=model, provider=self.llm_provider).rstrip("/").removesuffix("/v1"),
            "v1/messages",
        )

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request and headers
        return opencode_headers(
            {"anthropic-version": "2023-06-01", **headers}, litellm_params, api_key, model, self.llm_provider
        )

    def transform_request(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request and headers
        raw_max_output: Final = opencode_model_info(model, self.llm_provider).get("max_output_tokens")
        max_output: Final[int | None] = (
            raw_max_output if isinstance(raw_max_output, int) and not isinstance(raw_max_output, bool) else None
        )
        defaults: Final[Mapping[str, int]] = {"max_tokens": max_output} if max_output else {}
        raw: Final[object] = super().transform_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # legacy Anthropic transformer accepts untyped mappings
            model,
            list(messages),
            {**defaults, **optional_params},
            dict(litellm_params),
            headers if isinstance(headers, dict) else dict(headers),
        )
        return TypeAdapter(dict[str, object]).validate_python(raw)

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        fields: Final = request_extra_body(extra_body)
        if isinstance(fields, AnthropicError):
            raise fields
        system_kwarg: Final = (
            {} if "system" in request else {key: value for key, value in fields.items() if key == "system"}
        )
        return {
            **system_kwarg,
            **super().transform_extra_body(
                extra_body={key: value for key, value in fields.items() if key != "system"},
                request=request,
                model=model,
                litellm_params=litellm_params,
            ),
        }


class OpenCodeGoMessagesChatConfig(OpenCodeMessagesChatConfig):
    llm_provider: ClassVar[str] = OPENCODE_GO_PROVIDER


def _gemini_model_response_iterator(
    streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
    sync_stream: bool,
    logging_obj: "Logging",
) -> "ModelResponseIterator":
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import ModelResponseIterator

    class _OpenCodeGeminiModelResponseIterator(ModelResponseIterator):
        def _apply_stream_usage_metadata(
            self,
            processed_chunk: "GenerateContentResponseBody",
            model_response: "ModelResponseStream",
            grounding_metadata: list[dict[str, object]],  # mutable-ok: parent iterator signature
        ) -> Usage | None:
            usage: Final = super()._apply_stream_usage_metadata(processed_chunk, model_response, grounding_metadata)
            billing: Final = opencode_billing_fields(processed_chunk.get("usageMetadata"))
            if usage is None or not billing:
                return usage
            return usage.model_copy(update=dict(billing))

    return _OpenCodeGeminiModelResponseIterator(
        streaming_response=streaming_response, sync_stream=sync_stream, logging_obj=logging_obj
    )


class OpenCodeGeminiChatConfig(_OpenCodeReportedCostMixin, GoogleAIStudioGeminiConfig):
    usage_key: str = "usageMetadata"
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER
    _route: ClassVar[str] = OPENCODE_PROVIDER

    @property
    def supports_stream_param_in_request_body(self) -> bool:
        return False

    def get_model_response_iterator_for_request(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: "Logging | None" = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> object:
        if logging_obj is None:
            raise ValueError("OpenCode Gemini streaming requires the request logging context")
        iterator: Final = _gemini_model_response_iterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            logging_obj=logging_obj,
        )
        return iter(iterator) if sync_stream else iterator

    @property
    def custom_llm_provider(self) -> str:
        return self.llm_provider

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        root: Final = opencode_api_base(api_base, model=model, provider=self.llm_provider).rstrip("/")
        version_suffix: Final = next(
            (suffix for suffix in ("/v1beta", "/v1") if urlsplit(root).path.endswith(suffix)), ""
        )
        base: Final = ensure_api_route(root.removesuffix(version_suffix), "v1beta/models")
        action: Final = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"{base}/{model}:{action}"

    def validate_environment(
        self,
        headers: Mapping[str, object] | None,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: Gemini handler requires mutable string headers
        return TypeAdapter(dict[str, str]).validate_python(
            opencode_headers(
                headers or {},
                litellm_params,
                api_key if isinstance(api_key, str) else None,
                model,
                self.llm_provider,
            )
        )

    def transform_request(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request and headers
        from litellm.llms.vertex_ai.gemini.transformation import (
            _transform_request_body,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # shared legacy Gemini wire-format builder
        )

        cached_content: Final = optional_params.get("cached_content")
        body: Final = _transform_request_body(
            messages=list(messages),
            model=model,
            optional_params=dict(optional_params),
            custom_llm_provider="gemini",
            litellm_params=dict(litellm_params),
            cached_content=cached_content if isinstance(cached_content, str) else None,
        )
        return TypeAdapter(dict[str, object]).validate_python(body)

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        generation_fields: Final = GenerationConfig.__annotations__.keys()
        generation_params: Final = {
            key: value for key, value in extra_body.items() if _get_equivalent_key(key, generation_fields)
        }
        nested: Final = {
            **_OBJECT.validate_python(request.get("generationConfig") or {}),
            **_OBJECT.validate_python(extra_body.get("generationConfig") or {}),
            **generation_params,
        }
        merged: Final = {
            key: value
            for key, value in extra_body.items()
            if key not in generation_params and key not in ("generationConfig", "reasoning_summary", "reasoningSummary")
        }
        tools: Final = request.get("tools")
        recounted_tools: Final = (
            None
            if "tools" in merged or not isinstance(tools, list)
            else tools_fit_for_the_sent_request(
                _JSON.validate_python(tools),
                _JSON.validate_python(request.get("toolConfig")),
                _JSON.validate_python(merged.get("toolConfig", merged.get("tool_config"))),
                asks_for_json(nested),
                model,
                self._route,
            )
        )
        return {
            **merged,
            **({"generationConfig": nested} if nested else {}),
            **({} if recounted_tools is None or recounted_tools == tools else {"tools": recounted_tools}),
        }


class OpenCodeGoGeminiChatConfig(OpenCodeGeminiChatConfig):
    llm_provider: ClassVar[str] = OPENCODE_GO_PROVIDER
    _route: ClassVar[str] = OPENCODE_GO_PROVIDER


def opencode_chat_config(model: str, provider: str = OPENCODE_PROVIDER) -> BaseConfig:
    match opencode_endpoint(model, provider):
        case "/v1/messages":
            return OpenCodeGoMessagesChatConfig() if provider == OPENCODE_GO_PROVIDER else OpenCodeMessagesChatConfig()
        case "/v1beta/models":
            return OpenCodeGoGeminiChatConfig() if provider == OPENCODE_GO_PROVIDER else OpenCodeGeminiChatConfig()
        case _:
            return OpenCodeGoChatConfig() if provider == OPENCODE_GO_PROVIDER else OpenCodeChatConfig()


def go_chat_config(model: str) -> BaseConfig:
    return opencode_chat_config(model, OPENCODE_GO_PROVIDER)
