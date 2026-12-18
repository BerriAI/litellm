from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import bills_provider_reported_cost
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.anthropic.chat.handler import ModelResponseIterator as AnthropicModelResponseIterator
from litellm.llms.anthropic.chat.transformation import AnthropicConfig, JsonModeRequest, request_extra_body
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.chat.transformation import BaseConfig
from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
from litellm.llms.openai_like.chat.transformation import OpenAILikeChatConfig
from litellm.llms.opencode.common_utils import (
    attach_go_reported_cost,
    go_api_base,
    go_api_key,
    go_endpoint,
    go_headers,
    go_model_info,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse, Usage

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging


class _GoReportedCostMixin:
    """Record usage.opencode.list_cost so response_cost reflects OpenCode's price, not the static rows."""

    go_usage_key: str = "usage"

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
        attach_go_reported_cost(
            priced,
            TypeAdapter(dict[str, object]).validate_json(raw_response.content).get(self.go_usage_key),
            bills_provider_reported_cost(litellm_params),
        )
        return priced


class OpenCodeGoChatConfig(_GoReportedCostMixin, OpenAILikeChatConfig):
    @property
    def custom_llm_provider(self) -> str:
        return "opencode_go"

    def _get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str, str | None]:
        return go_api_base(api_base), go_api_key(api_key)

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: matches OpenAIGPTConfig's list return
        supports_reasoning: Final = litellm.supports_reasoning(
            model=model, custom_llm_provider=self.custom_llm_provider
        )
        inherited: Final[list[str]] = super().get_supported_openai_params(model)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # parent returns a bare list  # mutable-ok: same
        extra: Final = ("reasoning_effort",) if supports_reasoning else ()
        return [*inherited, *extra]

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
        return go_headers(headers, litellm_params, api_key, model)

    def get_models(
        self, api_key: str | None = None, api_base: str | None = None
    ) -> list[str]:  # mutable-ok: provider discovery requires a list
        response: Final = litellm.module_level_client.get(  # pyright: ignore[reportUnknownMemberType]  # legacy HTTP wrapper has untyped query parameters
            url=ensure_api_route(
                (api_base or get_secret_str("OPENCODE_GO_API_BASE") or "https://opencode.ai/inference/go")
                .rstrip("/")
                .removesuffix("/v1"),
                "v1/models",
            ),
            headers={"Authorization": f"Bearer {go_api_key(api_key)}"} if go_api_key(api_key) else {},
        )
        response.raise_for_status()
        data: Final = TypeAdapter(dict[str, object]).validate_json(response.content)
        models: Final = TypeAdapter(tuple[Mapping[str, object], ...]).validate_python(data["data"])
        return [f"opencode_go/{entry['id']}" for entry in models if isinstance(entry.get("id"), str)]


class _GoMessagesResponseIterator(AnthropicModelResponseIterator, BaseModelResponseIterator):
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


class OpenCodeGoMessagesChatConfig(_GoReportedCostMixin, AnthropicConfig):
    def get_model_response_iterator_for_request(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: "Logging | None" = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> object:
        iterator: Final = _GoMessagesResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
            response_format_schema=JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode else None,
            bill_provider_reported_cost=bills_provider_reported_cost(getattr(logging_obj, "litellm_params", None)),
        )
        return iter(iterator) if sync_stream else iterator

    @property
    def custom_llm_provider(self) -> str:
        return "opencode_go"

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
        return ensure_api_route(go_api_base(api_base, model).rstrip("/").removesuffix("/v1"), "v1/messages")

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
        return go_headers({"anthropic-version": "2023-06-01", **headers}, litellm_params, api_key, model)

    def transform_request(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request and headers
        max_output: Final[int | None] = TypeAdapter[int | None](int | None).validate_python(
            go_model_info(model).get("max_output_tokens")
        )
        defaults: Final = {"max_tokens": max_output} if max_output else {}
        raw: Final[object] = super().transform_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # legacy Anthropic transformer accepts untyped mappings
            model,
            list(messages),
            {**defaults, **optional_params},
            dict(litellm_params),
            dict(headers),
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


class OpenCodeGoGeminiChatConfig(_GoReportedCostMixin, GoogleAIStudioGeminiConfig):
    go_usage_key: str = "usageMetadata"
    _route: ClassVar[str] = "opencode_go"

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
        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import ModelResponseIterator

        if logging_obj is None:
            raise ValueError("OpenCode Go Gemini streaming requires the request logging context")
        iterator: Final = ModelResponseIterator(
            streaming_response=streaming_response, sync_stream=sync_stream, logging_obj=logging_obj
        )
        return iter(iterator) if sync_stream else iterator

    @property
    def custom_llm_provider(self) -> str:
        return "opencode_go"

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        base: Final = ensure_api_route(
            go_api_base(api_base, model).rstrip("/").removesuffix("/v1beta"), "v1beta/models"
        )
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
            go_headers(headers or {}, litellm_params, api_key if isinstance(api_key, str) else None, model)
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


def go_chat_config(model: str) -> BaseConfig:
    match go_endpoint(model):
        case "/v1/messages":
            return OpenCodeGoMessagesChatConfig()
        case "/v1beta/models":
            return OpenCodeGoGeminiChatConfig()
        case _:
            return OpenCodeGoChatConfig()
