from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.anthropic.chat.handler import ModelResponseIterator as AnthropicModelResponseIterator
from litellm.llms.anthropic.chat.transformation import (
    ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY,
    AnthropicConfig,
    JsonModeRequest,
    request_extra_body,
)
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.llms.openai_like.chat.transformation import OpenAILikeChatConfig
from litellm.llms.routerhub.common_utils import (
    RouterHubError,
    routerhub_api_base,
    routerhub_api_key,
    routerhub_bearer_headers,
    routerhub_endpoint,
    routerhub_messages_headers,
    routerhub_model_info,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging


class RouterHubChatConfig(OpenAILikeChatConfig):
    @property
    def custom_llm_provider(self) -> str:
        return "routerhub"

    def _get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str, str | None]:
        return routerhub_api_base(api_base), routerhub_api_key(api_key)

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return ensure_api_route(routerhub_api_base(api_base).rstrip("/").removesuffix("/v1"), "v1/chat/completions")

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned headers
        return routerhub_bearer_headers(headers, api_key, model)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: Mapping[str, object] | httpx.Headers,
    ) -> BaseLLMException:
        return RouterHubError(
            status_code=status_code,
            message=error_message,
            headers=dict(headers) if not isinstance(headers, httpx.Headers) else headers,
        )

    def get_models(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> list[str]:  # mutable-ok: provider discovery requires a list
        catalogue_url: Final = ensure_api_route(
            routerhub_api_base(api_base).rstrip("/").removesuffix("/v1"),
            "models.json",
        )
        response: Final = litellm.module_level_client.get(  # pyright: ignore[reportUnknownMemberType]  # legacy HTTP wrapper has untyped query parameters
            url=catalogue_url,
        )
        response.raise_for_status()
        data: Final = TypeAdapter(dict[str, object]).validate_json(response.content)
        models: Final = TypeAdapter(tuple[Mapping[str, object], ...]).validate_python(data["models"])
        return [f"routerhub/{entry['id']}" for entry in models if isinstance(entry.get("id"), str)]


class _RouterHubMessagesResponseIterator(AnthropicModelResponseIterator, BaseModelResponseIterator):
    http_response: httpx.Response | None = None

    def close(self) -> None:
        BaseModelResponseIterator.close(self)

    async def aclose(self) -> None:
        if self.sync_stream:
            self.close()
            return
        await BaseModelResponseIterator.aclose(self)


class RouterHubMessagesChatConfig(AnthropicConfig):
    def get_model_response_iterator_for_request(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: "Logging | None" = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> object:
        raw_reverse_map: Final = (
            litellm_params.get(ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY) if litellm_params is not None else None
        )
        tool_name_reverse_map: Final[dict[str, str] | None] = (
            TypeAdapter(dict[str, str]).validate_python(raw_reverse_map)
            if isinstance(raw_reverse_map, Mapping)
            else None
        )
        iterator: Final = _RouterHubMessagesResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
            tool_name_reverse_map=tool_name_reverse_map,
            response_format_schema=JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode else None,
        )
        return iter(iterator) if sync_stream else iterator

    @property
    def custom_llm_provider(self) -> str:
        return "routerhub"

    def translates_prompt_cache_breakpoint(self, model: str) -> bool:
        return True

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return ensure_api_route(routerhub_api_base(api_base).rstrip("/").removesuffix("/v1"), "v1/messages")

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned headers
        return routerhub_messages_headers(headers, api_key, model)

    def transform_request(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request
        max_output: Final[int | None] = TypeAdapter[int | None](int | None).validate_python(
            routerhub_model_info(model).get("max_output_tokens")
        )
        defaults: Final = {"max_tokens": max_output} if max_output else {}
        raw: Final[object] = super().transform_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # legacy Anthropic transformer accepts untyped mappings
            model,
            list(messages),
            {**defaults, **optional_params},
            litellm_params if isinstance(litellm_params, dict) else dict(litellm_params),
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


def routerhub_chat_config(model: str) -> BaseConfig:
    if routerhub_endpoint(model) == "/v1/messages":
        return RouterHubMessagesChatConfig()
    return RouterHubChatConfig()
