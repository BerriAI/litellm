from collections.abc import AsyncIterator, Iterator, Mapping
from typing import TYPE_CHECKING, Final

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm.llms.anthropic.chat.handler import ModelResponseIterator
from litellm.llms.anthropic.chat.transformation import (
    ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY,
    AnthropicConfig,
    JsonModeRequest,
)
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

from ..common_utils import (
    ANTHROPIC_GOOGLE_CLOUD,
    SHARED_GOOGLE_ACCESS_TOKEN_SOURCE,
    AnthropicGoogleCloudAuth,
    GoogleAccessTokenSource,
    GoogleCloudDeployment,
    without_non_request_params,
    without_route_owned_headers,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging

_TOOL_NAME_REVERSE_MAP: Final = TypeAdapter[dict[str, str] | None](dict[str, str] | None)


class _ResponseOwningIterator(ModelResponseIterator, BaseModelResponseIterator):
    http_response: httpx.Response | None = None

    def close(self) -> None:
        BaseModelResponseIterator.close(self)

    async def aclose(self) -> None:
        if self.sync_stream:
            self.close()
            return
        await BaseModelResponseIterator.aclose(self)


class AnthropicGoogleCloudConfig(AnthropicConfig):
    def __init__(self, token_source: GoogleAccessTokenSource = SHARED_GOOGLE_ACCESS_TOKEN_SOURCE) -> None:
        super().__init__()
        self._auth: Final = AnthropicGoogleCloudAuth(token_source)

    @property
    def custom_llm_provider(self) -> str | None:
        return ANTHROPIC_GOOGLE_CLOUD

    def sends_mcp_toolsets(self) -> bool:
        return False

    def _resolve_chat_auth(
        self,
        headers: Mapping[str, str],
        model: str,
        params_mapping: Mapping[str, object] | None,
        api_key: str | None,
        api_base: str | None,
    ) -> tuple[Mapping[str, str], str | None, str | None, bool]:
        deployment: Final = GoogleCloudDeployment.from_params(params_mapping or {})
        return (
            without_route_owned_headers(headers),
            None,
            self._auth.access_token(api_key, api_base, deployment, model),
            False,
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return self._auth.messages_url(
            api_base, GoogleCloudDeployment.from_params(optional_params, litellm_params), model
        )

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: overrides the base config's transform_request contract
        optional_params: dict[str, object],  # mutable-ok: overrides the base config's transform_request contract
        litellm_params: dict[str, object],  # mutable-ok: overrides the base config's transform_request contract
        headers: dict[str, str],  # mutable-ok: overrides the base config's transform_request contract
    ) -> dict[str, object]:  # mutable-ok: the handler adds to the request body it gets back
        return super().transform_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the parent returns a bare dict
            model=model,
            messages=messages,
            optional_params=dict(without_non_request_params(optional_params)),
            litellm_params=litellm_params,
            headers=headers,
        )

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> ModelResponseIterator:
        return self.get_model_response_iterator_for_request(
            streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode, optional_params={}
        )

    def get_model_response_iterator_for_request(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: "Logging | None" = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> ModelResponseIterator:
        return _ResponseOwningIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=bool(json_mode),
            response_format_schema=JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode else None,
            tool_name_reverse_map=_TOOL_NAME_REVERSE_MAP.validate_python(
                litellm_params.get(ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY) if litellm_params else None
            ),
        )
