from collections.abc import Mapping, Sequence
from typing import Final

from litellm.llms.anthropic.messages.api_versions import requested_api_version
from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

from ..common_utils import (
    ANTHROPIC_GOOGLE_CLOUD,
    SHARED_GOOGLE_ACCESS_TOKEN_SOURCE,
    AnthropicGoogleCloudAuth,
    GoogleAccessTokenSource,
    GoogleCloudDeployment,
    without_route_owned_headers,
)


class AnthropicGoogleCloudMessagesConfig(AnthropicMessagesConfig):
    def __init__(self, token_source: GoogleAccessTokenSource = SHARED_GOOGLE_ACCESS_TOKEN_SOURCE) -> None:
        super().__init__()
        self._auth: Final = AnthropicGoogleCloudAuth(token_source)

    @property
    def custom_llm_provider(self) -> str | None:
        return ANTHROPIC_GOOGLE_CLOUD

    @property
    def _beta_headers_provider(self) -> str:
        return "anthropic"

    def anthropic_api_version(self, headers: Mapping[str, object], api_base: str | None) -> str | None:
        return requested_api_version(headers)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return self._auth.messages_url(api_base, GoogleCloudDeployment.from_params(litellm_params), model)

    def validate_anthropic_messages_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],  # mutable-ok: finalize_messages_headers takes the request params dict
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, object], str | None]:  # mutable-ok: the handler keeps writing to the returned headers
        deployment: Final = GoogleCloudDeployment.from_params(litellm_params)
        invoke_base: Final = self._auth.api_base(api_base, deployment, model)
        token: Final = self._auth.access_token(api_key, api_base, deployment, model)
        return self._authorized(headers, token, optional_params, messages), invoke_base

    async def avalidate_anthropic_messages_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],  # mutable-ok: finalize_messages_headers takes the request params dict
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, object], str | None]:  # mutable-ok: the handler keeps writing to the returned headers
        deployment: Final = GoogleCloudDeployment.from_params(litellm_params)
        invoke_base: Final = await self._auth.aapi_base(api_base, deployment, model)
        token: Final = await self._auth.aaccess_token(api_key, api_base, deployment, model)
        return self._authorized(headers, token, optional_params, messages), invoke_base

    def _authorized(
        self,
        headers: Mapping[str, object],
        token: str,
        optional_params: dict[str, object],  # mutable-ok: finalize_messages_headers takes the request params dict
        messages: Sequence[object],
    ) -> dict[str, object]:  # mutable-ok: the handler keeps writing to the returned headers
        return self.finalize_messages_headers(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the parent returns a bare dict
            {**without_route_owned_headers(headers), "authorization": f"Bearer {token}"}, optional_params, messages
        )
