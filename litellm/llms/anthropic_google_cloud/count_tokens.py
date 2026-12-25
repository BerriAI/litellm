from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import JsonValue

from litellm.llms.anthropic.count_tokens.token_counter import AnthropicTokenCounter
from litellm.llms.base_llm.base_utils import optional_str

from .common_utils import (
    ANTHROPIC_GOOGLE_CLOUD,
    SHARED_GOOGLE_ACCESS_TOKEN_SOURCE,
    AnthropicGoogleCloudAuth,
    GoogleAccessTokenSource,
    GoogleCloudDeployment,
)


@dataclass(frozen=True, slots=True)
class AnthropicGoogleCloudCountUpstream:
    auth: AnthropicGoogleCloudAuth

    @property
    def provider(self) -> str:
        return ANTHROPIC_GOOGLE_CLOUD

    async def auth_header_and_api_base(
        self, litellm_params: Mapping[str, object], model: str, client_oauth_token: str | None
    ) -> tuple[Mapping[str, str] | None, str | None]:
        deployment: Final = GoogleCloudDeployment.from_params(litellm_params)
        api_base: Final = optional_str(litellm_params.get("api_base"))
        invoke_base: Final = await self.auth.aapi_base(api_base, deployment, model)
        token: Final = await self.auth.aaccess_token(
            optional_str(litellm_params.get("api_key")), api_base, deployment, model
        )
        return {"authorization": f"Bearer {token}"}, invoke_base

    async def prepare_count_request(
        self, litellm_params: Mapping[str, object], url: str, headers: Mapping[str, str], body: Mapping[str, JsonValue]
    ) -> tuple[Mapping[str, str], Mapping[str, JsonValue] | bytes]:
        return headers, body


def anthropic_google_cloud_token_counter(
    token_source: GoogleAccessTokenSource = SHARED_GOOGLE_ACCESS_TOKEN_SOURCE,
) -> AnthropicTokenCounter:
    return AnthropicTokenCounter(upstream=AnthropicGoogleCloudCountUpstream(AnthropicGoogleCloudAuth(token_source)))
