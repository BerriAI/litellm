from collections.abc import Mapping, Sequence
from typing import Final

from litellm.exceptions import AuthenticationError, BadRequestError
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
from litellm.llms.base_llm.auth.provider_oauth import oauth_credential_free_headers
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX

PROVIDER: Final = "claude_subscription"
MESSAGES_URL: Final = "https://api.anthropic.com/v1/messages"


def subscription_token(api_key: str | None, model: str) -> str:
    token: Final = api_key if api_key is not None else get_secret_str("CLAUDE_CODE_OAUTH_TOKEN")
    if not token or not token.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX) or any(c.isspace() for c in token):
        raise AuthenticationError(
            message="Claude subscriptions require an OAuth token from claude setup-token. "
            "Pass it as api_key or set CLAUDE_CODE_OAUTH_TOKEN. API keys are not accepted.",
            llm_provider=PROVIDER,
            model=model,
        )
    return token


def subscription_url(api_base: str | None, model: str) -> str:
    if api_base is not None and api_base.rstrip("/") not in (
        "https://api.anthropic.com",
        "https://api.anthropic.com/v1",
        MESSAGES_URL,
    ):
        raise BadRequestError(
            message="Claude subscription tokens can only be sent to https://api.anthropic.com/v1/messages",
            llm_provider=PROVIDER,
            model=model,
        )
    return MESSAGES_URL


class ClaudeSubscriptionConfig(AnthropicConfig):
    @property
    def custom_llm_provider(self) -> str:
        return PROVIDER

    @property
    def _resolved_provider(self) -> str:
        return "anthropic"

    def _resolve_chat_auth(
        self,
        headers: Mapping[str, str],
        model: str,
        params_mapping: Mapping[str, object] | None,
        api_key: str | None,
        api_base: str | None,
    ) -> tuple[Mapping[str, str], str | None, str | None, bool]:
        subscription_url(api_base, model)
        return (
            oauth_credential_free_headers(headers),
            subscription_token(api_key, model),
            None,
            False,
        )


class ClaudeSubscriptionMessagesConfig(AnthropicMessagesConfig):
    @property
    def custom_llm_provider(self) -> str:
        return PROVIDER

    @property
    def _resolved_provider(self) -> str:
        return "anthropic"

    def _provider_oauth_token(self, params: Mapping[str, object], api_base: str | None, model: str) -> None:
        return None

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return subscription_url(api_base, model)

    def validate_anthropic_messages_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, object], str | None]:  # mutable-ok: the native Messages handler updates returned headers
        token: Final = subscription_token(api_key, model)
        return super().validate_anthropic_messages_environment(
            headers=oauth_credential_free_headers(headers),
            model=model,
            messages=messages,
            optional_params=dict(optional_params),
            litellm_params=dict(litellm_params),
            api_key=token,
            api_base=subscription_url(api_base, model),
        )

    async def avalidate_anthropic_messages_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, object], str | None]:  # mutable-ok: the native Messages handler updates returned headers
        return self.validate_anthropic_messages_environment(
            headers, model, messages, optional_params, litellm_params, api_key, api_base
        )
