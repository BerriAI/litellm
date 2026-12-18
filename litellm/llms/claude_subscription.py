from collections.abc import Mapping, Sequence
from typing import Final

from litellm.exceptions import AuthenticationError, BadRequestError
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
from litellm.llms.base_llm.auth.provider_oauth import oauth_credential_free_headers
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX

PROVIDER: Final = "claude_subscription"
MESSAGES_URL: Final = "https://api.anthropic.com/v1/messages"


def subscription_token(token: str | None, model: str) -> str:
    # An unset deployment must not borrow the local Claude Code login.
    if not token or not token.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX) or any(c.isspace() for c in token):
        raise AuthenticationError(
            message="Claude subscriptions require an OAuth token from claude setup-token. "
            "Set api_key explicitly on each deployment. API keys are not accepted.",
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
        # The native handler builds its URL from this validated base on both sync and async calls.
        return super().validate_anthropic_messages_environment(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # base returns an unparameterized headers dict
            headers=oauth_credential_free_headers(headers),
            model=model,
            messages=messages,
            optional_params=dict(optional_params),
            litellm_params=dict(litellm_params),
            api_key=token,
            api_base=subscription_url(api_base, model),
        )
