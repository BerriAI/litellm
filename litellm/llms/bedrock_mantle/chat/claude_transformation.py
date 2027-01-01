from collections.abc import Mapping

from litellm.llms.base_llm.chat.transformation import BaseConfig, ChatCallTarget
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.chat.mantle.transformation import AmazonMantleConfig, with_requested_resumption_beta
from litellm.llms.bedrock_mantle.chat.transformation import BedrockMantleChatConfig
from litellm.llms.bedrock_mantle.common_utils import (
    BedrockMantleAuthMixin,
    is_mantle_claude_model,
    mantle_chat_call_target,
)
from litellm.llms.bedrock_mantle.messages.transformation import build_mantle_native_messages_url


class BedrockMantleClaudeChatConfig(BedrockMantleAuthMixin, AmazonMantleConfig):
    def __init__(self, aws_signer: BaseAWSLLM | None = None, model_info: Mapping[str, object] | None = None) -> None:
        AmazonMantleConfig.__init__(self, model_info=model_info)
        self._aws_signer = aws_signer or self

    @property
    def custom_llm_provider(self) -> str | None:
        return "bedrock_mantle"

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        return build_mantle_native_messages_url(api_base=api_base, litellm_params=litellm_params)

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return mantle_chat_call_target(target, type(self).get_config())

    def sign_request(
        self,
        headers: Mapping[str, object],
        optional_params: Mapping[str, object],
        request_data: Mapping[str, object],
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict[str, object], bytes | None]:  # mutable-ok: the base sign_request returns a dict
        return super().sign_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # declared with a bare dict
            headers=with_requested_resumption_beta(headers, request_data, api_base, optional_params),
            optional_params=dict(optional_params),
            request_data=dict(request_data),
            api_base=api_base,
            api_key=api_key,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )


def bedrock_mantle_chat_config(model: str, model_info: Mapping[str, object] | None = None) -> BaseConfig:
    if is_mantle_claude_model(model):
        return BedrockMantleClaudeChatConfig(model_info=model_info)
    return BedrockMantleChatConfig()
