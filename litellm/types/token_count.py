from typing import Literal, TypeAlias

from typing_extensions import NotRequired, ReadOnly, TypedDict

TokenCountSource: TypeAlias = Literal["provider", "token_count_model", "local_estimate"]
TokenCountTokenizer: TypeAlias = Literal["kimi_k3"]
TokenCountProvider: TypeAlias = Literal["bedrock", "bedrock_mantle", "xai"]
TokenCountThinkingSwitch: TypeAlias = Literal[
    "reasoning_effort",
    "thinking",
    "reasoning.effort",
    "reasoning.enabled",
    "chat_template_kwargs.thinking",
    "chat_template_kwargs.enable_thinking",
    "chat_template_args.thinking",
    "chat_template_args.enable_thinking",
    "reasoning_effort.minimal_is_off",
]


class TokenCountModelInfo(TypedDict):
    model: ReadOnly[str]
    region: ReadOnly[NotRequired[str]]
    litellm_provider: ReadOnly[NotRequired[TokenCountProvider]]


class TokenCountSourceFields(TypedDict, total=False):
    litellm_count_source: ReadOnly[TokenCountSource]
    litellm_count_model: ReadOnly[str]
