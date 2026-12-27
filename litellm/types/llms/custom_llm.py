from typing import TYPE_CHECKING

from typing_extensions import NotRequired, ReadOnly, TypedDict

if TYPE_CHECKING:
    from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
    from litellm.llms.custom_llm import CustomLLM


class CustomLLMItem(TypedDict):
    provider: str
    is_plugin: NotRequired[ReadOnly[bool]]
    custom_handler: ReadOnly["CustomLLM | BaseVideoConfig"]
