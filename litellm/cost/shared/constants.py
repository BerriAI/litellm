from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Protocol

from pydantic import TypeAdapter

from litellm.types.utils import PassthroughCallTypes
from litellm.types.videos.utils import VIDEO_STATUS_CALL_TYPES
from litellm.utils import CallTypes

A2A_CALL_TYPES: Final = frozenset(
    {
        CallTypes.asend_message.value,
        CallTypes.send_message.value,
    }
)


VIDEO_CALL_TYPES: Final = frozenset(
    {
        CallTypes.create_video.value,
        CallTypes.acreate_video.value,
        CallTypes.video_edit.value,
        CallTypes.avideo_edit.value,
        CallTypes.video_remix.value,
        CallTypes.avideo_remix.value,
    }
)


VIDEO_CALL_TYPES_THAT_GENERATE_NOTHING: Final = VIDEO_STATUS_CALL_TYPES | frozenset(
    {
        CallTypes.video_retrieve.value,
        CallTypes.avideo_retrieve.value,
        CallTypes.video_content.value,
        CallTypes.avideo_content.value,
        CallTypes.video_list.value,
        CallTypes.avideo_list.value,
        CallTypes.video_delete.value,
        CallTypes.avideo_delete.value,
        CallTypes.video_create_character.value,
        CallTypes.avideo_create_character.value,
        CallTypes.video_get_character.value,
        CallTypes.avideo_get_character.value,
    }
)


IMAGE_CALL_TYPES: Final = frozenset(
    {
        CallTypes.image_generation.value,
        CallTypes.aimage_generation.value,
        PassthroughCallTypes.passthrough_image_generation.value,
        CallTypes.image_edit.value,
        CallTypes.aimage_edit.value,
    }
)


SPEECH_CALL_TYPES: Final = frozenset(
    {
        CallTypes.speech.value,
        CallTypes.aspeech.value,
    }
)


TRANSCRIPTION_CALL_TYPES: Final = frozenset(
    {
        CallTypes.atranscription.value,
        CallTypes.transcription.value,
    }
)


RERANK_CALL_TYPES: Final = frozenset(
    {
        CallTypes.rerank.value,
        CallTypes.arerank.value,
    }
)


SEARCH_CALL_TYPES: Final = frozenset(
    {
        CallTypes.search.value,
        CallTypes.asearch.value,
    }
)


CALL_TYPES_WITH_DEDICATED_PRICING: Final = frozenset(
    {
        CallTypes.ocr.value,
        CallTypes.aocr.value,
        CallTypes.retrieve_batch.value,
        CallTypes.aretrieve_batch.value,
        CallTypes.vector_store_search.value,
        CallTypes.avector_store_search.value,
    }
)


AREALTIME_CALL_TYPE: Final = CallTypes.arealtime.value


RUST_PRICED_CALL_TYPES: Final = frozenset(
    {
        CallTypes.completion.value,
        CallTypes.acompletion.value,
        CallTypes.anthropic_messages.value,
        CallTypes.aanthropic_messages.value,
    }
)


RUST_PRICED_PROVIDERS: Final = frozenset({"anthropic", "bedrock", "vertex_ai", "azure_ai"})


MCP_CALL_TYPES: Final = frozenset({CallTypes.call_mcp_tool.value, CallTypes.list_mcp_tools.value})


class SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


class SupportsGetWithDefault(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


NO_HIDDEN_VALUE: Final = object()


NO_HIDDEN_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})


ATTRIBUTE_VALUE: Final = TypeAdapter(object)
