from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel
from typing_extensions import (
    NotRequired,
    ReadOnly,
    Required,
    TypedDict,
)

from .openai import ChatCompletionUsageBlock, ImageURLObject


class GenericStreamingChunk(TypedDict, total=False):
    text: Required[str]
    is_finished: Required[bool]
    finish_reason: Required[str | None]
    logprobs: BaseModel | None
    original_chunk: BaseModel | None
    usage: BaseModel | None


class DatabricksTextContent(TypedDict, total=False):
    type: Literal["text"]
    text: Required[str]
    citations: list[dict[str, object]] | None


class DatabricksReasoningSummary(TypedDict):
    type: Literal["summary_text"]
    text: str
    signature: str


class DatabricksReasoningContent(TypedDict, total=False):
    type: Literal["reasoning"]
    summary: Required[list[DatabricksReasoningSummary]]
    citations: list[dict[str, object]] | None


class DatabricksImageContent(TypedDict):
    type: ReadOnly[Literal["image_url"]]
    image_url: ReadOnly[ImageURLObject]


AllDatabricksContentListValues = DatabricksTextContent | DatabricksReasoningContent | DatabricksImageContent

AllDatabricksContentValues = str | list[AllDatabricksContentListValues]


class DatabricksFunction(TypedDict, total=False):
    name: Required[str]
    description: dict | str
    parameters: dict
    strict: bool


class DatabricksTool(TypedDict):
    function: DatabricksFunction
    type: Literal["function"]


class DatabricksMessage(TypedDict, total=False):
    role: Required[str]
    content: ReadOnly[AllDatabricksContentValues | None]
    tool_calls: list[DatabricksTool] | None
    reasoning_content: ReadOnly[str | None]
    reasoning: ReadOnly[str | None]


class DatabricksDelta(TypedDict, total=False):
    role: ReadOnly[str]
    content: ReadOnly[AllDatabricksContentValues | None]
    reasoning_content: ReadOnly[str | None]


class DatabricksChoice(TypedDict, total=False):
    index: Required[int]
    message: Required[DatabricksMessage]
    finish_reason: Required[str | None]
    logprobs: ReadOnly[Mapping[str, object] | None]
    extra_fields: str


class DatabricksResponse(TypedDict):
    id: str
    object: str
    created: int
    model: str
    choices: list[DatabricksChoice]
    usage: ChatCompletionUsageBlock
    system_fingerprint: NotRequired[ReadOnly[str | None]]
