"""Response types for the model listing/retrieve endpoints (/v1/models, /models)."""

from collections.abc import Sequence
from typing import Literal

from typing_extensions import NotRequired, ReadOnly, TypedDict


class ModelInfoMetadata(TypedDict):
    fallbacks: list[str]


class ModelInfoResponse(TypedDict):
    """OpenAI-compatible model object. `mode`, `supported_endpoints`,
    `max_input_tokens`, `max_output_tokens`, and reasoning metadata
    (`supports_reasoning`, `reasoning_effort_levels`,
    `default_reasoning_effort`) are attached when the cost map or deployment
    config knows them; `metadata` is present only with include_metadata=true.
    """

    id: str
    object: Literal["model"]
    created: int
    owned_by: str
    mode: NotRequired[str]
    supported_endpoints: NotRequired[ReadOnly[tuple[str, ...]]]
    max_input_tokens: NotRequired[int]
    max_output_tokens: NotRequired[int]
    supports_reasoning: ReadOnly[NotRequired[bool]]
    reasoning_effort_levels: ReadOnly[NotRequired[Sequence[str]]]
    default_reasoning_effort: ReadOnly[NotRequired[str]]
    metadata: NotRequired[ModelInfoMetadata]
