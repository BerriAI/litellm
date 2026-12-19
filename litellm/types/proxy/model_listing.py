"""Response types for the model listing/retrieve endpoints (/v1/models, /models)."""

from collections.abc import Sequence
from typing import Literal

from typing_extensions import NotRequired, ReadOnly, TypedDict


class ModelInfoMetadata(TypedDict):
    fallbacks: list[str]


class ModelInfoResponse(TypedDict):
    """OpenAI-compatible model object. `mode`, `supported_endpoints`, `max_input_tokens`,
    and `max_output_tokens` are attached when the cost map or deployment config
    knows them; `metadata` is present only with include_metadata=true.
    """

    id: str
    object: Literal["model"]
    created: int
    owned_by: str
    mode: NotRequired[str]
    supported_endpoints: ReadOnly[NotRequired[Sequence[str]]]
    max_input_tokens: NotRequired[int]
    max_output_tokens: NotRequired[int]
    metadata: NotRequired[ModelInfoMetadata]
