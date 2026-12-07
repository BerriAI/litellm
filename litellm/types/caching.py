from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Final, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm.types.llms.base import LiteLLMBaseModel


class LiteLLMCacheType(str, Enum):
    LOCAL = "local"
    REDIS = "redis"
    REDIS_SEMANTIC = "redis-semantic"
    VALKEY_SEMANTIC = "valkey-semantic"
    S3 = "s3"
    QDRANT_SEMANTIC = "qdrant-semantic"
    AZURE_BLOB = "azure-blob"
    GCS = "gcs"


class SemanticCacheScope(str, Enum):
    KEY = "key"
    END_USER = "end_user"


CachingSupportedCallTypes = Literal[
    "completion",
    "acompletion",
    "embedding",
    "aembedding",
    "atranscription",
    "transcription",
    "atext_completion",
    "text_completion",
    "arerank",
    "rerank",
    "responses",
    "aresponses",
    "anthropic_messages",
    "aanthropic_messages",
]

DEFAULT_CACHING_SUPPORTED_CALL_TYPES: tuple[CachingSupportedCallTypes, ...] = (
    "completion",
    "acompletion",
    "embedding",
    "aembedding",
    "atranscription",
    "transcription",
    "atext_completion",
    "text_completion",
    "arerank",
    "rerank",
    "responses",
    "aresponses",
    "anthropic_messages",
    "aanthropic_messages",
)


class CallerMessageCount(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    count: int = Field(ge=0)


class RedisPipelineIncrementOperation(TypedDict):
    """
    TypeDict for 1 Redis Pipeline Increment Operation
    """

    key: str
    increment_value: float
    ttl: int | None


class RedisPipelineSetOperation(TypedDict):
    """
    TypeDict for 1 Redis Pipeline Set Operation
    """

    key: str
    value: object
    ttl: int | None


class RedisPipelineRpushOperation(TypedDict):
    """
    TypedDict for 1 Redis Pipeline RPUSH Operation
    """

    key: str
    values: ReadOnly[Sequence[str]]


class RedisPipelineLpopOperation(TypedDict):
    """
    TypedDict for 1 Redis Pipeline LPOP Operation
    """

    key: str
    count: int | None


DynamicCacheControl = TypedDict(
    "DynamicCacheControl",
    {
        # Will cache the response for the user-defined amount of time (in seconds).
        "ttl": int | None,
        # Namespace to use for caching
        "namespace": str | None,
        # Max Age to use for caching
        "s-maxage": int | None,
        "s-max-age": int | None,
        # Will not return a cached response, but instead call the actual endpoint.
        "no-cache": bool | None,
        # Will not store the response in the cache.
        "no-store": bool | None,
    },
)


class CachePingResponse(LiteLLMBaseModel):
    status: str
    cache_type: str
    ping_response: bool | None = None
    set_cache_response: str | None = None
    litellm_cache_params: str | None = None

    # intentionally a dict, since we run masker.mask_dict() on HealthCheckCacheParams
    health_check_cache_params: dict | None = None


class HealthCheckCacheParams(LiteLLMBaseModel):
    """
    Cache Params returned on /cache/ping call
    """

    host: str | None = None
    port: str | int | None = None
    redis_kwargs: dict[str, object] | None = None
    namespace: str | None = None
    redis_version: str | int | float | None = None


EMBEDDING_CACHE_FORMAT_VERSION: Final = 2

CACHED_STREAM_EVENTS_KEY: Final = "litellm_cached_anthropic_sse_events"


class CachedEmbedding(TypedDict):
    """Type definition for cached embedding objects"""

    embedding: ReadOnly[list[float] | str | None]
    index: ReadOnly[int | None]
    object: ReadOnly[str | None]
    model: ReadOnly[str | None]
    prompt_tokens: ReadOnly[int | None]
    prompt_tokens_details: ReadOnly[dict | None]
    format_version: ReadOnly[int]
    litellm_model_prefix: ReadOnly[str | None]
    requested_dimensions: ReadOnly[int | None]


REQUESTED_DIMENSIONS_FIELD: Final = "requested_dimensions"
_REQUESTED_DIMENSIONS: Final[TypeAdapter[int]] = TypeAdapter(PositiveInt)


def requested_embedding_dimensions(kwargs: Mapping[str, object]) -> int | None:
    """The vector size a provider that coerces ``dimensions`` to an integer would return, e.g. ``"128"`` as 128."""
    dimensions: Final = kwargs.get("dimensions")
    if isinstance(dimensions, bool):
        return None
    try:
        return _REQUESTED_DIMENSIONS.validate_python(dimensions)
    except ValidationError:
        return None
