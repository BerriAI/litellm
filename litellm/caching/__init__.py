from collections.abc import Sequence
from typing import TYPE_CHECKING

from litellm._lazy_imports import lazy_names, resolve_lazy_attribute

if TYPE_CHECKING:
    from litellm.caching.azure_blob_cache import AzureBlobCache
    from litellm.caching.gcs_cache import GCSCache
    from litellm.caching.qdrant_semantic_cache import QdrantSemanticCache
    from litellm.caching.redis_cluster_cache import RedisClusterCache
    from litellm.caching.redis_semantic_cache import RedisSemanticCache
    from litellm.caching.s3_cache import S3Cache

from .caching import Cache, LiteLLMCacheType
from .dual_cache import DualCache
from .in_memory_cache import InMemoryCache
from .redis_cache import RedisCache


def __getattr__(name: str) -> object:
    return resolve_lazy_attribute(__name__, name)


def __dir__() -> Sequence[str]:
    return sorted(set(globals()) | lazy_names(__name__))
