"""
Upstash Redis Semantic Cache implementation for LiteLLM

RedisVL drives semantic caching through the RediSearch FT.* commands, which
Upstash Redis does not implement. Upstash Redis has its own vector index
commands (VECTOR.*) instead, so this backend keeps one vector index per cache
key scope, stores each prompt embedding in it under a hash of the prompt, and
keeps the cached response in a plain key next to the index. All calls go
through the Upstash Redis REST API. Prompt extraction, embedding generation,
and cached-response parsing are reused from RedisSemanticCache since those are
backend agnostic.
"""

import hashlib
import struct
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import TypeAdapter
from upstash_redis import Redis
from upstash_redis.asyncio import Redis as AsyncRedis
from upstash_redis.asyncio.client import AsyncPipeline
from upstash_redis.client import Pipeline
from upstash_redis.vector import VectorQueryResult

from litellm._logging import print_verbose
from litellm.litellm_core_utils.core_helpers import set_item
from litellm.types.semantic_cache import semantic_similarity_override

from ._embedding_router import resolve_embedding_timeout
from .redis_semantic_cache import RedisSemanticCache

_REQUEST_METADATA: Final[TypeAdapter[dict[str, object] | None]] = TypeAdapter(  # mutable-ok: parent takes a dict
    dict[str, object] | None
)


class UpstashSemanticCache(RedisSemanticCache):
    """
    Upstash Redis-backed semantic cache for LLM responses.

    Each cache key scope gets its own vector index. Entries written without a ttl expire after
    DEFAULT_UPSTASH_TTL seconds, so indexes for scopes that stop being used do not pile up.
    """

    DEFAULT_UPSTASH_INDEX_NAME: str = "litellm_semantic_cache_index"
    DEFAULT_UPSTASH_TTL: int = 24 * 60 * 60  # 1 day

    def __init__(
        self,
        similarity_threshold: float | None = None,
        embedding_model: str = "text-embedding-ada-002",
        index_name: str | None = None,
        sync_client: Redis | None = None,
        async_client: AsyncRedis | None = None,
        embedding_max_input_tokens: int | None = None,
        embedding_timeout: float | None = None,
    ) -> None:
        if similarity_threshold is None:
            raise ValueError("similarity_threshold must be provided, passed None")

        self.similarity_threshold = similarity_threshold
        self.embedding_model = embedding_model
        self.embedding_max_input_tokens = embedding_max_input_tokens
        self.embedding_timeout = resolve_embedding_timeout(embedding_timeout)
        self.index_name = index_name or self.DEFAULT_UPSTASH_INDEX_NAME

        self.sync_client = sync_client if sync_client is not None else Redis.from_env()
        self.async_client = async_client if async_client is not None else AsyncRedis.from_env()

        print_verbose(f"Upstash semantic-cache initializing index - {self.index_name}")

    def _scope_index(self, key: str) -> str:
        return f"{self.index_name}:{hashlib.sha256(str(key).encode('utf-8')).hexdigest()}"

    @staticmethod
    def _prompt_id(prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    @staticmethod
    def _embedding_to_bytes(embedding: Sequence[float]) -> bytes:
        return struct.pack(f"<{len(embedding)}f", *embedding)

    def _request_prompt(self, request: Mapping[str, object]) -> str | None:
        return self._get_prompt_from_kwargs(**request)  # pyright: ignore[reportUnknownMemberType]  # untyped parent

    def _request_ttl(self, request: Mapping[str, object]) -> int:
        ttl: Final[int | None] = self._get_ttl(**request)  # pyright: ignore[reportUnknownMemberType]  # untyped parent
        return self.DEFAULT_UPSTASH_TTL if ttl is None else ttl

    def _queue_set(
        self,
        pipeline: Pipeline | AsyncPipeline,
        key: str,
        prompt: str,
        value: str,
        embedding: Sequence[float],
        ttl: int,
    ) -> None:
        index: Final = self._scope_index(key)
        prompt_id: Final = self._prompt_id(prompt)
        pipeline.vector.create_index(name=index, dimension=len(embedding), metric="COSINE", exists_ok=True)
        pipeline.vector.index(index).add(prompt_id, self._embedding_to_bytes(embedding))
        pipeline.set(f"{index}:{prompt_id}", value, ex=ttl)
        # The index lives as long as its longest-lived entry: NX sets a TTL on a new index, GT only extends it
        pipeline.expire(index, ttl, nx=True)
        pipeline.expire(index, ttl, gt=True)

    @staticmethod
    def _record_similarity(metadata: object, similarity: float) -> None:
        if metadata is not None:
            set_item(metadata, "semantic-similarity", similarity)

    def _best_match(self, matches: Sequence[VectorQueryResult], cache_controls: object) -> tuple[float, str | None]:
        if not matches:
            return 0.0, None

        # VECTOR.QUERY maps cosine similarity from [-1, 1] onto a [0, 1] score
        similarity: Final = 2 * matches[0].score - 1
        threshold: Final = semantic_similarity_override(cache_controls)
        if not similarity >= (self.similarity_threshold if threshold is None else threshold):  # NaN is a miss
            return similarity, None
        return similarity, matches[0].id

    def set_cache(self, key: str, value: object, **kwargs: object) -> None:  # kwargs-ok: BaseCache interface
        print_verbose(f"Upstash semantic-cache set_cache, kwargs: {kwargs}")
        try:
            prompt: Final = self._request_prompt(kwargs)
            if prompt is None:
                print_verbose("No prompt provided for semantic caching")
                return

            embedding: Final = self._get_embedding(prompt)
            pipeline: Final = self.sync_client.pipeline()
            self._queue_set(pipeline, key, prompt, str(value), embedding, self._request_ttl(kwargs))
            pipeline.exec()  # pyright: ignore[reportUnknownMemberType]  # exec results are typed List[Unknown]
        except Exception as e:  # noqa: BLE001  # a cache failure must not fail the request
            print_verbose(f"Error in Upstash semantic-cache set_cache: {e}")

    def get_cache(self, key: str, **kwargs: object) -> object:  # kwargs-ok: BaseCache interface
        print_verbose(f"Upstash semantic-cache get_cache, kwargs: {kwargs}")
        try:
            prompt: Final = self._request_prompt(kwargs)
            if prompt is None:
                self._record_similarity(kwargs.get("metadata"), 0.0)
                return None

            embedding: Final = self._get_embedding(prompt)
            index: Final = self._scope_index(key)
            matches: Final = self.sync_client.vector.index(index).query(
                vector=self._embedding_to_bytes(embedding), top_k=1
            )
            similarity, match_id = self._best_match(matches, kwargs.get("cache"))
            self._record_similarity(kwargs.get("metadata"), similarity)
            if match_id is None:
                return None
            cached_response: Final = self.sync_client.get(f"{index}:{match_id}")
            if cached_response is None:
                self.sync_client.vector.index(index).delete(match_id)
            return self._get_cache_logic(cached_response)
        except Exception as e:  # noqa: BLE001  # a cache failure must not fail the request
            print_verbose(f"Error in Upstash semantic-cache get_cache: {e}")
            self._record_similarity(kwargs.get("metadata"), 0.0)

    async def async_set_cache(
        self,
        key: str,
        value: object,
        **kwargs: object,  # kwargs-ok: BaseCache interface
    ) -> None:
        print_verbose(f"Async Upstash semantic-cache set_cache, kwargs: {kwargs}")
        try:
            prompt: Final = self._request_prompt(kwargs)
            if prompt is None:
                print_verbose("No prompt provided for semantic caching")
                return

            metadata: Final = _REQUEST_METADATA.validate_python(kwargs.get("metadata"))
            embedding: Final = await self._get_async_embedding(prompt, metadata=metadata)
            pipeline: Final = self.async_client.pipeline()
            self._queue_set(pipeline, key, prompt, str(value), embedding, self._request_ttl(kwargs))
            await pipeline.exec()  # pyright: ignore[reportUnknownMemberType]  # exec results are typed List[Unknown]
        except Exception as e:  # noqa: BLE001  # a cache failure must not fail the request
            print_verbose(f"Error in async Upstash semantic-cache set_cache: {e}")

    async def async_get_cache(self, key: str, **kwargs: object) -> object:  # kwargs-ok: BaseCache interface
        print_verbose(f"Async Upstash semantic-cache get_cache, kwargs: {kwargs}")
        try:
            prompt: Final = self._request_prompt(kwargs)
            if prompt is None:
                self._record_similarity(kwargs.get("metadata"), 0.0)
                return None

            metadata: Final = _REQUEST_METADATA.validate_python(kwargs.get("metadata"))
            embedding: Final = await self._get_async_embedding(prompt, metadata=metadata)
            index: Final = self._scope_index(key)
            matches: Final = await self.async_client.vector.index(index).query(
                vector=self._embedding_to_bytes(embedding), top_k=1
            )
            similarity, match_id = self._best_match(matches, kwargs.get("cache"))
            self._record_similarity(kwargs.get("metadata"), similarity)
            if match_id is None:
                return None
            cached_response: Final = await self.async_client.get(f"{index}:{match_id}")
            if cached_response is None:
                await self.async_client.vector.index(index).delete(match_id)
            return self._get_cache_logic(cached_response)
        except Exception as e:  # noqa: BLE001  # a cache failure must not fail the request
            print_verbose(f"Error in async Upstash semantic-cache get_cache: {e}")
            self._record_similarity(kwargs.get("metadata"), 0.0)

    async def _index_info(self) -> Mapping[str, object]:
        return {"index_name": self.index_name, "ping": await self.async_client.ping()}
