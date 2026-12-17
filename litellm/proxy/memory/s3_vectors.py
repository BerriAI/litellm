import asyncio
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Protocol, runtime_checkable

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel, Field

from litellm._logging import verbose_proxy_logger
from litellm.llms.s3_vectors.vector_stores.transformation import split_s3_vectors_store_id
from litellm.proxy.common_utils.semantic_text_index import Vector


@runtime_checkable
class VectorClient(Protocol):
    def query_vectors(
        self,
        *,
        vectorBucketName: str,
        indexName: str,
        queryVector: Mapping[str, Sequence[float]],
        filter: Mapping[str, object],
        topK: int,
        returnDistance: bool,
    ) -> object: ...
    def put_vectors(
        self, *, vectorBucketName: str, indexName: str, vectors: Sequence[Mapping[str, object]]
    ) -> object: ...
    def delete_vectors(self, *, vectorBucketName: str, indexName: str, keys: Sequence[str]) -> object: ...


@lru_cache(maxsize=1)
def _client() -> VectorClient:
    import boto3

    config: Final = Config(connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 2})
    client: Final[object] = boto3.Session().client("s3vectors", config=config)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # S3 Vectors stubs are optional, checked below
    if not isinstance(client, VectorClient):
        raise TypeError("Install a boto3 version supporting S3 Vectors.")
    return client


class Match(BaseModel, frozen=True):
    key: str
    distance: float = Field(ge=0, le=2)


class Matches(BaseModel, frozen=True):
    vectors: tuple[Match, ...]


def space_tag(scope: str, scope_id: str, model: str) -> str:
    return hashlib.sha256(json.dumps((scope, scope_id, model)).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class S3Index:
    store_id: str
    client: VectorClient | None = None

    def _query(self, vector: Vector, tags: Sequence[str]) -> str:
        bucket, index = split_s3_vectors_store_id(self.store_id, None)
        result: Final = (self.client or _client()).query_vectors(
            vectorBucketName=bucket,
            indexName=index,
            queryVector={"float32": list(vector)},
            filter={"space": {"$in": list(tags)}},
            topK=100,
            returnDistance=True,
        )
        return json.dumps({hit.key: 1.0 - hit.distance for hit in Matches.model_validate(result).vectors})

    async def query(self, vector: Vector, tags: Sequence[str]) -> str:
        if not tags:
            return "{}"
        try:
            return await asyncio.wait_for(asyncio.to_thread(self._query, vector, tags), timeout=4)
        except (TimeoutError, BotoCoreError, ClientError, ValueError, TypeError):
            verbose_proxy_logger.warning("Memory vector search unavailable. Using keyword matches.")
            return "{}"

    def _put(self, key: str, vector: Vector, tag: str) -> None:
        bucket, index = split_s3_vectors_store_id(self.store_id, None)
        (self.client or _client()).put_vectors(
            vectorBucketName=bucket,
            indexName=index,
            vectors=[{"key": key, "data": {"float32": list(vector)}, "metadata": {"space": tag}}],
        )

    async def put(self, key: str, vector: Vector, tag: str) -> bool:
        try:
            await asyncio.wait_for(asyncio.to_thread(self._put, key, vector, tag), timeout=4)
        except (TimeoutError, BotoCoreError, ClientError, ValueError, TypeError):
            verbose_proxy_logger.warning("Memory vector indexing unavailable. Saving a keyword-only fact.")
            return False
        return True

    def _delete(self, key: str) -> None:
        bucket, index = split_s3_vectors_store_id(self.store_id, None)
        (self.client or _client()).delete_vectors(vectorBucketName=bucket, indexName=index, keys=[key])

    async def delete(self, key: str) -> None:
        try:
            await asyncio.wait_for(asyncio.to_thread(self._delete, key), timeout=4)
        except (TimeoutError, BotoCoreError, ClientError, ValueError, TypeError):
            verbose_proxy_logger.warning("Could not remove an obsolete memory vector from S3 Vectors.")
