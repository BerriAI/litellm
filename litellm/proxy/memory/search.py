"""Optional embeddings for memory content search. Text and permissions stay in Postgres."""

import asyncio
import hashlib
import json
import math
from collections.abc import Mapping
from typing import ClassVar, Final, Literal

import httpx
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import HTTPException
from openai import OpenAIError
from pydantic import BaseModel

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.exceptions import BudgetExceededError
from litellm.llms.bedrock.base_aws_llm import AwsAuthError
from litellm.llms.bedrock.web_identity_session_policy import S3_VECTORS_MEMORY_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.llms.s3_vectors.vector_stores.transformation import split_s3_vectors_store_id
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.semantic_text_index import Vector, router_embedder
from litellm.rag.ingestion.s3_vectors_ingestion import S3VectorsRAGIngestion


async def embed(text: str, auth: UserAPIKeyAuth) -> Vector:
    from litellm.proxy import proxy_server

    model: Final = litellm.memory_embedding_model
    router: Final = proxy_server.llm_router
    if not model or not text or router is None:
        return ()
    try:
        encode: Final = router_embedder(router, model, auth, proxy_server.proxy_logging_obj)
        (vector,) = await asyncio.wait_for(encode((text,)), timeout=5)
        length: Final = math.hypot(*vector)
        return tuple(v / length for v in vector) if length and math.isfinite(length) else ()
    except (TimeoutError, HTTPException, OpenAIError, BudgetExceededError, ValueError, OSError, httpx.HTTPError):
        verbose_proxy_logger.warning("Memory embedding unavailable. Using keyword search.")
        return ()


def pg_vector(vector: Vector) -> str:
    return "{" + ",".join(map(str, vector)) + "}"


def space_tag(scope: str, scope_id: str) -> str:
    return hashlib.sha256(json.dumps((scope, scope_id, litellm.memory_embedding_model)).encode()).hexdigest()


class _Hit(BaseModel, frozen=True):
    key: str
    distance: float


class _Matches(BaseModel, frozen=True):
    vectors: tuple[_Hit, ...] = ()


class MemoryVectors(S3VectorsRAGIngestion):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = S3_VECTORS_MEMORY_SESSION_POLICY


async def s3(
    operation: Literal["PutVectors", "QueryVectors", "DeleteVectors"],
    payload: Mapping[str, object],
    *,
    client: type[MemoryVectors] = MemoryVectors,
) -> _Matches | None:
    index: Final = litellm.memory_s3_vector_index
    if not index:
        return None
    try:
        bucket, name = split_s3_vectors_store_id(index, None)
        store: Final = client(
            {"vector_store": {"custom_llm_provider": "s3_vectors", "vector_bucket_name": bucket, "index_name": name}}
        )
        result: Final = await asyncio.wait_for(store.vector_request(operation, payload), timeout=5)
        result.raise_for_status()
        return _Matches.model_validate_json(result.content) if operation == "QueryVectors" else _Matches()
    except (TimeoutError, AwsAuthError, BotoCoreError, ClientError, httpx.HTTPError, ImportError, ValueError, OSError):
        verbose_proxy_logger.warning("Memory S3 Vectors operation %s failed.", operation)
        return None
