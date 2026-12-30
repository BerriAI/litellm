"""Embedding-similarity ranking over short texts with a per-model vector cache, shared by agent search and MCP tool search."""

from __future__ import annotations

import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, islice, repeat
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypeAlias

from fastapi import HTTPException
from openai import OpenAIError
from pydantic import ConfigDict, TypeAdapter

from litellm.constants import ROUTING_REQUEST_TAGS_METADATA_KEY
from litellm.exceptions import BudgetExceededError, ContextWindowExceededError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.redact_messages import MESSAGE_REDACTION_ENABLE_HEADERS
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.host.facts import EndUserParams
    from litellm.proxy.utils import ProxyLogging
    from litellm.router import Router

Vector: TypeAlias = tuple[float, ...]

DEFAULT_MAX_CACHED_VECTORS: Final = 5000
"""Ceiling on how many (embedding model, text) vectors one index keeps; the least recently searched are evicted first."""
DEFAULT_TOO_LONG_TTL_SECONDS: Final = 3600.0


class Embedder(Protocol):
    def __call__(self, texts: Sequence[str]) -> Awaitable[Sequence[Vector]]: ...


@dataclass(frozen=True, slots=True)
class EmbeddingFailed:
    reason: str


@dataclass(frozen=True, slots=True)
class _InputTooLong:
    reason: str


@dataclass(frozen=True, slots=True)
class _TextVectors:
    vectors: Mapping[str, Vector]
    too_long: frozenset[str]
    failure: EmbeddingFailed | None = None


class _EmbeddingItem(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    embedding: tuple[float, ...]


class _EmbeddingData(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    data: tuple[_EmbeddingItem, ...]


class _EmbeddingRequest(LiteLLMBaseModel):
    """The /embeddings-shaped request as the pre-call hooks (rate limits, budgets, guardrails) hand it back."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    model: str
    input: tuple[str, ...]
    metadata: dict[str, object]  # mutable-ok: the router mutates the metadata dict it is handed


def cosine_similarity(left: Vector, right: Vector) -> float:
    dot: Final = sum(a * b for a, b in zip(left, right, strict=True))
    norms: Final = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norms if norms else 0.0


class _ModelBudgets(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    model_max_budget: Mapping[str, object] | None = None
    team_model_max_budget: Mapping[str, object] | None = None
    user_model_max_budget: Mapping[str, object] | None = None
    team_member_model_max_budget: Mapping[str, object] | None = None
    end_user_model_max_budget: Mapping[str, object] | None = None


def _model_budget_metadata(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, object]:
    budgets: Final = _ModelBudgets.model_validate(user_api_key_dict)
    return {
        "user_api_key_model_max_budget": budgets.model_max_budget,
        "user_api_key_team_model_max_budget": budgets.team_model_max_budget,
        "user_api_key_user_model_max_budget": budgets.user_model_max_budget,
        "user_api_key_team_member_model_max_budget": budgets.team_member_model_max_budget,
        "user_api_key_end_user_model_max_budget": budgets.end_user_model_max_budget,
    }


def embedding_spend_metadata(user_api_key_dict: UserAPIKeyAuth) -> dict[str, object]:  # mutable-ok: router mutates it
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    tags: Final = LiteLLMProxyRequestSetup.get_inherited_tags(user_api_key_dict)
    return {
        **({"tags": list(tags)} if tags else {}),
        **LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict),
        **LiteLLMProxyRequestSetup.get_tenant_logging_metadata(user_api_key_dict),
        **_model_budget_metadata(user_api_key_dict),
        "user_api_key": LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
    }


def redaction_opt_in_metadata(request_headers: Mapping[str, str]) -> Mapping[str, object]:
    """Only the enable headers pass, as on every MCP path, so a client cannot turn off redaction an admin configured."""
    headers: Final = {
        name.lower(): value
        for name, value in request_headers.items()
        if name.lower() in MESSAGE_REDACTION_ENABLE_HEADERS
    }
    return {"headers": headers} if headers else {}


_TAGS: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


def _is_constraint(tag: object, tag_routing_prefix: str) -> bool:
    return isinstance(tag, str) and tag.removeprefix(tag_routing_prefix).startswith(("&", "!"))


_NO_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})


def _deployment_tags(deployments: Sequence[Mapping[str, object]]) -> frozenset[str]:
    params: Final = (as_str_mapping(deployment.get("litellm_params")) or _NO_PARAMS for deployment in deployments)
    tags: Final = chain.from_iterable(_TAGS.validate_python(param.get("tags") or ()) for param in params)
    return frozenset(tag for tag in tags if isinstance(tag, str))


def _fallback_targets(targets: object) -> tuple[object, ...]:
    """A fallback entry's targets, which the router accepts as one group name or as a list of them."""
    return _TAGS.validate_python(targets) if isinstance(targets, (list, tuple)) else (targets,)


def _configured_fallbacks(router: Router) -> list[dict[str, list[str]]]:  # mutable-ok: fallback_chain's input shape
    """The router's `fallbacks` setting with every target reduced to the group it names."""
    from litellm.router_api import fallback_target_name

    configured: Final = router.settings().as_dict().get("fallbacks")
    entries: Final = (as_str_mapping(entry) for entry in _fallback_targets(configured or ()))
    return [
        {
            group: [name for name in map(fallback_target_name, _fallback_targets(targets)) if name is not None]
            for group, targets in entry.items()
        }
        for entry in entries
        if entry
    ]


def _next_groups(
    router: Router,
    fallbacks: list[dict[str, list[str]]],  # mutable-ok: fallback_chain's input shape
    name: str,
) -> frozenset[str]:
    from litellm.router_api import fallback_chain

    alias: Final = router.registry().resolve(name, kind="alias")
    named, generic = fallback_chain(fallbacks, name)
    targets: Final = named or (() if generic is None else fallbacks[generic].get("*", ()))
    return frozenset((*targets, *((alias,) if isinstance(alias, str) else ())))


class _Walk(NamedTuple):
    reached: frozenset[str]
    newest: frozenset[str]


def _reachable_groups(router: Router, model: str) -> frozenset[str]:
    """`model` plus every group reached from it through an alias or a configured fallback, however many hops away."""
    fallbacks: Final = _configured_fallbacks(router)

    def widened(walk: _Walk, _: None) -> _Walk:
        found: Final = frozenset[str]().union(*(_next_groups(router, fallbacks, name) for name in walk.newest))
        return _Walk(walk.reached | found, found - walk.reached)

    start: Final = frozenset({model})
    return next(
        walk.reached for walk in accumulate(repeat(None), widened, initial=_Walk(start, start)) if not walk.newest
    )


def _reachable_deployments(router: Router, model: str, team_id: str | None) -> tuple[Mapping[str, object], ...]:
    """The deployments an embedding call for `model` can reach: its own, its alias target's (which may match only a
    wildcard deployment), and those of every group the router falls back to from them."""
    groups: Final = _reachable_groups(router, model)
    return tuple(chain.from_iterable(router.registry().deployments(group, team_id=team_id) or () for group in groups))


def _routing_tags_after_hooks(
    metadata: Mapping[str, object],
    inherited: tuple[object, ...] | None,
    tag_routing_prefix: str,
    deployment_tags: frozenset[str],
) -> dict[str, object]:  # mutable-ok: router mutates it
    """Spend tags only label the call. The caller's `&tag` and `!tag` policy routes, and so does a tag a pre-call
    hook added when it is a constraint or a deployment the call can reach carries it."""
    tags: Final = metadata.get("tags")
    if inherited is None and not isinstance(tags, list):
        return dict(metadata)
    caller_tags: Final = inherited or ()
    constraints: Final = tuple(tag for tag in caller_tags if _is_constraint(tag, tag_routing_prefix))
    kept: Final = frozenset(tag for tag in caller_tags if isinstance(tag, str))
    added: Final = (
        tuple(
            tag
            for tag in _TAGS.validate_python(tags)
            if isinstance(tag, str)
            and tag not in kept
            and (
                _is_constraint(tag, tag_routing_prefix)
                or (bool(tag_routing_prefix) and tag.startswith(tag_routing_prefix))
                or tag in deployment_tags
            )
        )
        if isinstance(tags, list)
        else ()
    )
    return {**metadata, ROUTING_REQUEST_TAGS_METADATA_KEY: (*constraints, *added), "inherited_tags": constraints}


def router_embedder(
    router: Router,
    embedding_model: str,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    *,
    check_model: Callable[[str], Awaitable[None]] | None = None,
    request_headers: Mapping[str, str] | None = None,
) -> Embedder:
    """Run embedding pre-call hooks and route within the caller's allowed region."""

    async def embed(texts: Sequence[str]) -> Sequence[Vector]:
        if check_model is not None:
            await check_model(embedding_model)
        spend_metadata: Final = embedding_spend_metadata(user_api_key_dict)
        spend_tags: Final = spend_metadata.get("tags")
        key_tags: Final = _TAGS.validate_python(spend_tags) if isinstance(spend_tags, list) else None
        request: Final = {
            "model": embedding_model,
            "input": list(texts),
            "metadata": {
                **spend_metadata,
                **redaction_opt_in_metadata(request_headers or {}),
                **({} if key_tags is None else {"tags": list(key_tags)}),
            },
        }
        processed: Final = _EmbeddingRequest.model_validate(
            await proxy_logging_obj.pre_call_hook(
                user_api_key_dict=user_api_key_dict, data=request, call_type="aembedding"
            )
        )
        if check_model is not None and processed.model != embedding_model:
            await check_model(processed.model)
        region: Final = user_api_key_dict.allowed_model_region
        routing: Final[EndUserParams] = {} if region is None else {"allowed_model_region": region}
        response: Final = await router.aembedding(
            model=processed.model,
            input=list(processed.input),
            metadata=_routing_tags_after_hooks(
                processed.metadata,
                key_tags,
                router.settings().tag_routing_prefix or "",
                _deployment_tags(_reachable_deployments(router, processed.model, user_api_key_dict.team_id)),
            ),
            **routing,
        )
        return tuple(item.embedding for item in _EmbeddingData.model_validate(response.model_dump()).data)

    return embed


_CacheKey: TypeAlias = tuple[str, str]


async def _embed_all(embed: Embedder, texts: Sequence[str]) -> tuple[Vector, ...] | EmbeddingFailed | _InputTooLong:
    try:
        vectors: Final = tuple(await embed(texts))
    except HTTPException:
        raise
    except ContextWindowExceededError as exc:
        return _InputTooLong(reason=f"embedding the search query failed: {exc}")
    except (OpenAIError, ValueError, BudgetExceededError) as exc:
        return EmbeddingFailed(reason=f"embedding the search query failed: {exc}")
    if len(vectors) != len(texts):
        return EmbeddingFailed(reason=f"embedding model returned {len(vectors)} vectors for {len(texts)} inputs")
    return vectors


async def _embed_texts(embed: Embedder, texts: Sequence[str]) -> _TextVectors:
    if not texts:
        return _TextVectors(vectors=MappingProxyType({}), too_long=frozenset())
    embedded: Final = await _embed_all(embed, texts)
    if isinstance(embedded, EmbeddingFailed):
        return _TextVectors(vectors=MappingProxyType({}), too_long=frozenset(), failure=embedded)
    if not isinstance(embedded, _InputTooLong):
        return _TextVectors(vectors=MappingProxyType(dict(zip(texts, embedded, strict=True))), too_long=frozenset())
    if len(texts) == 1:
        return _TextVectors(vectors=MappingProxyType({}), too_long=frozenset({texts[0]}))
    middle: Final = len(texts) // 2
    left: Final = await _embed_texts(embed, texts[:middle])
    if left.failure is not None:
        return left
    right: Final = await _embed_texts(embed, texts[middle:])
    return _TextVectors(
        vectors=MappingProxyType({**left.vectors, **right.vectors}),
        too_long=left.too_long | right.too_long,
        failure=right.failure,
    )


async def _embed_query_with(
    embed: Embedder, query: str, texts: Sequence[str]
) -> tuple[Vector, _TextVectors] | EmbeddingFailed:
    if not texts:
        embedded_query: Final = await _embed_all(embed, (query,))
        if isinstance(embedded_query, EmbeddingFailed):
            return embedded_query
        if isinstance(embedded_query, _InputTooLong):
            return EmbeddingFailed(reason=embedded_query.reason)
        return embedded_query[0], _TextVectors(vectors=MappingProxyType({}), too_long=frozenset())

    embedded: Final = await _embed_all(embed, (query, *texts))
    if isinstance(embedded, EmbeddingFailed):
        return embedded
    if not isinstance(embedded, _InputTooLong):
        return embedded[0], _TextVectors(
            vectors=MappingProxyType(dict(zip(texts, embedded[1:], strict=True))), too_long=frozenset()
        )
    query_embedding: Final = await _embed_all(embed, (query,))
    if isinstance(query_embedding, EmbeddingFailed):
        return query_embedding
    if isinstance(query_embedding, _InputTooLong):
        return EmbeddingFailed(reason=query_embedding.reason)
    vectors: Final = await _embed_texts(embed, texts)
    return query_embedding[0], vectors


@dataclass(frozen=True, slots=True)
class _Embedded:
    query_vector: Vector
    vectors: Mapping[str, Vector]
    too_long: frozenset[str]
    failure: EmbeddingFailed | None


def _same_dimension(query_vector: Vector, vectors: Mapping[str, Vector], texts: Sequence[str]) -> bool:
    return all(len(vectors[text]) == len(query_vector) for text in texts if text in vectors)


async def _embed_query_and_texts(
    embed: Embedder, query: str, texts: Sequence[str], cached: Mapping[str, Vector], too_long: frozenset[str]
) -> _Embedded | EmbeddingFailed:
    pending: Final = (text for text in texts if text not in cached and text not in too_long)
    missing: Final = tuple(dict.fromkeys(pending))
    query_embedding: Final = await _embed_query_with(embed, query, missing)
    if isinstance(query_embedding, EmbeddingFailed):
        return query_embedding
    query_vector, new_text_vectors = query_embedding
    vectors: Final = MappingProxyType(dict(chain(cached.items(), new_text_vectors.vectors.items())))
    embedded: Final = _Embedded(
        query_vector=query_vector,
        vectors=vectors,
        too_long=new_text_vectors.too_long,
        failure=new_text_vectors.failure,
    )
    if embedded.failure is not None:
        return embedded
    if _same_dimension(query_vector, vectors, texts):
        return embedded
    unique: Final = tuple(dict.fromkeys(text for text in texts if text in vectors))
    reembedded: Final = await _embed_query_with(embed, query, unique)
    if isinstance(reembedded, EmbeddingFailed):
        return reembedded
    reembedded_query, reembedded_text_vectors = reembedded
    return _Embedded(
        query_vector=reembedded_query,
        vectors=reembedded_text_vectors.vectors,
        too_long=new_text_vectors.too_long | reembedded_text_vectors.too_long,
        failure=reembedded_text_vectors.failure,
    )


class SemanticTextIndex:
    """Caches one vector per distinct text per embedding model, so repeat searches only embed the query.

    Holds at most ``max_entries`` vectors across all models: once full, the texts no recent search touched go first."""

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_CACHED_VECTORS,
        too_long_ttl_seconds: float = DEFAULT_TOO_LONG_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_entries: Final = max_entries
        self._too_long_ttl_seconds: Final = too_long_ttl_seconds
        self._clock: Final = clock
        self._vectors: Mapping[_CacheKey, Vector] = MappingProxyType({})
        self._too_long: Mapping[_CacheKey, float] = MappingProxyType({})

    def _cached(self, embedding_model: str) -> Mapping[str, Vector]:
        return MappingProxyType(
            {text: vector for (model, text), vector in self._vectors.items() if model == embedding_model}
        )

    def _too_long_for(self, embedding_model: str, now: float) -> frozenset[str]:
        return frozenset(
            text
            for (model, text), seen_at in self._too_long.items()
            if model == embedding_model and now - seen_at < self._too_long_ttl_seconds
        )

    def _merged_too_long(
        self, embedding_model: str, embedded: _Embedded, texts: Sequence[str], now: float
    ) -> Mapping[_CacheKey, float]:
        fresh: Final = MappingProxyType(
            {key: seen_at for key, seen_at in self._too_long.items() if now - seen_at < self._too_long_ttl_seconds}
        )
        newly_too_long: Final = (
            (embedding_model, text)
            for text in texts
            if text in embedded.too_long and (embedding_model, text) not in fresh
        )
        ordered: Final = MappingProxyType({**fresh, **dict.fromkeys(newly_too_long, now)})
        return MappingProxyType(dict(islice(ordered.items(), max(len(ordered) - self._max_entries, 0), None)))

    def _merged(self, embedding_model: str, embedded: _Embedded, texts: Sequence[str]) -> Mapping[_CacheKey, Vector]:
        dimension: Final = len(embedded.query_vector)
        touched: Final = MappingProxyType(
            {(embedding_model, text): embedded.vectors[text] for text in texts if text in embedded.vectors}
        )
        untouched: Final = MappingProxyType(
            {
                key: vector
                for key, vector in chain(
                    self._vectors.items(),
                    (((embedding_model, text), vector) for text, vector in embedded.vectors.items()),
                )
                if key not in touched and (key[0] != embedding_model or len(vector) == dimension)
            }
        )
        ordered: Final = MappingProxyType({**untouched, **touched})
        return MappingProxyType(dict(islice(ordered.items(), max(len(ordered) - self._max_entries, 0), None)))

    async def scores(
        self, query: str, texts: Sequence[str], embed: Embedder, embedding_model: str
    ) -> tuple[float | None, ...] | EmbeddingFailed:
        """Cosine similarity for embeddable entries of `texts`, with None for omitted entries."""
        if not texts:
            return ()
        now: Final = self._clock()
        embedded: Final = await _embed_query_and_texts(
            embed, query, texts, self._cached(embedding_model), self._too_long_for(embedding_model, now)
        )
        if isinstance(embedded, EmbeddingFailed):
            return embedded
        same_dimension: Final = _same_dimension(embedded.query_vector, embedded.vectors, texts)
        if embedded.failure is not None:
            if same_dimension:
                self._vectors = self._merged(embedding_model, embedded, texts)
                self._too_long = self._merged_too_long(embedding_model, embedded, texts, now)
            return embedded.failure
        if not same_dimension:
            return EmbeddingFailed(reason=f"embedding model {embedding_model} returned vectors of mixed dimensions")
        self._vectors = self._merged(embedding_model, embedded, texts)
        self._too_long = self._merged_too_long(embedding_model, embedded, texts, now)
        return tuple(
            cosine_similarity(embedded.query_vector, embedded.vectors[text]) if text in embedded.vectors else None
            for text in texts
        )
