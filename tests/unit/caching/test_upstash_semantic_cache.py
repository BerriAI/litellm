import math
import struct
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.caching.upstash_semantic_cache import UpstashSemanticCache
from upstash_redis.vector import VectorQueryResult

PROMPT = [{"role": "user", "content": "What is the capital of France?"}]


class _FakeUpstash:
    """In-memory stand-in for the Upstash Redis vector index and string commands."""

    def __init__(self):
        self.indexes = {}
        self.values = {}
        self.ttls = {}

    def create_index(self, name, dimension, metric, exists_ok):
        assert metric == "COSINE" and exists_ok
        self.indexes.setdefault(name, {})

    def add(self, name, id, vector):
        self.indexes[name][id] = struct.unpack(f"<{len(vector) // 4}f", vector)

    def query(self, name, vector, top_k):
        if name not in self.indexes:
            raise RuntimeError(f"ERR Index {name} is not found")
        query = struct.unpack(f"<{len(vector) // 4}f", vector)
        # Measured against a live Upstash Redis COSINE index on 2026-11-30: orthogonal vectors
        # score 0.5 and opposite vectors 0.0, i.e. score = (1 + cosine) / 2.
        # https://upstash.com/docs/redis/commands/vector/vector-query only promises a 0..1 range.
        matches = sorted(
            (
                VectorQueryResult(id=id, score=(1 + _cosine(query, stored)) / 2)
                for id, stored in self.indexes[name].items()
            ),
            key=lambda match: match.score,
            reverse=True,
        )
        return matches[:top_k]

    def set(self, key, value, ex=None):
        self.values[key] = value
        if ex is not None:
            self.ttls[key] = ex

    def expire(self, key, seconds, nx=False, gt=False):
        # Redis treats a key without a TTL as an infinite one, so GT never sets a first TTL
        if (nx and key in self.ttls) or (gt and (key not in self.ttls or seconds <= self.ttls[key])):
            return
        self.ttls[key] = seconds

    def sync_client(self):
        client = MagicMock()
        client.vector.index.side_effect = lambda name: MagicMock(
            query=lambda vector, top_k: self.query(name, vector, top_k),
            delete=lambda id: self.indexes[name].pop(id),
        )
        client.get.side_effect = self.values.get
        client.pipeline.side_effect = self._pipeline
        return client

    def async_client(self):
        client = MagicMock()
        client.vector.index.side_effect = lambda name: MagicMock(
            query=AsyncMock(side_effect=lambda vector, top_k: self.query(name, vector, top_k)),
            delete=AsyncMock(side_effect=lambda id: self.indexes[name].pop(id)),
        )
        client.get = AsyncMock(side_effect=self.values.get)
        client.pipeline.side_effect = lambda: self._pipeline(exec_mock=AsyncMock)
        return client

    def _pipeline(self, exec_mock=MagicMock):
        queued = []
        pipeline = MagicMock()
        pipeline.vector.create_index.side_effect = lambda **kwargs: queued.append(lambda: self.create_index(**kwargs))
        pipeline.vector.index.side_effect = lambda name: MagicMock(
            add=lambda id, vector: queued.append(lambda: self.add(name, id, vector))
        )
        pipeline.set.side_effect = lambda key, value, ex=None: queued.append(lambda: self.set(key, value, ex))
        pipeline.expire.side_effect = lambda key, seconds, **flags: queued.append(
            lambda: self.expire(key, seconds, **flags)
        )
        pipeline.exec = exec_mock(side_effect=lambda: [command() for command in queued])
        return pipeline


def _cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    return dot / (math.hypot(*left) * math.hypot(*right))


def _make_cache(fake, embeddings, similarity_threshold=0.8):
    cache = UpstashSemanticCache(
        similarity_threshold=similarity_threshold,
        index_name="test_index",
        sync_client=fake.sync_client(),
        async_client=fake.async_client(),
    )
    cache._get_embedding = MagicMock(side_effect=lambda prompt, metadata=None: embeddings[prompt])
    cache._get_async_embedding = AsyncMock(side_effect=lambda prompt, metadata=None: embeddings[prompt])
    return cache


def _messages(content):
    return [{"role": "user", "content": content}]


EMBEDDINGS = {
    "What is the capital of France?": [1.0, 0.0],
    "Tell me the capital city of France": [0.96, 0.28],
    "Who painted the Mona Lisa?": [0.6, 0.8],
}


def test_similar_prompt_in_same_scope_is_a_hit():
    cache = _make_cache(_FakeUpstash(), EMBEDDINGS)
    cache.set_cache("scope", {"content": "Paris"}, messages=_messages("What is the capital of France?"))

    metadata = {}
    result = cache.get_cache("scope", messages=_messages("Tell me the capital city of France"), metadata=metadata)

    assert result == {"content": "Paris"}
    assert metadata["semantic-similarity"] == pytest.approx(0.96, abs=1e-6)


def test_threshold_is_compared_against_cosine_similarity_not_the_raw_score():
    cache = _make_cache(_FakeUpstash(), EMBEDDINGS, similarity_threshold=0.7)
    cache.set_cache("scope", {"content": "Paris"}, messages=_messages("What is the capital of France?"))

    metadata = {}
    result = cache.get_cache("scope", messages=_messages("Who painted the Mona Lisa?"), metadata=metadata)

    assert result is None
    assert metadata["semantic-similarity"] == pytest.approx(0.6, abs=1e-6)


def test_request_similarity_threshold_overrides_the_configured_one():
    from litellm.constants import SEMANTIC_CACHE_POLICY_KEY
    from litellm.types.semantic_cache import SemanticCacheParams, SemanticCachePolicy

    cache = _make_cache(_FakeUpstash(), EMBEDDINGS, similarity_threshold=0.8)
    cache.set_cache("scope", {"content": "Paris"}, messages=_messages("What is the capital of France?"))

    result = cache.get_cache(
        "scope",
        messages=_messages("Tell me the capital city of France"),
        cache={
            SEMANTIC_CACHE_POLICY_KEY: SemanticCachePolicy(
                scope="key", params=SemanticCacheParams(similarity_threshold=0.99)
            )
        },
    )

    assert result is None


def test_entries_never_cross_cache_key_scopes():
    cache = _make_cache(_FakeUpstash(), EMBEDDINGS)
    cache.set_cache("team-a", {"content": "Paris"}, messages=PROMPT)
    cache.set_cache("team-b", {"content": "Paris, for team b"}, messages=PROMPT)

    assert cache.get_cache("team-a", messages=PROMPT) == {"content": "Paris"}
    assert cache.get_cache("team-b", messages=PROMPT) == {"content": "Paris, for team b"}
    assert cache.get_cache("team-c", messages=PROMPT) is None


def test_nan_similarity_is_a_miss():
    cache = _make_cache(_FakeUpstash(), EMBEDDINGS)

    similarity, match_id = cache._best_match([VectorQueryResult(id="nan", score=math.nan)], None)

    assert math.isnan(similarity)
    assert match_id is None


def test_lookup_before_any_write_is_a_miss():
    cache = _make_cache(_FakeUpstash(), EMBEDDINGS)

    metadata = {}
    assert cache.get_cache("scope", messages=PROMPT, metadata=metadata) is None
    assert metadata["semantic-similarity"] == 0.0


def test_ttl_expires_the_response_and_the_scope_index():
    fake = _FakeUpstash()
    cache = _make_cache(fake, EMBEDDINGS)
    cache.set_cache("scope", {"content": "Paris"}, messages=PROMPT, ttl=60)

    scope_index = cache._scope_index("scope")
    assert fake.ttls == {scope_index: 60, f"{scope_index}:{cache._prompt_id(PROMPT[0]['content'])}": 60}


def test_write_without_ttl_expires_after_the_default_ttl():
    fake = _FakeUpstash()
    cache = _make_cache(fake, EMBEDDINGS)
    cache.set_cache("scope", {"content": "Paris"}, messages=PROMPT)

    scope_index = cache._scope_index("scope")
    assert fake.ttls == {
        scope_index: UpstashSemanticCache.DEFAULT_UPSTASH_TTL,
        f"{scope_index}:{cache._prompt_id(PROMPT[0]['content'])}": UpstashSemanticCache.DEFAULT_UPSTASH_TTL,
    }


def test_scope_index_outlives_every_entry_written_to_it():
    fake = _FakeUpstash()
    cache = _make_cache(fake, EMBEDDINGS)
    cache.set_cache("scope", {"content": "Paris"}, messages=_messages("What is the capital of France?"), ttl=600)
    cache.set_cache("scope", {"content": "Paris"}, messages=_messages("Tell me the capital city of France"), ttl=60)

    assert fake.ttls[cache._scope_index("scope")] == 600

    cache.set_cache("scope", {"content": "Leonardo"}, messages=_messages("Who painted the Mona Lisa?"))

    assert fake.ttls[cache._scope_index("scope")] == UpstashSemanticCache.DEFAULT_UPSTASH_TTL


def test_expired_response_is_a_miss_and_lets_a_live_neighbor_match_next_time():
    fake = _FakeUpstash()
    cache = _make_cache(fake, EMBEDDINGS)
    cache.set_cache("scope", {"content": "Paris"}, messages=_messages("What is the capital of France?"))
    cache.set_cache("scope", {"content": "Paris, France"}, messages=_messages("Tell me the capital city of France"))
    fake.values.pop(f"{cache._scope_index('scope')}:{cache._prompt_id('What is the capital of France?')}")

    assert cache.get_cache("scope", messages=_messages("What is the capital of France?")) is None
    assert cache.get_cache("scope", messages=_messages("What is the capital of France?")) == {
        "content": "Paris, France"
    }


def test_rewriting_the_same_prompt_replaces_its_entry():
    fake = _FakeUpstash()
    cache = _make_cache(fake, EMBEDDINGS)
    cache.set_cache("scope", {"content": "Paris"}, messages=PROMPT)
    cache.set_cache("scope", {"content": "Paris, France"}, messages=PROMPT)

    assert len(fake.indexes[cache._scope_index("scope")]) == 1
    assert cache.get_cache("scope", messages=PROMPT) == {"content": "Paris, France"}


@pytest.mark.asyncio
async def test_async_similar_prompt_in_same_scope_is_a_hit():
    cache = _make_cache(_FakeUpstash(), EMBEDDINGS)
    await cache.async_set_cache("scope", {"content": "Paris"}, messages=_messages("What is the capital of France?"))

    assert await cache.async_get_cache("scope", messages=_messages("Tell me the capital city of France")) == {
        "content": "Paris"
    }
    assert await cache.async_get_cache("other", messages=_messages("Tell me the capital city of France")) is None
    assert await cache.async_get_cache("scope", messages=_messages("Who painted the Mona Lisa?")) is None


def test_init_requires_similarity_threshold():
    with pytest.raises(ValueError, match="similarity_threshold must be provided"):
        UpstashSemanticCache(sync_client=MagicMock(), async_client=MagicMock())


def test_cache_dispatches_upstash_semantic_type(monkeypatch):
    from litellm.caching.caching import Cache
    from litellm.types.caching import LiteLLMCacheType

    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "https://example.upstash.io")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "token")
    cache = Cache(
        type=LiteLLMCacheType.UPSTASH_SEMANTIC,
        similarity_threshold=0.8,
        redis_semantic_cache_index_name="custom_index",
    )

    assert isinstance(cache.cache, UpstashSemanticCache)
    assert cache.cache.index_name == "custom_index"
    assert cache.is_semantic_cache()
