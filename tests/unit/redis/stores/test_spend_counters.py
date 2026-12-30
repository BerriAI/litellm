import asyncio
import json
from collections.abc import Sequence
from typing import Final

import pytest

from litellm._internal_context import current_service_target
from litellm.caching.redis_batch import Batch, request_redis_batch_scope
from litellm.caching.redis_cache import RedisCache
from litellm.redis.store_settings import RedisStoreSettings
from litellm.redis.stores.connection import RedisStores, connect
from litellm.redis.stores.spend_counters import (
    SPEND_COUNTERS_TARGET,
    SpendCounterStore,
    committed_counter,
    end_user_counter,
    is_unavailable,
    key_counter,
    key_window_counter,
    model_access_group_counter,
    org_counter,
    project_counter,
    shadow_eval_counter,
    tag_counter,
    team_counter,
    team_member_counter,
    team_window_counter,
    user_counter,
)
from litellm.rust_bridge._rust import RedisClient, RedisStoreError, SpendCounters, SpendRead
from tests.unit.caching.redis_batch_double import FakeNatives, fake_send

from .spend_counters_double import FakeSpendCounters

_KEYS: Final = (
    (
        key_counter("88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b"),
        "spend:key:88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b",
    ),
    (key_window_counter("88dc28d0", "30d"), "spend:key:88dc28d0:window:30d"),
    (team_counter("team-a"), "spend:team:team-a"),
    (team_window_counter("team-a", "1h"), "spend:team:team-a:window:1h"),
    (team_member_counter("user@example.com", "team-a"), "spend:team_member:user@example.com:team-a"),
    (user_counter("user@example.com"), "spend:user:user@example.com"),
    (end_user_counter("customer é 1"), "spend:end_user:customer é 1"),
    (org_counter("org-1"), "spend:org:org-1"),
    (tag_counter("prod:eu"), "spend:tag:prod:eu"),
    (project_counter("proj-1"), "spend:project:proj-1"),
    (model_access_group_counter("gpt-group"), "spend:model_access_group:gpt-group"),
    (shadow_eval_counter("job-7"), "spend:shadow_eval:job-7"),
    ("spend:customer_org:tenant:lifetime", "spend:customer_org:tenant:lifetime"),
    (
        "spend:customer_team:tenant:team:2026-01-01T00:00:00+00:00",
        "spend:customer_team:tenant:team:2026-01-01T00:00:00+00:00",
    ),
    ("spend:customer_member:user@example.com:lifetime", "spend:customer_member:user@example.com:lifetime"),
    (committed_counter(key_counter("88dc28d0")), "spend:committed:key:88dc28d0"),
    (committed_counter(team_counter("team-a")), "spend:committed:team:team-a"),
    (committed_counter(user_counter("user@example.com")), "spend:committed:user:user@example.com"),
    (committed_counter(org_counter("org-1")), "spend:committed:org:org-1"),
    (committed_counter(end_user_counter("customer é 1")), "spend:committed:end_user:customer é 1"),
)


@pytest.mark.parametrize(("built", "key"), _KEYS, ids=[key for _, key in _KEYS])
def test_python_builds_every_key_the_native_store_formats(built: str, key: str) -> None:
    store: Final = SpendCounters(None)

    store.set_local(built, 1.5)

    assert built == key
    assert store.snapshot() == {key: 1.5}


@pytest.mark.parametrize(
    ("team_id", "built", "stored"),
    [
        ("idp:group%1", "spend:team_member:u:idp%3Agroup%251", "spend:team_member:u:idp:group%1"),
        ("a%3Ab", "spend:team_member:u:a%253Ab", "spend:team_member:u:a%3Ab"),
    ],
)
def test_a_team_member_counter_is_stored_under_the_key_older_releases_wrote(
    team_id: str, built: str, stored: str
) -> None:
    """Python passes the escaped key so it parses back to the member, and the store holds the counter under the
    unescaped key, which a pod on an older release reads and writes during a rolling upgrade."""
    store: Final = SpendCounters(None)

    store.set_local(team_member_counter("u", team_id), 1.5)

    assert team_member_counter("u", team_id) == built
    assert store.snapshot() == {stored: 1.5}
    assert store.get_local(built) == 1.5


def test_members_whose_unescaped_keys_would_match_keep_separate_counters() -> None:
    """A colon in the user id would make the unescaped key match another member's, so that member is stored with
    both ids escaped."""
    store: Final = SpendCounters(None)

    store.set_local(team_member_counter("u", "a:b"), 1.5)
    store.set_local(team_member_counter("u:a", "b"), 2.5)

    assert store.snapshot() == {"spend:team_member:u:a:b": 1.5, "spend:team_member:u%3Aa:b": 2.5}
    assert store.get_local(team_member_counter("u", "a:b")) == 1.5
    assert store.get_local(team_member_counter("u:a", "b")) == 2.5


@pytest.mark.parametrize(
    ("spend", "wire"), [(0.0, "0.0"), (12, "12"), (1e-05, "1e-05"), (0.30000000000000004, "0.30000000000000004")]
)
def test_a_reset_writes_what_redis_cache_set_cache_writes(spend: float, wire: str) -> None:
    assert json.dumps(spend) == wire


@pytest.mark.parametrize(("spend", "wire"), [(2.5, "2.5"), (100, "100"), (1e-05, "1e-05")])
def test_a_repair_writes_what_redis_cache_set_max_writes(spend: float, wire: str) -> None:
    assert str(spend) == wire


@pytest.mark.parametrize(("wire", "spend"), [("7.25", 7.25), ("3", 3), ("0.0", 0.0), ("1e-05", 1e-05)])
def test_a_read_decodes_what_redis_cache_decodes(wire: str, spend: float) -> None:
    decoded: Final = RedisCache._get_cache_logic(  # pyright: ignore[reportPrivateUsage]  # main's codec is the contract
        RedisCache.__new__(RedisCache), wire.encode()
    )

    assert decoded == spend
    assert type(decoded) is type(spend)


@pytest.mark.parametrize(
    "key",
    [
        "spend_db_floor:spend:key:k",
        "virtual_key_spend:k:gpt:1d",
        "spend:unknown:k",
        "spend:committed:key:k:window:1d",
        "spend:committed:tag:prod",
        "spend:committed:committed:key:k",
    ],
)
def test_the_native_store_refuses_keys_outside_the_spend_counter_keyspace(key: str) -> None:
    with pytest.raises(ValueError, match="a spend counter is a spend:\* key"):
        SpendCounters(None).get_local(key)


@pytest.mark.asyncio
async def test_without_redis_the_native_store_counts_and_answers_from_memory() -> None:
    store: Final = SpendCounterStore(connect(None).spend_counters())

    first: Final = await store.increment("spend:key:k", 2)
    second: Final = await store.increment_many((("spend:key:k", 0.5), ("spend:team:t", 1.0)))
    seeded: Final = await store.seed("spend:org:o", 4.0, increment_if_lost=False)
    repaired: Final = await store.set_max("spend:key:k", 9.0)

    assert (first, second, seeded, repaired) == (2, (2.5, 1.0), 4.0, None)
    assert await store.read("spend:key:k") == (9.0, False)
    assert await store.read_many(("spend:key:k",), batch=Batch.NONE) is None
    assert not store.has_redis
    assert not store.increment_many_post_call((("spend:key:k", 1.0),))


@pytest.mark.parametrize(
    "kind, dropped",
    [("timeout", True), ("breaker_open", True), ("transport", False), ("rejected", False), ("memory", False)],
)
def test_only_a_timeout_or_an_open_breaker_lets_a_post_call_increment_drop(kind: str, dropped: bool) -> None:
    assert is_unavailable(RedisStoreError(kind, "message")) is dropped
    assert not is_unavailable(TimeoutError(kind))


def _connection(host: str, *, ttl: int) -> RedisStores:
    client: Final = RedisClient.connect(
        RedisStoreSettings(redis_kwargs={"host": host, "port": 1}, namespace=None, default_ttl=ttl, breaker=None)
    )
    assert client is not None
    return RedisStores(client)


def test_redis_attaches_once_keeping_memory_and_its_ttl_is_the_lease_the_store_reports() -> None:
    store: Final = SpendCounterStore(connect(None).spend_counters())
    store.set_local(team_counter("team-a"), 4.5)

    store.attach_redis(connect(None))
    assert not store.has_redis
    store.attach_redis(_connection("127.0.0.1", ttl=30))
    store.attach_redis(_connection("127.0.0.2", ttl=90))

    assert store.has_redis
    assert store.redis_ttl == 30
    assert store.get_local(team_counter("team-a")) == 4.5


@pytest.mark.asyncio
async def test_lease_renewals_resets_and_twin_reads_run_under_the_spend_counters_target() -> None:
    """Traces and service metrics group these Redis calls by the target they run under."""
    targets: Final[list[str | None]] = []

    class Recording(FakeSpendCounters):
        def refresh_ttl(self, counter: str) -> asyncio.Future[bool]:
            targets.append(current_service_target())
            return super().refresh_ttl(counter)

        def delete_after_reset(self, resets: Sequence[tuple[str, float | None]]) -> asyncio.Future[None]:
            targets.append(current_service_target())
            return super().delete_after_reset(resets)

        def committed_spend(self, counter: str) -> asyncio.Future[float | None]:
            targets.append(current_service_target())
            return super().committed_spend(counter)

    store: Final = Recording(redis={}).store()

    await store.refresh_ttl("spend:key:k")
    await store.delete_after_reset((("spend:key:k", 0.0),))
    await store.committed_spend("spend:key:k")

    assert targets == [SPEND_COUNTERS_TARGET, SPEND_COUNTERS_TARGET, SPEND_COUNTERS_TARGET]


@pytest.mark.asyncio
async def test_post_call_increments_go_on_the_requests_native_post_call_batch_under_the_spend_counters_target() -> None:
    natives: Final = FakeNatives()
    targets: Final[list[str | None]] = []

    class Recording(FakeSpendCounters):
        def increment_many_post_call(self, request: object, increments: object) -> bool:
            targets.append(current_service_target())
            return super().increment_many_post_call(request, increments)  # pyright: ignore[reportArgumentType]  # recorded as given

    spend: Final = Recording()
    store: Final = spend.store()

    outside: Final = store.increment_many_post_call((("spend:key:k", 1.0),))
    with request_redis_batch_scope(native_factory=natives, native_send_factory=fake_send):  # pyright: ignore[reportArgumentType]  # test double
        inside: Final = store.increment_many_post_call((("spend:key:k", 1.0),))
        empty: Final = store.increment_many_post_call(())

    assert (outside, inside, empty) == (False, True, False)
    assert spend.post_call == [(natives.built[0], (("spend:key:k", 1.0),))]
    assert targets == [SPEND_COUNTERS_TARGET]


@pytest.mark.asyncio
async def test_an_unreachable_redis_fails_writes_as_transport_and_serves_reads_from_memory() -> None:
    store: Final = SpendCounters(
        RedisClient.connect(
            RedisStoreSettings(
                redis_kwargs={"host": "127.0.0.1", "port": 1, "socket_timeout": 0.2},
                namespace=None,
                default_ttl=60,
                breaker=None,
            )
        )
    )
    store.set_local("spend:key:k", 4.0)

    with pytest.raises(RedisStoreError) as failure:
        await store.increment("spend:key:k", 1.0)

    assert failure.value.args[0] == "transport"
    assert not is_unavailable(failure.value)
    assert await store.read("spend:key:k") == SpendRead(None, from_redis=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    (
        "spend:app_group:group:lifetime",
        "spend:app_group_customer_org:group:org:lifetime",
        "spend:app_group:group:window:1mo@2026-11-01T00:00:00+00:00",
        "spend:app_group_customer_org:group%3Aorg:window:1mo@2026-11-01T00:00:00+00:00",
    ),
)
async def test_group_counters_accumulate_and_reseed_through_the_rust_store(key: str) -> None:
    store: Final = SpendCounterStore(connect(None).spend_counters())
    assert await store.seed(key, 2, increment_if_lost=False) == 2
    assert await store.increment(key, 0.5) == 2.5
    assert await store.read(key) == (2.5, False)
    assert store.snapshot() == {key: 2.5}
