import asyncio
from types import SimpleNamespace
from typing import Final
from unittest.mock import Mock

import pytest
from pydantic import TypeAdapter

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.integrations.lens.policy import (
    LENS_LOGGING_POLICY_PARAM,
    LensLoggingPolicy,
    admit_gateway_request,
    blocked_lens_owners,
    lens_export_allowed,
    lens_logging_enabled,
    lens_logging_metadata_error,
    lens_policy_for_auth,
    lens_policy_for_call,
    record_lens_admission,
)
from litellm.proxy import proxy_server
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from tests.unit.redis.stores.auth_cache_double import FakeAuthCache, shared_cache


@pytest.mark.parametrize(
    ("key_value", "team_value", "expected"),
    (
        (None, None, True),
        (None, False, False),
        (None, True, True),
        (False, None, False),
        (True, None, True),
        (False, True, False),
        (True, False, True),
    ),
)
def test_key_override_precedes_team_default(key_value: bool | None, team_value: bool | None, expected: bool) -> None:
    auth: Final = UserAPIKeyAuth(metadata={"lens_enabled": key_value}, team_metadata={"lens_enabled": team_value})
    assert lens_logging_enabled(auth) is expected


def test_master_key_is_not_subject_to_policy_on_the_synthetic_admin_user() -> None:
    auth: Final = UserAPIKeyAuth(api_key=LITELLM_PROXY_MASTER_KEY_ALIAS, user_id="synthetic-admin")
    assert lens_policy_for_auth(auth) == LensLoggingPolicy(enabled=True)


@pytest.mark.parametrize("metadata_name", ("metadata", "litellm_metadata"))
def test_caller_labels_cannot_enable_lens_for_a_disabled_authenticated_key(metadata_name: str) -> None:
    auth: Final = UserAPIKeyAuth(metadata={"lens_enabled": False})
    assert (
        lens_policy_for_call(
            {
                "litellm_params": {
                    metadata_name: {
                        "user_api_key_auth": auth,
                        "lens_enabled": True,
                        "user_api_key_metadata": {"lens_enabled": True},
                    }
                },
                "standard_logging_object": {"metadata": {"lens_enabled": True}},
            }
        ).enabled
        is False
    )


@pytest.mark.parametrize("enabled", (False, True))
def test_server_policy_carrier_controls_calls_without_exposing_auth(enabled: bool) -> None:
    assert (
        lens_policy_for_call(
            {"litellm_params": {LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(enabled=enabled)}}
        ).enabled
        is enabled
    )


@pytest.mark.parametrize("enabled", (False, True))
def test_json_cannot_impersonate_a_trusted_server_policy(enabled: bool) -> None:
    assert lens_policy_for_call({"litellm_params": {LENS_LOGGING_POLICY_PARAM: {"enabled": enabled}}}).enabled is True


def test_authenticated_key_policy_precedes_the_effective_policy_carrier() -> None:
    assert (
        lens_policy_for_call(
            {
                "litellm_params": {
                    LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(enabled=True),
                    "metadata": {"user_api_key_auth": UserAPIKeyAuth(metadata={"lens_enabled": False})},
                }
            }
        ).enabled
        is False
    )


@pytest.mark.parametrize(
    "metadata", (None, {}, {"lens_enabled": None}, {"lens_enabled": False}, {"lens_enabled": True})
)
def test_only_boolean_or_inherited_lens_settings_are_accepted(metadata: dict[str, object] | None) -> None:
    assert lens_logging_metadata_error(metadata) is None


@pytest.mark.parametrize("value", ("false", "true", 0, 1, {}, []))
def test_non_boolean_lens_settings_are_rejected_without_coercion(value: object) -> None:
    assert lens_logging_metadata_error({"lens_enabled": value}) == "metadata.lens_enabled must be a boolean or null"


@pytest.mark.asyncio
async def test_export_batch_queries_only_unknown_privacy_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    queries: Final = asyncio.Queue[frozenset[str]]()

    async def query(_sql: str, encoded: str) -> tuple[dict[str, str], ...]:
        owners: Final = frozenset(TypeAdapter(tuple[str, ...]).validate_json(encoded))
        queries.put_nowait(owners)
        return tuple({"user_id": owner} for owner in owners & {"excluded", "opted-out"})

    cache: Final = UserApiKeyCache()
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=query)))
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    known: Final = frozenset(("allowed", "excluded"))
    assert await blocked_lens_owners(known) == {"excluded"}
    cache.set_local(AuthObject.lens_user_privacy("opted-out"), "false", 60)
    mixed: Final = known | {"new", "opted-out"}
    assert await blocked_lens_owners(mixed) == {"excluded", "opted-out"}
    assert await blocked_lens_owners(mixed) == {"excluded", "opted-out"}
    assert (queries.get_nowait(), queries.get_nowait()) == (known, {"new", "opted-out"})
    assert queries.empty()


@pytest.mark.asyncio
async def test_invalidation_during_a_writer_read_cannot_restore_an_old_allow(monkeypatch: pytest.MonkeyPatch) -> None:
    reading: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def read(_sql: str, _owners: str) -> tuple[dict[str, str], ...]:
        if reading.is_set():
            return ({"user_id": "owner"},)
        reading.set()
        await release.wait()
        return ()

    cache: Final = UserApiKeyCache()
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=read)))
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    owners: Final = frozenset(("owner",))
    first: Final = asyncio.create_task(blocked_lens_owners(owners))
    await asyncio.wait_for(reading.wait(), timeout=5)
    await evict_and_broadcast((AuthObject.lens_user_privacy("owner").key,), cache)
    release.set()
    assert await first == owners
    assert await blocked_lens_owners(owners) == owners


@pytest.mark.asyncio
async def test_peer_reuses_shared_allow_and_deny_locally_until_its_configured_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed: Final = AuthObject.lens_user_privacy("allowed").key
    excluded: Final = AuthObject.lens_user_privacy("excluded").key
    clock: Final = Mock(return_value=20.0)
    cache, store = shared_cache(
        FakeAuthCache(redis={allowed: False, excluded: True}, clock=clock), default_in_memory_ttl=5
    )
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace())
    owners: Final = frozenset(("allowed", "excluded"))

    assert await blocked_lens_owners(owners) == {"excluded"}
    store.redis.update({allowed: True, excluded: False})
    clock.return_value = 24.0
    assert await blocked_lens_owners(owners) == {"excluded"}
    assert len(store.commands) == 1
    clock.return_value = 26.0
    assert await blocked_lens_owners(owners) == {"allowed"}
    assert len(store.commands) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline", (0.0, float("inf")), ids=("caller times out", "caller waits"))
@pytest.mark.parametrize("shared", (True, False), ids=("one tenant", "many tenants"))
async def test_admission_sheds_a_burst_and_recovers_when_database_slots_free(
    monkeypatch: pytest.MonkeyPatch, deadline: float, shared: bool
) -> None:
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    finished: Final = asyncio.Event()
    database_reads: Final = Mock()

    async def read(_sql: str, _data: str) -> tuple[dict[str, object], ...]:
        database_reads()
        entered.set()
        if "neighbor" not in _data:
            await release.wait()
        asyncio.get_running_loop().call_soon(finished.set)
        return (
            {
                "idx": 0,
                "mode": "everyone",
                "key_setting": None,
                "user_setting": None,
                "team_setting": None,
                "org_setting": None,
                "excluded": False,
                "opted_out": False,
            },
        )

    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=read)))
    monkeypatch.setattr("litellm.integrations.lens.policy.LENS_ADMISSION_TIMEOUT_SECONDS", deadline)
    owners: Final = tuple(UserAPIKeyAuth(user_id=str(i), team_id="team" if shared else None) for i in range(12))
    tasks: Final = tuple(asyncio.create_task(record_lens_admission(owner)) for owner in owners)
    try:
        await entered.wait()
        if deadline == 0.0:
            await asyncio.gather(*tasks)
        reads_before_retry: Final = database_reads.call_count
        assert 0 < reads_before_retry <= 4
        retry: Final = UserAPIKeyAuth(user_id="retry", team_id="team" if shared else None)
        await record_lens_admission(retry)
        assert retry.lens_admission and retry.lens_admission.lookup_failed
        assert database_reads.call_count == reads_before_retry
        monkeypatch.setattr("litellm.integrations.lens.policy.LENS_ADMISSION_TIMEOUT_SECONDS", float("inf"))
        neighbor: Final = UserAPIKeyAuth(user_id="neighbor", team_id="another-team")
        await record_lens_admission(neighbor)
        assert neighbor.lens_admission and neighbor.lens_admission.enabled is shared
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert any(owner.lens_admission and owner.lens_admission.lookup_failed for owner in owners)
    await finished.wait()
    monkeypatch.setattr("litellm.integrations.lens.policy.LENS_ADMISSION_TIMEOUT_SECONDS", float("inf"))
    next_owner: Final = UserAPIKeyAuth(user_id="next")
    await record_lens_admission(next_owner)
    assert next_owner.lens_admission and next_owner.lens_admission.enabled


@pytest.mark.asyncio
async def test_busy_upload_policy_reads_leave_capacity_for_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    release: Final = asyncio.Event()
    entered: Final = asyncio.Event()
    reads: Final = Mock()
    finished: Final = asyncio.Event()

    async def read(_sql: str, data: str) -> tuple[dict[str, object], ...]:
        reads()
        if "inference" not in data:
            entered.set()
            await release.wait()
            asyncio.get_running_loop().call_soon(finished.set)
        return (
            {
                "idx": 0,
                "mode": "everyone",
                "excluded": False,
                "opted_out": False,
                "key_setting": None,
                "user_setting": None,
                "team_setting": None,
                "org_setting": None,
            },
        )

    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=read)))
    monkeypatch.setattr(proxy_server.app.state, "lens_collection_managed", True, raising=False)
    monkeypatch.setattr("litellm.integrations.lens.policy.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.0)
    uploads: Final = tuple(lens_policy_for_auth(UserAPIKeyAuth(user_id=str(i))) for i in range(12))
    assert not any(await asyncio.gather(*(lens_export_allowed(policy) for policy in uploads)))
    try:
        await entered.wait()
        busy: Final = reads.call_count
        assert 0 < busy <= 4
        assert not await lens_export_allowed(uploads[0])
        assert reads.call_count == busy
        inference: Final = UserAPIKeyAuth(user_id="inference")
        await record_lens_admission(inference)
        assert inference.lens_admission and inference.lens_admission.enabled
    finally:
        release.set()
    monkeypatch.setattr("litellm.integrations.lens.policy.PROXY_DB_LOOKUP_DEADLINE_SECONDS", float("inf"))
    await finished.wait()
    assert await lens_export_allowed(uploads[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("has_carrier", (False, True), ids=("passthrough", "standard"))
async def test_verified_auth_and_its_logging_copy_share_each_requests_decision(
    monkeypatch: pytest.MonkeyPatch, has_carrier: bool
) -> None:
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    auth: Final = UserAPIKeyAuth(user_id="owner")
    carrier: Final = LiteLLMProxyRequestSetup.auth_for_request_metadata(auth)
    data: Final = {"metadata": {"user_api_key_auth": carrier}} if has_carrier else {}
    row: Final = {
        "idx": 0,
        "mode": "everyone",
        "key_setting": None,
        "user_setting": None,
        "team_setting": None,
        "org_setting": None,
        "excluded": False,
    }
    results: Final = iter(((dict(row, opted_out=False),), (dict(row, opted_out=True),)))

    async def read(_query: str, _subjects: str) -> object:
        return next(results)

    monkeypatch.setattr(proxy_server.app.state, "lens_collection_managed", True, raising=False)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=read)))
    for allowed in (True, False):
        await admit_gateway_request(data, auth)
        assert auth.lens_admission and auth.lens_admission.enabled is allowed
        if has_carrier:
            assert carrier.lens_admission == auth.lens_admission
