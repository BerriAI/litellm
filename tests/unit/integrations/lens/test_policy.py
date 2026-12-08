import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Final
from unittest.mock import Mock

import pytest
from pydantic import TypeAdapter

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS, UI_SESSION_TOKEN_TEAM_ID
from litellm.integrations.lens.collection import CollectionMode, CollectionSettings, LensSubject
from litellm.integrations.lens.policy import (
    LENS_LOGGING_POLICY_PARAM,
    CollectionSnapshot,
    CollectionState,
    LensLoggingPolicy,
    admit_gateway_request,
    blocked_lens_owners,
    configured_collection,
    lens_export_allowed,
    lens_logging_enabled,
    lens_logging_metadata_error,
    lens_policy_for_auth,
    lens_policy_for_call,
    managed_collection_active,
)
from litellm.proxy import proxy_server
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, hash_token
from tests.unit.integrations.lens.collection_database import CollectionDatabase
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


def test_nonvirtual_credentials_are_hashed_regardless_of_their_format() -> None:
    opaque: Final = "a" * 64
    auth: Final = UserAPIKeyAuth(api_key=opaque, user_id="owner")
    subject: Final = lens_policy_for_auth(auth).subject
    assert subject is not None and subject.key_id == hash_token(opaque)
    virtual: Final = auth.model_copy(update={"via_virtual_key": True, "token": hash_token(opaque)})
    verified: Final = lens_policy_for_auth(virtual).subject
    assert verified is not None and verified.key_id == virtual.token


def test_dashboard_requests_are_judged_by_the_team_they_are_billed_to() -> None:
    session: Final = UserAPIKeyAuth(user_id="owner", team_id=UI_SESSION_TOKEN_TEAM_ID)
    session.bind_dashboard_session(session.model_copy())
    original: Final = lens_policy_for_auth(session).subject
    assert original is not None and original.billing_team_id is None
    billed: Final = session.model_copy(update={"team_id": "selected-team"})
    billed.bind_dashboard_session(session)
    subject: Final = lens_policy_for_auth(billed).subject
    assert subject is not None and subject.team_id == subject.billing_team_id == "selected-team"


@pytest.mark.parametrize(
    ("mode", "active", "configured"),
    ((None, False, False), ("selected", True, True), ("everyone", True, True), ("paused", True, True)),
)
def test_only_a_saved_mode_moves_a_gateway_off_its_existing_export_path(
    mode: CollectionMode | None,
    active: bool,
    configured: bool,
    collection_database: Callable[..., CollectionDatabase],
) -> None:
    assert not managed_collection_active()
    collection_database(mode)
    assert managed_collection_active() is active
    assert (configured_collection() is not None) is configured


@pytest.mark.asyncio
async def test_settings_that_were_never_read_keep_exports_on_the_checked_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database: Final = CollectionDatabase("paused", {})
    database.available = False
    state: Final = CollectionState(database, lambda: None)
    monkeypatch.setattr(proxy_server.app.state, "lens_collection", state, raising=False)
    await state.refresh()
    assert managed_collection_active() and configured_collection() is None
    assert await lens_export_allowed(LensLoggingPolicy(enabled=True, owner_id="owner")) is None
    database.available = True
    await state.refresh()
    assert configured_collection() == database.settings()
    assert await lens_export_allowed(LensLoggingPolicy(enabled=True, owner_id="owner")) is False


@pytest.mark.asyncio
async def test_a_failed_refresh_keeps_the_last_settings_and_the_trace_exporter_starts_once() -> None:
    database: Final = CollectionDatabase(None, {})
    started: Final[list[str]] = []
    state: Final = CollectionState(database, lambda: started.append("gateway traces"))
    await state.refresh()
    assert started == [] and state.settings == CollectionSettings()
    database.mode = "selected"
    await state.refresh()
    database.available = False
    await state.refresh()
    database.available, database.mode = True, "everyone"
    await state.refresh()
    assert started == ["gateway traces"] and state.settings == CollectionSettings(mode="everyone")


@pytest.mark.asyncio
async def test_the_background_refresh_picks_up_a_mode_saved_by_another_worker() -> None:
    database: Final = CollectionDatabase(None, {})
    refreshed: Final = asyncio.Event()

    async def until_the_next_poll(_seconds: float) -> None:
        if database.mode is None:
            database.mode = "paused"
            return
        refreshed.set()
        await asyncio.Event().wait()

    state: Final = CollectionState(database, lambda: None, sleep=until_the_next_poll)
    await state.refresh()
    state.start()
    await refreshed.wait()
    await state.aclose()
    assert state.settings == CollectionSettings(mode="paused")


@pytest.mark.parametrize("mode", ("selected", "everyone", "paused"))
def test_a_request_records_what_the_gateway_allowed_when_it_started_without_touching_the_database(
    mode: CollectionMode, collection_database: Callable[..., CollectionDatabase]
) -> None:
    database: Final = collection_database(mode)
    database.available = False
    verified: Final = UserAPIKeyAuth(user_id="owner")
    logged: Final = verified.model_copy()
    admit_gateway_request({"metadata": {"user_api_key_auth": logged}}, verified)
    assert verified.lens_admission == logged.lens_admission == CollectionSnapshot(mode == "paused", None)
    assert database.decision_reads == 0


def test_an_unconfigured_gateway_records_nothing_on_the_request(
    collection_database: Callable[..., CollectionDatabase],
) -> None:
    collection_database(None)
    auth: Final = UserAPIKeyAuth(user_id="owner")
    admit_gateway_request({"metadata": {"user_api_key_auth": auth}}, auth)
    assert auth.lens_admission is None


@pytest.mark.asyncio
async def test_an_unconfigured_gateway_decides_uploads_without_a_collection_policy_read(
    monkeypatch: pytest.MonkeyPatch, collection_database: Callable[..., CollectionDatabase]
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.database_url_configured", False)
    database: Final = collection_database(None)
    assert await lens_export_allowed(LensLoggingPolicy(enabled=True, owner_id="owner")) is True
    assert await lens_export_allowed(LensLoggingPolicy(enabled=False, owner_id="owner")) is False
    assert await lens_export_allowed(LensLoggingPolicy(enabled=True, owner_id="owner"), legacy_callback=True) is True
    assert database.decision_reads == 0


@pytest.mark.asyncio
async def test_a_configured_gateway_answers_uploads_from_its_rules_and_retires_the_legacy_callback(
    collection_database: Callable[..., CollectionDatabase],
) -> None:
    database: Final = collection_database("selected", enrolled={"user_setting": True})
    enrolled: Final = LensLoggingPolicy(enabled=False, subject=LensSubject(user_id="enrolled"))
    other: Final = LensLoggingPolicy(enabled=True, subject=LensSubject(user_id="other"))
    assert await lens_export_allowed(enrolled) is True
    assert await lens_export_allowed(other) is False
    assert database.decision_reads == 2
    assert await lens_export_allowed(enrolled, legacy_callback=True) is False
    assert await lens_export_allowed(LensLoggingPolicy(enabled=False)) is False
    started_paused: Final = LensLoggingPolicy(
        enabled=True, subject=LensSubject(user_id="enrolled"), admission=CollectionSnapshot(True, None)
    )
    assert await lens_export_allowed(started_paused) is False
    assert database.decision_reads == 2
    database.available = False
    assert await lens_export_allowed(enrolled) is None


def test_a_stale_read_cannot_return_a_configured_gateway_to_its_unconfigured_path() -> None:
    state: Final = CollectionState(CollectionDatabase(None, {}), lambda: None)
    state.apply(CollectionSettings(mode="paused"))
    state.apply(CollectionSettings())
    assert state.settings == CollectionSettings(mode="paused")
    state.apply(CollectionSettings(mode="everyone"))
    assert state.settings == CollectionSettings(mode="everyone")


@pytest.mark.parametrize(
    ("key_metadata", "team_metadata", "expected"),
    (
        ({"lens_collection_enabled": False}, {"lens_collection_enabled": True}, (False, True)),
        ({"lens_collection_enabled": "off"}, None, (None, None)),
        ({"lens_enabled": False}, {}, (None, None)),
    ),
)
def test_a_request_carries_the_rules_its_key_and_team_had_when_it_was_authenticated(
    key_metadata: dict[str, object], team_metadata: dict[str, object] | None, expected: tuple[bool | None, bool | None]
) -> None:
    subject: Final = lens_policy_for_auth(UserAPIKeyAuth(metadata=key_metadata, team_metadata=team_metadata)).subject
    assert subject is not None and (subject.key_rule, subject.team_rule) == expected
