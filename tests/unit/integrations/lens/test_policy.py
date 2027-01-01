import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Final
from unittest.mock import Mock

import pytest
from pydantic import TypeAdapter

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.integrations.lens.collection import CollectionSettings, CollectionState
from litellm.integrations.lens.policy import (
    LENS_LOGGING_POLICY_PARAM,
    LensLoggingPolicy,
    blocked_lens_owners,
    lens_logging_enabled,
    lens_logging_metadata_error,
    lens_policy_for_auth,
    lens_policy_for_call,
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


@pytest.mark.parametrize(("key_metadata", "expected"), (({}, True), ({"lens_enabled": False}, False)))
def test_a_gateway_with_no_saved_default_keeps_each_keys_own_switch(
    key_metadata: dict[str, object], expected: bool, lens_collection: Callable[..., CollectionState]
) -> None:
    lens_collection(CollectionSettings(message_content=True, rules={"user:user-1": False}))
    policy: Final = lens_policy_for_auth(UserAPIKeyAuth(api_key="hashed-key", user_id="user-1", metadata=key_metadata))
    assert (policy.enabled, policy.message_content) == (expected, None)


def test_nothing_is_collected_until_a_worker_has_read_the_saved_settings(
    lens_collection: Callable[..., CollectionState],
) -> None:
    lens_collection(read=False)
    assert not lens_policy_for_auth(UserAPIKeyAuth(api_key="hashed-key")).enabled


@pytest.mark.parametrize(
    ("settings", "caller", "expected"),
    (
        (CollectionSettings(mode="everyone"), UserAPIKeyAuth(api_key="hashed-key"), (True, False)),
        (
            CollectionSettings(mode="everyone", message_content=True),
            UserAPIKeyAuth(api_key="hashed-key", metadata={"lens_enabled": False}),
            (False, True),
        ),
        (
            CollectionSettings(mode="selected"),
            UserAPIKeyAuth(api_key="hashed-key", team_id="team-1", team_metadata={"lens_enabled": True}),
            (True, False),
        ),
        (
            CollectionSettings(mode="selected"),
            UserAPIKeyAuth(api_key="hashed-key", team_id="team-2"),
            (False, False),
        ),
        (
            CollectionSettings(mode="selected", rules={"organization:org-1": True, "user:user-1": False}),
            UserAPIKeyAuth(api_key="hashed-key", org_id="org-1", user_id="user-1"),
            (False, False),
        ),
        (
            CollectionSettings(mode="selected", rules={"user:user-1": False}),
            UserAPIKeyAuth(api_key="hashed-key", user_id="user-1", metadata={"lens_enabled": True}),
            (True, False),
        ),
        (
            CollectionSettings(mode="paused"),
            UserAPIKeyAuth(api_key="hashed-key", metadata={"lens_enabled": True}),
            (False, False),
        ),
    ),
    ids=(
        "everyone",
        "key-switched-off",
        "team-switched-on",
        "team-without-a-switch",
        "user-rule-beats-organization-rule",
        "key-switch-beats-user-rule",
        "paused",
    ),
)
def test_a_saved_default_decides_collection_and_message_capture_for_each_caller(
    settings: CollectionSettings,
    caller: UserAPIKeyAuth,
    expected: tuple[bool, bool],
    lens_collection: Callable[..., CollectionState],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    lens_collection(settings)
    policy: Final = lens_policy_for_call({"litellm_params": {"metadata": {"user_api_key_auth": caller}}})
    assert (policy.enabled, policy.message_content) == expected


@pytest.mark.parametrize(
    ("settings", "expected"),
    (
        (CollectionSettings(), (True, None)),
        (CollectionSettings(mode="everyone", message_content=True), (True, True)),
        (CollectionSettings(mode="everyone"), (True, False)),
        (CollectionSettings(mode="selected", message_content=True), (False, True)),
        (CollectionSettings(mode="paused"), (False, False)),
        (None, (False, None)),
    ),
    ids=("no-saved-default", "everyone-with-capture", "everyone", "selected", "paused", "settings-not-read-yet"),
)
def test_a_call_with_no_authenticated_key_follows_the_gateway_default_once_one_is_saved(
    settings: CollectionSettings | None,
    expected: tuple[bool, bool | None],
    lens_collection: Callable[..., CollectionState],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    lens_collection(settings, read=settings is not None)
    policy: Final = lens_policy_for_call({"litellm_params": {"metadata": {}}})
    assert (policy.enabled, policy.message_content) == expected
