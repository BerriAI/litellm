from collections.abc import Callable
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import litellm
from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.integrations.lens.collection import MAX_RULES, CollectionMode, CollectionSettings, CollectionState
from litellm.integrations.lens.proxy import collection_endpoints
from litellm.proxy._types import LiteLLM_VerificationToken, UpdateKeyRequest
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.key_management_endpoints import (
    prepare_key_update_data,
    raise_on_lens_switch_change,
)
from litellm.proxy.management_helpers.team_metadata_validation import validate_team_metadata_if_configured
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from tests.unit.integrations.lens.collection_store import CollectionStore, StoredKey, StoredTeam

_ADMIN: Final = UserAPIKeyAuth(
    user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin", team_id=UI_SESSION_TOKEN_TEAM_ID
)
_MEMBER: Final = UserAPIKeyAuth(
    user_role=LitellmUserRoles.INTERNAL_USER, user_id="member", team_id=UI_SESSION_TOKEN_TEAM_ID
)
_MEMBERS_VIRTUAL_KEY: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member")


def _client(caller: UserAPIKeyAuth) -> TestClient:
    app: Final = FastAPI()
    app.include_router(collection_endpoints.router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller
    return TestClient(app)


def _gateway(settings: CollectionSettings | None = None) -> CollectionStore:
    return CollectionStore(
        settings,
        keys={
            "key-off": StoredKey("Batch job", user_id="member", lens_enabled=False),
            "key-plain": StoredKey("Notebook", user_id="member", team_id="team-on"),
            "key-other": StoredKey("Someone else", user_id="other"),
        },
        teams={"team-on": StoredTeam("Research", organization_id="org-1", lens_enabled=True)},
        users={"admin": "admin@example.com", "member": "member@example.com", "other": "other@example.com"},
        organizations={"org-1": "Acme"},
    )


def _row(kind: str, entity_id: str, name: str, setting: bool | None, enabled: bool, source: str) -> dict[str, object]:
    return {
        "kind": kind,
        "id": entity_id,
        "name": name,
        "setting": setting,
        "effective": {"enabled": enabled, "source": source},
    }


@pytest.mark.parametrize(
    ("verb", "path", "body"),
    (
        ("get", "", None),
        ("put", "", {"mode": "everyone"}),
        ("put", "/content", {"enabled": True}),
        ("put", "/rules/user/member", {"enabled": True}),
    ),
)
def test_only_a_gateway_administrator_reads_or_changes_the_gateway_settings(
    verb: str, path: str, body: dict[str, object] | None, lens_collection: Callable[..., CollectionState]
) -> None:
    store: Final = _gateway(CollectionSettings(mode="selected"))
    lens_collection(store=store)
    refused: Final = _client(_MEMBER).request(verb, f"/lens/collection{path}", json=body)
    assert (refused.status_code, refused.json()) == (403, {"detail": "Gateway administrator access required."})
    assert store.settings == CollectionSettings(mode="selected")


def test_message_capture_and_rules_wait_until_an_administrator_chooses_a_default(
    lens_collection: Callable[..., CollectionState], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    store: Final = _gateway()
    lens_collection(store=store)
    admin: Final = _client(_ADMIN)
    current: Final = admin.get("/lens/collection")
    capture: Final = admin.put("/lens/collection/content", json={"enabled": True})
    rule: Final = admin.put("/lens/collection/rules/user/member", json={"enabled": False})
    assert current.json() == {"mode": None, "message_content": False, "content_locked": False}
    assert (capture.status_code, capture.json()["detail"]) == (
        409,
        "Choose a gateway default before changing message capture.",
    )
    assert (rule.status_code, rule.json()["detail"]) == (409, "Choose a gateway default before adding rules.")
    assert store.settings == CollectionSettings()


@pytest.mark.parametrize(
    ("callback_settings", "captures"),
    (({}, True), ({"lens": {"message_logging": True}}, True), ({"lens": {"message_logging": False}}, False)),
    ids=("no-callback-settings", "callback-sending-messages", "callback-with-message-logging-off"),
)
def test_the_first_saved_default_includes_prompts_and_responses_unless_the_deployment_turned_them_off(
    callback_settings: dict[str, dict[str, object]],
    captures: bool,
    lens_collection: Callable[..., CollectionState],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    monkeypatch.setattr(litellm, "callback_settings", callback_settings)
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    state: Final = lens_collection(store=_gateway())
    admin: Final = _client(_ADMIN)

    first: Final = admin.put("/lens/collection", json={"mode": "everyone"})
    switched: Final = admin.put("/lens/collection/content", json={"enabled": not captures})
    later: Final = admin.put("/lens/collection", json={"mode": "paused"})

    assert first.json() == {"mode": "everyone", "message_content": captures, "content_locked": False}
    assert switched.json()["message_content"] is not captures
    assert later.json() == {"mode": "paused", "message_content": not captures, "content_locked": False}
    assert state.settings == CollectionSettings(mode="paused", message_content=not captures)


@pytest.mark.parametrize(
    ("turned_off", "environment", "saved", "shown"),
    ((True, None, True, False), (False, "false", True, False), (False, "SPAN_AND_EVENT", False, True)),
    ids=("message-logging-turned-off", "environment-says-false", "environment-forces-capture-on"),
)
def test_a_deployment_that_decides_message_capture_locks_the_switch_and_shows_what_lens_receives(
    turned_off: bool,
    environment: str | None,
    saved: bool,
    shown: bool,
    lens_collection: Callable[..., CollectionState],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    if environment is not None:
        monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", environment)
    monkeypatch.setattr(litellm, "turn_off_message_logging", turned_off)
    monkeypatch.setattr(litellm, "callback_settings", {})
    lens_collection(store=_gateway(CollectionSettings(mode="everyone", message_content=saved)))
    admin: Final = _client(_ADMIN)
    change: Final = admin.put("/lens/collection/content", json={"enabled": True})
    assert admin.get("/lens/collection").json() == {
        "mode": "everyone",
        "message_content": shown,
        "content_locked": True,
    }
    assert (change.status_code, change.json()["detail"]) == (
        409,
        "Message capture is managed by the deployment configuration.",
    )


def test_an_administrator_sets_and_clears_a_rule_for_a_user_or_an_organization(
    lens_collection: Callable[..., CollectionState],
) -> None:
    state: Final = lens_collection(store=_gateway(CollectionSettings(mode="everyone")))
    admin: Final = _client(_ADMIN)

    off: Final = admin.put("/lens/collection/rules/user/member", json={"enabled": False})
    assert off.json() == _row("user", "member", "member@example.com", False, False, "user")
    assert state.settings == CollectionSettings(mode="everyone", rules={"user:member": False})

    organization: Final = admin.put("/lens/collection/rules/organization/org-1", json={"enabled": False})
    assert organization.json() == _row("organization", "org-1", "Acme", False, False, "organization")

    cleared: Final = admin.put("/lens/collection/rules/user/member", json={"enabled": None})
    assert cleared.json() == _row("user", "member", "member@example.com", None, True, "gateway")
    assert state.settings == CollectionSettings(mode="everyone", rules={"organization:org-1": False})


@pytest.mark.parametrize(
    ("path", "status"),
    (
        ("/lens/collection/rules/user/nobody", 404),
        ("/lens/collection/rules/organization/nowhere", 404),
        ("/lens/collection/rules/key/key-off", 422),
        ("/lens/collection/rules/team/team-on", 422),
    ),
    ids=("unknown-user", "unknown-organization", "a-key-uses-its-own-switch", "a-team-uses-its-own-switch"),
)
def test_a_rule_names_a_user_or_organization_that_exists(
    path: str, status: int, lens_collection: Callable[..., CollectionState]
) -> None:
    store: Final = _gateway(CollectionSettings(mode="selected"))
    lens_collection(store=store)
    assert _client(_ADMIN).put(path, json={"enabled": True}).status_code == status
    assert store.settings == CollectionSettings(mode="selected")


def test_a_gateway_holds_a_bounded_number_of_rules(lens_collection: Callable[..., CollectionState]) -> None:
    full: Final = {f"user:user-{number}": True for number in range(MAX_RULES - 1)} | {"user:other": True}
    store: Final = _gateway(CollectionSettings(mode="selected", rules=full))
    lens_collection(store=store)
    admin: Final = _client(_ADMIN)

    one_more: Final = admin.put("/lens/collection/rules/user/member", json={"enabled": True})
    existing: Final = admin.put("/lens/collection/rules/user/other", json={"enabled": False})

    assert (one_more.status_code, one_more.json()["detail"]) == (
        409,
        f"A gateway holds at most {MAX_RULES} collection rules. Remove one first.",
    )
    assert (existing.status_code, existing.json()["setting"]) == (200, False)
    assert len(store.settings.rules) == MAX_RULES


def test_an_administrator_sees_every_key_team_user_and_organization_that_has_its_own_setting(
    lens_collection: Callable[..., CollectionState],
) -> None:
    saved: Final = CollectionSettings(mode="selected", rules={"organization:org-1": True, "user:member": False})
    lens_collection(store=_gateway(saved))
    admin: Final = _client(_ADMIN)
    everything: Final = (
        _row("organization", "org-1", "Acme", True, True, "organization"),
        _row("team", "team-on", "Research", True, True, "team"),
        _row("user", "member", "member@example.com", False, False, "user"),
        _row("key", "key-off", "Batch job", False, False, "key"),
    )

    assert tuple(admin.get("/lens/collection/rules").json()) == everything
    assert tuple(admin.get("/lens/collection/rules?limit=2&offset=1").json()) == everything[1:3]
    assert admin.get("/lens/collection/rules?kind=key&entity_id=key-plain").json() == [
        _row("key", "key-plain", "Notebook", None, False, "user")
    ]
    assert admin.get("/lens/collection/rules?kind=team&entity_id=team-on").json() == [everything[1]]
    assert tuple(admin.get("/lens/collection/rules?kind=key").json()) == everything[3:]
    assert tuple(admin.get("/lens/collection/rules?kind=user&limit=1").json()) == everything[2:3]


def test_the_keys_of_someone_who_opted_out_or_was_excluded_are_shown_as_not_collected(
    lens_collection: Callable[..., CollectionState],
) -> None:
    store: Final = _gateway(CollectionSettings(mode="everyone", rules={"user:other": True}))
    store.opted_out.add("member")
    store.excluded.add("other")
    lens_collection(store=store)
    admin: Final = _client(_ADMIN)

    assert admin.get("/lens/collection/rules").json() == [
        _row("team", "team-on", "Research", True, True, "team"),
        _row("user", "other", "other@example.com", True, False, "excluded"),
        _row("key", "key-off", "Batch job", False, False, "optedOut"),
    ]
    assert admin.get("/lens/collection/rules?kind=key&entity_id=key-plain").json() == [
        _row("key", "key-plain", "Notebook", None, False, "optedOut")
    ]


def test_a_gateway_with_no_saved_default_lists_the_keys_and_teams_switched_on_main(
    lens_collection: Callable[..., CollectionState],
) -> None:
    lens_collection(store=_gateway())
    assert _client(_ADMIN).get("/lens/collection/rules").json() == [
        _row("team", "team-on", "Research", True, True, "unconfigured"),
        _row("key", "key-off", "Batch job", False, False, "unconfigured"),
    ]


def test_a_member_sees_their_own_keys_and_nothing_else(lens_collection: Callable[..., CollectionState]) -> None:
    lens_collection(store=_gateway(CollectionSettings(mode="selected")))
    member: Final = _client(_MEMBER)
    refusal: Final = {"detail": "Only your own virtual keys are available."}

    assert member.get("/lens/collection/rules?kind=key").json() == [
        _row("key", "key-off", "Batch job", False, False, "key"),
        _row("key", "key-plain", "Notebook", None, True, "team"),
    ]
    assert member.get("/lens/collection/rules?kind=key&entity_id=key-plain").json() == [
        _row("key", "key-plain", "Notebook", None, True, "team")
    ]
    for hidden in ("", "?kind=team", "?kind=key&entity_id=key-other", "?kind=team&entity_id=team-on"):
        answer = member.get(f"/lens/collection/rules{hidden}")
        assert (answer.status_code, answer.json()) == (403, refusal)
    virtual_key: Final = _client(_MEMBERS_VIRTUAL_KEY).get("/lens/collection/rules?kind=key")
    assert (virtual_key.status_code, virtual_key.json()) == (401, {"detail": "A dashboard session is required."})


@pytest.mark.parametrize(
    ("caller", "mode", "opted_out", "expected"),
    (
        (_ADMIN, "selected", False, (False, "gateway", "selected", True)),
        (_MEMBER, "selected", False, (False, "gateway", "selected", False)),
        (_MEMBER, "everyone", True, (False, "optedOut", "everyone", False)),
        (_MEMBER, "paused", False, (False, "paused", "paused", False)),
        (_MEMBER, None, False, (True, "unconfigured", None, True)),
    ),
    ids=("administrator", "member", "member-who-opted-out", "paused-gateway", "no-saved-default"),
)
def test_a_dashboard_user_learns_whether_they_are_collected_and_whether_they_may_change_a_switch(
    caller: UserAPIKeyAuth,
    mode: CollectionMode | None,
    opted_out: bool,
    expected: tuple[bool, str, str | None, bool],
    lens_collection: Callable[..., CollectionState],
) -> None:
    store: Final = _gateway(CollectionSettings(mode=mode))
    if opted_out:
        store.opted_out.add("member")
    lens_collection(store=store)
    mine: Final = _client(caller).get("/lens/collection/me").json()
    assert (mine["enabled"], mine["source"], mine["gateway_default"], mine["can_change_switches"]) == expected


@pytest.mark.parametrize(
    ("role", "mode", "requested", "stored", "allowed"),
    (
        (LitellmUserRoles.INTERNAL_USER, "selected", {"lens_enabled": True}, None, False),
        (LitellmUserRoles.INTERNAL_USER, "everyone", {"lens_enabled": False}, None, False),
        (LitellmUserRoles.INTERNAL_USER, "everyone", {"note": "kept"}, {"lens_enabled": False}, False),
        (LitellmUserRoles.ORG_ADMIN, "selected", {"lens_enabled": True}, {"lens_enabled": False}, False),
        (LitellmUserRoles.INTERNAL_USER, "selected", {"lens_enabled": False}, {"lens_enabled": False}, True),
        (LitellmUserRoles.INTERNAL_USER, "selected", {"note": "kept"}, None, True),
        (LitellmUserRoles.INTERNAL_USER, None, {"lens_enabled": True}, None, True),
        (LitellmUserRoles.PROXY_ADMIN, "selected", {"lens_enabled": True}, {"lens_enabled": False}, True),
    ),
    ids=(
        "member-turns-it-on",
        "member-turns-it-off",
        "member-drops-the-switch",
        "organization-admin-turns-it-on",
        "member-resends-the-same-switch",
        "member-changes-other-metadata",
        "no-saved-default",
        "gateway-administrator",
    ),
)
def test_on_a_managed_gateway_only_a_gateway_administrator_changes_a_keys_lens_switch(
    role: LitellmUserRoles,
    mode: CollectionMode | None,
    requested: dict[str, object],
    stored: dict[str, object] | None,
    allowed: bool,
    lens_collection: Callable[..., CollectionState],
) -> None:
    lens_collection(store=_gateway(CollectionSettings(mode=mode)))
    existing: Final = None if stored is None else LiteLLM_VerificationToken(token="hashed-key", metadata=stored)
    caller: Final = UserAPIKeyAuth(user_role=role, user_id="member")

    if allowed:
        raise_on_lens_switch_change(requested, existing, caller)
        return
    with pytest.raises(HTTPException) as refused:
        raise_on_lens_switch_change(requested, existing, caller)
    assert (refused.value.status_code, refused.value.detail) == (
        403,
        {"error": "Only a gateway administrator can change Lens collection for a key."},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "requested", "stored", "written"),
    (
        ("everyone", {"note": "new"}, {"note": "old", "lens_enabled": False}, {"note": "new", "lens_enabled": False}),
        ("selected", {}, {"note": "old", "lens_enabled": True}, {"lens_enabled": True}),
        ("selected", {"note": "new"}, {"note": "old"}, {"note": "new"}),
        (None, {"note": "new"}, {"lens_enabled": False}, {"note": "new"}),
    ),
    ids=("other-metadata-replaced", "metadata-cleared", "no-stored-switch", "no-saved-default"),
)
async def test_a_member_key_update_that_leaves_the_lens_switch_out_keeps_the_stored_switch(
    mode: CollectionMode | None,
    requested: dict[str, object] | None,
    stored: dict[str, object],
    written: dict[str, object],
    lens_collection: Callable[..., CollectionState],
) -> None:
    lens_collection(store=_gateway(CollectionSettings(mode=mode)))

    prepared: Final = await prepare_key_update_data(
        UpdateKeyRequest(key="hashed-key", metadata=requested),
        LiteLLM_VerificationToken(token="hashed-key", metadata=stored),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member"),
    )

    assert prepared == {"metadata": written}


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ({"note": "new", "lens_enabled": True}, None), ids=("flipped", "null-metadata"))
async def test_a_member_key_update_that_flips_or_nulls_metadata_holding_a_lens_switch_is_refused(
    requested: dict[str, object] | None,
    lens_collection: Callable[..., CollectionState],
) -> None:
    lens_collection(store=_gateway(CollectionSettings(mode="everyone")))

    with pytest.raises(HTTPException) as refused:
        await prepare_key_update_data(
            UpdateKeyRequest(key="hashed-key", metadata=requested),
            LiteLLM_VerificationToken(token="hashed-key", metadata={"note": "old", "lens_enabled": False}),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member"),
        )

    assert refused.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "lens_enabled", "allowed"),
    (
        (LitellmUserRoles.INTERNAL_USER, True, False),
        (LitellmUserRoles.INTERNAL_USER, None, False),
        (LitellmUserRoles.INTERNAL_USER, False, True),
        (LitellmUserRoles.PROXY_ADMIN, True, True),
    ),
    ids=("member-flips-it", "member-clears-it", "member-resends-it", "gateway-administrator"),
)
async def test_the_typed_lens_switch_on_a_key_update_is_gated_like_the_metadata_switch(
    role: LitellmUserRoles,
    lens_enabled: bool | None,
    allowed: bool,
    lens_collection: Callable[..., CollectionState],
) -> None:
    lens_collection(store=_gateway(CollectionSettings(mode="everyone")))
    stored: Final = {"note": "old", "lens_enabled": False}
    update: Final = prepare_key_update_data(
        UpdateKeyRequest(key="hashed-key", lens_enabled=lens_enabled),
        LiteLLM_VerificationToken(token="hashed-key", metadata=stored),
        user_api_key_dict=UserAPIKeyAuth(user_role=role, user_id="member"),
    )

    if allowed:
        assert await update == {"metadata": {**stored, "lens_enabled": lens_enabled}}
        return
    with pytest.raises(HTTPException) as refused:
        await update
    assert refused.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "mode", "requested", "stored", "allowed"),
    (
        (LitellmUserRoles.ORG_ADMIN, "selected", {"lens_enabled": True}, None, False),
        (LitellmUserRoles.ORG_ADMIN, "everyone", {"owner": "kept"}, {"lens_enabled": False}, False),
        (
            LitellmUserRoles.ORG_ADMIN,
            "selected",
            {"owner": "kept", "lens_enabled": False},
            {"lens_enabled": False},
            True,
        ),
        (LitellmUserRoles.ORG_ADMIN, None, {"lens_enabled": True}, None, True),
        (LitellmUserRoles.PROXY_ADMIN, "selected", {"lens_enabled": True}, None, True),
    ),
    ids=(
        "organization-admin-turns-it-on",
        "organization-admin-drops-an-off",
        "organization-admin-keeps-the-switch",
        "no-saved-default",
        "gateway-administrator",
    ),
)
async def test_on_a_managed_gateway_only_a_gateway_administrator_changes_a_teams_lens_switch(
    role: LitellmUserRoles,
    mode: CollectionMode | None,
    requested: dict[str, object],
    stored: dict[str, object] | None,
    allowed: bool,
    lens_collection: Callable[..., CollectionState],
) -> None:
    lens_collection(store=_gateway(CollectionSettings(mode=mode)))
    caller: Final = UserAPIKeyAuth(user_role=role, user_id="member")
    operation: Final = "create" if stored is None else "update"
    check: Final = validate_team_metadata_if_configured(operation, requested, stored, "team-on", "Research", caller)

    if allowed:
        await check
        return
    with pytest.raises(HTTPException) as refused:
        await check
    assert (refused.value.status_code, refused.value.detail) == (
        403,
        {"error": "Only a gateway administrator can change Lens collection for a team."},
    )
