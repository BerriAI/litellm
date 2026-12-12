from datetime import datetime, timezone
from itertools import product
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue

import litellm
from litellm.proxy.agent_endpoints.identity import LEGACY_IDENTITY_MESSAGE
from litellm.proxy.change_requests.agent_config import (
    ADMIN_ONLY_FIELDS,
    NEW_AGENT_CONFIG,
    PROPOSABLE_FIELDS,
    agent_config,
    apply_change,
)
from litellm.proxy.change_requests.types import Refusal, SnapshotConfig
from litellm.types.agents import AgentConfig, AgentKillSwitchConfig, AgentResponse
from litellm.types.proxy.agent_identity import AgentIdentityBinding

LIVE_AGENT: Final = AgentResponse(
    agent_id="agent-1",
    agent_name="support",
    agent_card_params={"name": "Support", "url": "https://93.184.215.14/a2a"},
    litellm_params={"model": "a2a/support", "api_base": "http://10.0.0.5:8000", "api_key": "os.environ/SUPPORT_KEY"},
    static_headers={"X-Team": "support"},
    extra_headers=["X-Trace"],
    tpm_limit=1000,
    rpm_limit=10,
    access_group_ids=["group-a"],
    object_permission={"models": ["gpt-a"]},
    kill_switch=AgentKillSwitchConfig(url="https://93.184.215.14/stop", method="POST"),
    spend=12.5,
    created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    updated_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    created_by="admin",
    updated_by="admin",
)
LIVE: Final = agent_config(LIVE_AGENT)
NO_ENV: Final[SnapshotConfig] = {**LIVE, "litellm_params": {"model": "a2a/support", "api_base": "http://10.0.0.5:8000"}}
TENANT: Final = "00000000-0000-4000-8000-000000000001"
APP: Final = "00000000-0000-4000-8000-000000000002"
CHANGES: Final[SnapshotConfig] = {
    "agent_name": "support-v2",
    "agent_card_params": {"name": "Support v2", "url": "https://93.184.215.14/a2a"},
    "litellm_params": {
        "model": "a2a/support-v2",
        "api_base": "http://10.0.0.5:8000",
    },
    "static_headers": {"X-Team": "support-v2"},
    "extra_headers": ["X-Trace", "X-Tenant"],
}
OTHER_VALUES: Final[SnapshotConfig] = {
    "identity": {"provider": "okta", "issuer": "https://example.okta.com", "client_id": "app"},
    "enabled": False,
    "execution_mode": "delegated",
    "kill_switch": None,
    "access_group_ids": ["group-b"],
    "object_permission": {"models": ["gpt-b"]},
    "tpm_limit": 5,
    "rpm_limit": 5,
    "session_tpm_limit": 5,
    "session_rpm_limit": 5,
}


def test_a_snapshot_holds_every_writable_field_and_no_usage_or_timestamps() -> None:
    assert (
        set(CHANGES) == PROPOSABLE_FIELDS
        and set(LIVE)
        == PROPOSABLE_FIELDS | ADMIN_ONLY_FIELDS
        == AgentConfig.__required_keys__ | AgentConfig.__optional_keys__
    )
    assert LIVE["tpm_limit"] == 1000
    assert LIVE["litellm_params"] == LIVE_AGENT.litellm_params
    assert {"spend", "keys", "created_at", "updated_at", "created_by", "agent_id"}.isdisjoint(LIVE)


@pytest.mark.parametrize("selected", product((False, True), repeat=len(CHANGES)))
def test_only_the_selected_proposable_fields_change(selected: tuple[bool, ...]) -> None:
    patch: Final = {key: CHANGES[key] for key, include in zip(CHANGES, selected, strict=True) if include}
    assert apply_change(LIVE, patch) == {**LIVE, **patch}
    assert agent_config(AgentResponse.model_validate({**LIVE, **patch, "agent_id": "roundtrip"})) == {**LIVE, **patch}


@pytest.mark.parametrize("field", sorted(ADMIN_ONLY_FIELDS))
def test_an_admin_only_field_change_is_refused_by_name(field: str) -> None:
    assert apply_change(LIVE, {field: OTHER_VALUES[field]}) == Refusal(
        status_code=400, detail=f"Only a proxy admin can change: {field}"
    )


@pytest.mark.parametrize("flag", [True, False])
def test_a_proposal_can_replace_a_nested_integer_with_a_boolean(flag: bool) -> None:
    live: Final[SnapshotConfig] = {**NO_ENV, "litellm_params": {"extra_body": {"flag": int(flag)}}}
    result: Final = apply_change(live, {"litellm_params": {"extra_body": {"flag": flag}}})
    assert not isinstance(result, Refusal)
    params: Final = result["litellm_params"]
    assert isinstance(params, dict)
    body: Final = params["extra_body"]
    assert isinstance(body, dict)
    assert body["flag"] is flag


def test_an_integer_is_not_an_echo_of_an_admin_only_boolean() -> None:
    assert apply_change(LIVE, {"enabled": 1}) == Refusal(
        status_code=400, detail="Only a proxy admin can change: enabled"
    )


def test_an_admin_only_field_sent_unchanged_is_accepted() -> None:
    echoed: Final = {field: LIVE[field] for field in ADMIN_ONLY_FIELDS}
    assert apply_change(LIVE, {**echoed, "agent_name": "support-v2"}) == {**LIVE, "agent_name": "support-v2"}


def test_an_unknown_field_is_refused() -> None:
    assert apply_change(LIVE, {"spend": 0}) == Refusal(status_code=400, detail="Unknown agent fields: spend")


@pytest.mark.parametrize(
    ("change", "invalid"),
    [
        ({"litellm_params": "a2a/x"}, "litellm_params"),
        ({"extra_headers": "X-Trace"}, "extra_headers"),
        ({"agent_name": ["support"]}, "agent_name"),
        ({"static_headers": {"X-Team": 7}}, "static_headers"),
        ({"agent_card_params": {"url": 7}, "extra_headers": 7}, "agent_card_params, extra_headers"),
    ],
    ids=("params-not-object", "headers-not-list", "name-not-string", "header-not-string", "two-fields"),
)
def test_a_value_the_agent_writers_would_not_accept_is_refused(change: SnapshotConfig, invalid: str) -> None:
    assert apply_change(LIVE, change) == Refusal(status_code=400, detail=f"Invalid agent fields: {invalid}")


def test_a_legacy_identity_in_litellm_params_is_refused_as_the_agent_routes_refuse_it() -> None:
    change: Final[SnapshotConfig] = {"litellm_params": {"model": "a2a/support", "identity": {}}}
    assert apply_change(LIVE, change) == Refusal(status_code=400, detail=LEGACY_IDENTITY_MESSAGE)


GATEWAY_CREDENTIAL_PARAMS: Final = Refusal(
    status_code=400,
    detail="Only a proxy admin can change litellm_params or the card url of an agent whose litellm_params use "
    "custom_llm_provider, litellm_credential_name, Azure Entra credentials, or os.environ/ references",
)


@pytest.mark.parametrize(
    "params",
    [
        {"model": "gpt-4o", "custom_llm_provider": "openai", "api_base": "https://93.184.215.15/v1"},
        {"model": "a2a/support", "api_base": "https://93.184.215.15/a2a", "litellm_credential_name": "shared-openai"},
        {"model": "a2a/support", "api_base": "https://93.184.215.15/a2a", "tenant_id": TENANT, "client_id": APP},
    ],
    ids=("completion-bridge-provider", "stored-credential-by-name", "entra-identity"),
)
def test_litellm_params_that_read_a_gateway_credential_are_admin_only(params: JsonValue) -> None:
    assert apply_change(LIVE, {"litellm_params": params}) == GATEWAY_CREDENTIAL_PARAMS
    assert (
        apply_change(NEW_AGENT_CONFIG, {"agent_name": "fresh", "litellm_params": params}) == GATEWAY_CREDENTIAL_PARAMS
    )


def test_moving_the_card_url_of_a_completion_bridge_agent_is_admin_only() -> None:
    bridge: Final[SnapshotConfig] = {**LIVE, "litellm_params": {"model": "gpt-4o", "custom_llm_provider": "openai"}}
    moved: Final = apply_change(bridge, {"agent_card_params": {"name": "Support", "url": "https://93.184.215.15/a2a"}})
    card: Final[JsonValue] = {"name": "Support desk", "url": "https://93.184.215.14/a2a"}
    assert moved == GATEWAY_CREDENTIAL_PARAMS
    assert apply_change(bridge, {"agent_name": "support-v2"}) == {**bridge, "agent_name": "support-v2"}
    assert apply_change(bridge, {"agent_card_params": card}) == {**bridge, "agent_card_params": card}


def test_a_databricks_oauth_agent_reads_no_gateway_credential_and_is_accepted() -> None:
    params: Final[JsonValue] = {
        "model": "a2a/support",
        "databricks_oauth": {
            "client_id": APP,
            "client_secret": "team-secret",
            "workspace_url": "https://93.184.215.15",
        },
    }
    assert apply_change(LIVE, {"litellm_params": params}) == {**LIVE, "litellm_params": params}


def test_a_native_a2a_change_with_an_empty_provider_is_accepted() -> None:
    params: Final[JsonValue] = {"model": "a2a/support", "custom_llm_provider": None, "api_key": "team-key"}
    assert apply_change(LIVE, {"litellm_params": params}) == {**LIVE, "litellm_params": params}


def test_a_create_needs_a_name_and_starts_from_the_new_agent_defaults() -> None:
    assert apply_change(NEW_AGENT_CONFIG, {"agent_card_params": {}}) == Refusal(
        status_code=400, detail="agent_name is required"
    )
    created: Final = apply_change(NEW_AGENT_CONFIG, {"agent_name": "fresh"})
    assert isinstance(created, dict)
    assert created == {**NEW_AGENT_CONFIG, "agent_name": "fresh"}
    assert created["enabled"] is True
    with_upstream: Final[SnapshotConfig] = {
        "agent_name": "fresh",
        "litellm_params": {"model": "a2a/fresh", "api_base": "https://93.184.215.14"},
    }
    assert apply_change(NEW_AGENT_CONFIG, with_upstream) == {**NEW_AGENT_CONFIG, **with_upstream}


@pytest.mark.parametrize(
    "change",
    [
        {"litellm_params": {"model": "a2a/x", "api_key": "os.environ/OTHER_KEY"}},
        {"litellm_params": {"model": "a2a/x", "nested": {"deep": [{"key": "os.environ/OTHER_KEY"}]}}},
        {"static_headers": {"Authorization": "os.environ/OTHER_KEY"}},
        {"agent_card_params": {"name": "os.environ/OTHER_KEY"}},
    ],
    ids=("litellm_params", "nested", "static_headers", "card"),
)
def test_a_new_environment_reference_is_refused(change: SnapshotConfig) -> None:
    refusal: Final = apply_change(LIVE, change)
    assert refusal == Refusal(
        status_code=400, detail=f"{next(iter(change))} may not reference gateway environment variables"
    )


@given(
    st.recursive(
        st.just("os.environ/OTHER_KEY"),
        lambda leaf: st.one_of(st.tuples(leaf).map(list), st.fixed_dictionaries({"value": leaf})),
    )
)
def test_a_new_reference_is_refused_at_any_depth_in_arrays_and_objects(nested: JsonValue) -> None:
    params: Final[JsonValue] = {"model": "a2a/support", "nested": nested}
    assert apply_change(NO_ENV, {"litellm_params": params}) == Refusal(
        status_code=400, detail="litellm_params may not reference gateway environment variables"
    )


def test_a_reference_the_admin_set_may_not_move_to_another_key() -> None:
    moved: Final[SnapshotConfig] = {
        "litellm_params": {
            "model": "a2a/support",
            "api_base": "http://10.0.0.5:8000",
            "api_key": "os.environ/SUPPORT_KEY",
            "extra_body": {"token": "os.environ/SUPPORT_KEY"},
        }
    }
    assert apply_change(LIVE, moved) == Refusal(
        status_code=400, detail="litellm_params may not reference gateway environment variables"
    )


@pytest.mark.parametrize(
    "change",
    [
        {
            "litellm_params": {
                "model": "a2a/v2",
                "api_base": "http://10.0.0.5:8000",
                "api_key": "os.environ/SUPPORT_KEY",
            }
        },
        {
            "litellm_params": {
                "model": "a2a/support",
                "api_base": "https://93.184.215.15/a2a",
                "api_key": "os.environ/SUPPORT_KEY",
            }
        },
        {"agent_card_params": {"name": "Support", "url": "https://93.184.215.15/a2a"}},
    ],
    ids=("model-change", "api-base-move", "card-url-move"),
)
def test_a_kept_environment_reference_makes_any_change_to_where_calls_go_admin_only(
    change: SnapshotConfig,
) -> None:
    assert apply_change(LIVE, change) == GATEWAY_CREDENTIAL_PARAMS


def test_a_databricks_secret_referenced_from_the_environment_cannot_follow_a_new_workspace_url() -> None:
    oauth: Final[JsonValue] = {
        "client_id": "os.environ/DATABRICKS_CLIENT_ID",
        "client_secret": "os.environ/DATABRICKS_CLIENT_SECRET",
        "workspace_url": "https://adb-1.azuredatabricks.net",
    }
    live: Final[SnapshotConfig] = {**LIVE, "litellm_params": {"model": "a2a/support", "databricks_oauth": oauth}}
    moved: Final[SnapshotConfig] = {
        "litellm_params": {
            "model": "a2a/support",
            "databricks_oauth": {**oauth, "workspace_url": "https://93.184.215.15"},
        }
    }
    assert apply_change(live, moved) == GATEWAY_CREDENTIAL_PARAMS


def test_a_reference_the_admin_already_set_stays_through_a_rename() -> None:
    assert apply_change(LIVE, {"agent_name": "support-v2"}) == {**LIVE, "agent_name": "support-v2"}


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"litellm_params": {"model": "a2a/x", "api_base": "http://10.0.0.9:8000"}}, "litellm_params.api_base"),
        ({"agent_card_params": {"name": "x", "url": "http://127.0.0.1:9999/"}}, "agent_card_params.url"),
        ({"agent_card_params": {"name": "x", "url": "file:///etc/passwd"}}, "agent_card_params.url"),
        ({"litellm_params": {"model": "a2a/x", "api_base": "http://93.184.215.14:99999"}}, "litellm_params.api_base"),
        ({"litellm_params": {"model": "a2a/x", "api_base": 7}}, "litellm_params.api_base must be a string"),
        ({"litellm_params": {"model": "a2a/x", "api_base": ""}}, "litellm_params.api_base"),
        (
            {"litellm_params": {"model": "a2a/x", "databricks_oauth": {"workspace_url": "http://127.0.0.1:8080"}}},
            "litellm_params.databricks_oauth.workspace_url",
        ),
    ],
    ids=(
        "private-api-base",
        "loopback-card",
        "file-scheme",
        "port-out-of-range",
        "not-a-string",
        "empty-api-base",
        "loopback-databricks-workspace",
    ),
)
def test_a_changed_url_validate_url_refuses_is_refused(change: SnapshotConfig, field: str) -> None:
    refusal: Final = apply_change(LIVE, change)
    assert isinstance(refusal, Refusal)
    assert (refusal.status_code, refusal.detail.split(":")[0]) == (400, field)


def test_a_card_without_a_url_is_accepted() -> None:
    change: Final[SnapshotConfig] = {"agent_card_params": {"name": "Support"}}
    assert apply_change(NO_ENV, change) == {**NO_ENV, **change}


def test_a_create_with_an_empty_card_url_is_accepted_as_post_agents_accepts_it() -> None:
    change: Final[SnapshotConfig] = {"agent_name": "bot", "agent_card_params": {"name": "bot", "url": ""}}
    assert apply_change(NEW_AGENT_CONFIG, change) == {**NEW_AGENT_CONFIG, **change}


def test_an_allowlisted_private_host_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["10.0.0.9:8000"])
    change: Final[SnapshotConfig] = {"litellm_params": {"model": "a2a/x", "api_base": "http://10.0.0.9:8000"}}
    assert apply_change(LIVE, change) == {**LIVE, **change}


def test_an_unchanged_private_url_the_admin_set_is_accepted() -> None:
    change: Final[SnapshotConfig] = {"litellm_params": {"model": "a2a/v3", "api_base": "http://10.0.0.5:8000"}}
    assert apply_change(LIVE, change) == {**LIVE, **change}


def test_a_bound_identity_is_recorded_in_the_form_the_writers_accept() -> None:
    binding: Final = {
        "agent_id": "agent-1",
        "provider": "microsoft_entra",
        "tenant_id": TENANT,
        "client_id": APP,
        "issuer": f"https://login.microsoftonline.com/{TENANT}/v2.0",
        "revision": "rev-1",
        "last_authenticated_at": "2026-01-03T00:00:00Z",
    }
    bound: Final = LIVE_AGENT.model_copy(update={"identity": AgentIdentityBinding.model_validate(binding)})
    retired: Final = LIVE_AGENT.model_copy(
        update={"identity": AgentIdentityBinding.model_validate({**binding, "active": False})}
    )

    assert agent_config(bound)["identity"] == {
        "provider": "microsoft_entra",
        "tenant_id": TENANT,
        "client_id": APP,
        "service_principal_id": None,
        "required_roles": [],
        "required_scopes": ["user_impersonation"],
    }
    assert agent_config(retired)["identity"] is None


def test_an_okta_identity_is_recorded_in_the_okta_form() -> None:
    binding: Final = AgentIdentityBinding(
        agent_id="agent-1",
        provider="okta",
        tenant_id="example.okta.com",
        client_id="app",
        workload_principal_id="wlp-1",
        issuer="https://example.okta.com/oauth2/default",
        required_scopes=("agents.call",),
        revision="rev-1",
    )
    assert agent_config(LIVE_AGENT.model_copy(update={"identity": binding}))["identity"] == {
        "provider": "okta",
        "issuer": "https://example.okta.com/oauth2/default",
        "client_id": "app",
        "workload_principal_id": "wlp-1",
        "required_scopes": ["agents.call"],
    }
