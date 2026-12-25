from collections.abc import Mapping
from functools import reduce
from itertools import product
from typing import Final

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from litellm.proxy.agent_endpoints.managed_identity import (
    ManagedWriteFields,
    classify_agent_subject,
    managed_write_fields,
)
from litellm.types.agents import AgentResponse
from litellm.types.proxy.agent_identity import (
    AgentExecutionMode,
    AgentIdentityBinding,
    AgentIdentityFailure,
    AgentSubject,
)

TENANT: Final = "11111111-1111-4111-8111-111111111111"
CLIENT: Final = "22222222-2222-4222-8222-222222222222"
PRINCIPAL: Final = "33333333-3333-4333-8333-333333333333"
HUMAN: Final = "44444444-4444-4444-8444-444444444444"
ISSUER: Final = f"https://login.microsoftonline.com/{TENANT}/v2.0"
BINDING: Final = AgentIdentityBinding(
    agent_id="agent-one",
    provider="microsoft_entra",
    tenant_id=TENANT,
    client_id=CLIENT,
    service_principal_id=PRINCIPAL,
    issuer=ISSUER,
    required_roles=("Agent.Invoke",),
    required_scopes=("user_impersonation",),
    revision="binding-one",
)


def claims(**overrides: object) -> dict[str, object]:
    return {"iss": ISSUER, "tid": TENANT, "azp": CLIENT, "oid": PRINCIPAL, "roles": ["Agent.Invoke"], **overrides}


def test_autonomous_identity_needs_no_human_and_checks_the_pinned_principal() -> None:
    result: Final = classify_agent_subject(BINDING, claims(), "autonomous")
    assert result == AgentSubject(kind="application", oid=PRINCIPAL, mode="autonomous")
    assert isinstance(classify_agent_subject(BINDING, claims(oid=HUMAN), "autonomous"), AgentIdentityFailure)


@pytest.mark.parametrize(
    "overrides",
    [
        {"iss": "https://untrusted.example"},
        {"tid": CLIENT},
        {"azp": TENANT},
        {"roles": []},
        {"idtyp": "user"},
        {"scp": "user_impersonation"},
        {"scp": 1},
        {"oid": None},
    ],
)
def test_application_rejects_mismatched_or_contradictory_verified_claims(overrides: dict[str, object]) -> None:
    assert isinstance(classify_agent_subject(BINDING, claims(**overrides), "both"), AgentIdentityFailure)


def test_delegated_profile_identifies_a_subject_without_asserting_that_it_is_human() -> None:
    result: Final = classify_agent_subject(BINDING, claims(oid=HUMAN, scp="user_impersonation"), "delegated")
    assert result == AgentSubject(kind="delegated_subject", oid=HUMAN, mode="delegated")


@pytest.mark.parametrize(
    "overrides",
    [
        {"scp": "unrelated"},
        {"scp": ""},
        {"idtyp": "app"},
        {"xms_sub_fct": "2 13 15"},
        {"xms_sub_fct": [13]},
    ],
)
def test_delegated_profile_rejects_unknown_scope_and_known_nonhuman_subjects(overrides: dict[str, object]) -> None:
    assert isinstance(
        classify_agent_subject(BINDING, claims(**{"oid": HUMAN, "scp": "user_impersonation", **overrides}), "both"),
        AgentIdentityFailure,
    )


def test_allowed_mode_cannot_be_selected_by_the_caller() -> None:
    assert isinstance(classify_agent_subject(BINDING, claims(), "delegated"), AgentIdentityFailure)
    assert isinstance(
        classify_agent_subject(BINDING, claims(oid=HUMAN, scp="user_impersonation"), "autonomous"),
        AgentIdentityFailure,
    )


def test_native_facet_absence_does_not_establish_human_identity() -> None:
    result: Final = classify_agent_subject(
        BINDING, claims(oid=HUMAN, scp="user_impersonation", xms_sub_fct="113"), "both"
    )
    assert isinstance(result, AgentSubject)
    assert result.kind == "delegated_subject"


def managed_agent() -> AgentResponse:
    return AgentResponse(
        agent_id="agent-one", agent_name="Research", agent_card_params={}, identity=BINDING, identity_managed=True
    )


def test_unbinding_keeps_managed_state_and_disables_agent() -> None:
    result: Final = managed_write_fields({"identity": None, "enabled": True}, managed_agent(), "admin")
    assert not isinstance(result, AgentIdentityFailure)
    assert result["identity_managed"] is True
    assert result["enabled"] is False
    assert result["identity"]["update"]["active"] is False
    assert result["identity"]["update"]["last_authenticated_at"] is None
    assert result["identity"]["update"]["revision"] != BINDING.revision


def test_rename_does_not_rewrite_binding_or_evidence() -> None:
    assert managed_write_fields({"agent_name": "Renamed"}, managed_agent(), "admin") == {}


def test_autonomous_binding_requires_enterprise_application_object_id() -> None:
    result: Final = managed_write_fields(
        {"identity": {"provider": "microsoft_entra", "tenant_id": TENANT, "client_id": CLIENT}}, None, "admin"
    )
    assert isinstance(result, AgentIdentityFailure)
    assert "service-principal" in result.message


def test_rebinding_clears_evidence_and_uses_atomic_nested_write() -> None:
    result: Final = managed_write_fields(
        {
            "identity": {
                "provider": "microsoft_entra",
                "tenant_id": TENANT,
                "client_id": CLIENT,
                "service_principal_id": PRINCIPAL,
            }
        },
        managed_agent(),
        "admin",
    )
    assert not isinstance(result, AgentIdentityFailure)
    assert result["identity_managed"] is True
    assert "upsert" in result["identity"]
    assert result["identity"]["upsert"]["update"]["revision"] != BINDING.revision
    assert result["identity"]["upsert"]["update"]["last_authenticated_at"] is None


def test_unbound_identity_can_be_reactivated_with_the_same_application() -> None:
    disabled: Final = managed_agent().model_copy(
        update={"identity": BINDING.model_copy(update={"active": False}), "enabled": False}
    )
    configuration: Final = BINDING.model_dump(
        exclude={"agent_id", "issuer", "revision", "last_authenticated_at", "active"}
    )
    result: Final = managed_write_fields({"identity": configuration, "enabled": True}, disabled, "admin")
    assert not isinstance(result, AgentIdentityFailure)
    assert result["enabled"] is True
    assert result["identity"]["upsert"]["update"]["active"] is True
    assert result["identity"]["upsert"]["update"]["revision"] != BINDING.revision


def test_each_application_binding_records_its_history_atomically() -> None:
    configuration: Final = BINDING.model_dump(
        exclude={"agent_id", "issuer", "revision", "last_authenticated_at", "active"}
    )
    created: Final = managed_write_fields({"identity": configuration}, None, "admin")
    assert not isinstance(created, AgentIdentityFailure)
    assert created["retired_identities"]["create"][0]["client_id"] == CLIENT
    replacement: Final = managed_write_fields(
        {"identity": {**configuration, "client_id": HUMAN}}, managed_agent(), "admin"
    )
    assert not isinstance(replacement, AgentIdentityFailure)
    assert replacement["retired_identities"]["create"][0]["client_id"] == HUMAN


def test_unchanged_binding_preserves_revision_and_authentication_evidence() -> None:
    configuration: Final = BINDING.model_dump(
        exclude={"agent_id", "issuer", "revision", "last_authenticated_at", "active"}
    )
    assert managed_write_fields({"identity": configuration}, managed_agent(), "admin") == {}


@pytest.mark.parametrize("identity", [None, BINDING.model_copy(update={"active": False})])
def test_enabling_unbound_or_inactive_identity_requires_rebinding(identity: AgentIdentityBinding | None) -> None:
    agent: Final = managed_agent().model_copy(update={"identity": identity, "enabled": False})
    result: Final = managed_write_fields({"enabled": True}, agent, "admin")
    assert isinstance(result, AgentIdentityFailure)
    assert "Bind an identity" in result.message


@pytest.mark.parametrize("mode", ["delegated", "both"])
def test_explicit_empty_scope_requirements_can_be_registered_and_preserved(mode: str) -> None:
    from litellm.types.proxy.agent_identity import EntraIdentityConfig

    configuration: Final = EntraIdentityConfig(
        provider="microsoft_entra",
        tenant_id=TENANT,
        client_id=CLIENT,
        service_principal_id=PRINCIPAL,
        required_scopes=(),
    )
    created: Final = managed_write_fields(
        {"identity": configuration.model_dump(), "execution_mode": mode}, None, "admin"
    )
    assert not isinstance(created, AgentIdentityFailure)
    assert created["identity"]["create"]["required_scopes"] == ()
    agent: Final = managed_agent().model_copy(update={"identity": BINDING.model_copy(update={"required_scopes": ()})})
    updated: Final = managed_write_fields({"execution_mode": mode}, agent, "admin")
    assert not isinstance(updated, AgentIdentityFailure)
    assert updated["execution_mode"] == mode


@pytest.mark.parametrize(
    "incoming",
    [
        {"identity": {"provider": "microsoft_entra", "tenant_id": "invalid", "client_id": CLIENT}},
        {"execution_mode": "unknown"},
    ],
)
def test_invalid_identity_configuration_returns_a_public_validation_failure(incoming: dict[str, object]) -> None:
    result: Final = managed_write_fields(incoming, None, "admin")
    assert isinstance(result, AgentIdentityFailure)
    assert result.code == "identity_denied"
    assert result.message.startswith("Invalid agent identity configuration:")


@pytest.mark.parametrize("roles", ["Agent.Invoke", [42], None])
def test_malformed_application_roles_are_rejected(roles: object) -> None:
    result: Final = classify_agent_subject(BINDING, claims(roles=roles), "autonomous")
    assert isinstance(result, AgentIdentityFailure)
    assert "Invalid application roles" in result.message


def test_entra_binding_normalizes_identifiers_and_rejects_invalid_configuration() -> None:
    from pydantic import ValidationError

    from litellm.types.proxy.agent_identity import EntraIdentityConfig

    identifier = "ABCDEF00-1234-4234-9234-123456789ABC"
    config = EntraIdentityConfig(provider="microsoft_entra", tenant_id=identifier, client_id=identifier)
    assert config.tenant_id == identifier.lower()
    assert config.client_id == identifier.lower()
    assert config.service_principal_id is None
    assert config.issuer == f"https://login.microsoftonline.com/{config.tenant_id}/v2.0"
    with pytest.raises(ValidationError):
        EntraIdentityConfig(provider="microsoft_entra", tenant_id="invalid", client_id=identifier)


@pytest.mark.parametrize("mode", ["delegated", "both"])
def test_empty_required_scopes_allow_valid_delegated_scope(mode: AgentExecutionMode) -> None:
    binding: Final = BINDING.model_copy(update={"required_scopes": ()})
    result: Final = classify_agent_subject(binding, claims(oid=HUMAN, scp="custom_scope"), mode)
    assert result == AgentSubject(kind="delegated_subject", oid=HUMAN, mode="delegated")


@pytest.mark.parametrize("scope", [None, "", " \t ", 42])
def test_empty_requirements_do_not_make_a_scope_less_human_token_valid(scope: object) -> None:
    binding: Final = BINDING.model_copy(update={"required_scopes": ()})
    result: Final = classify_agent_subject(binding, claims(oid=HUMAN, scp=scope), "both")
    assert isinstance(result, AgentIdentityFailure)


OKTA_ISSUER: Final = "https://acme.okta.example/oauth2/aus1agents"
OKTA_IDENTITY: Final = {"provider": "okta", "issuer": OKTA_ISSUER, "client_id": "0oa1agentapp"}


def _okta_agent(tenant_id: str) -> AgentResponse:
    binding: Final = AgentIdentityBinding(
        agent_id="agent-one",
        provider="okta",
        issuer=OKTA_ISSUER,
        tenant_id=tenant_id,
        client_id="0oa1agentapp",
        required_scopes=(),
        revision="binding-one",
    )
    return AgentResponse(
        agent_id="agent-one", agent_name="agent", agent_card_params={}, identity_managed=True, identity=binding
    )


def test_an_okta_binding_stores_the_org_named_by_its_issuer_as_its_tenant() -> None:
    result: Final = managed_write_fields({"identity": OKTA_IDENTITY}, None, "admin", {OKTA_ISSUER: "acme"})

    assert not isinstance(result, AgentIdentityFailure)
    assert result["identity"]["create"]["tenant_id"] == "acme"
    assert result["retired_identities"]["create"][0]["tenant_id"] == "acme"


@pytest.mark.parametrize(
    ("client_id", "expected_ids"),
    [("0oa-agent", ("0oa-agent", "wlp-agent")), ("wlp-agent", ("wlp-agent",))],
)
def test_workload_identifiers_are_reserved_with_the_application_binding(
    client_id: str, expected_ids: tuple[str, ...]
) -> None:
    result: Final = managed_write_fields(
        {"identity": {**OKTA_IDENTITY, "client_id": client_id, "workload_principal_id": "wlp-agent"}},
        None,
        "admin",
        {OKTA_ISSUER: "acme"},
    )

    assert not isinstance(result, AgentIdentityFailure)
    assert result["retired_identities"] == {
        "create": tuple(
            {"provider": "okta", "issuer": OKTA_ISSUER, "tenant_id": "acme", "client_id": identifier}
            for identifier in expected_ids
        )
    }


def test_an_okta_binding_on_an_issuer_that_has_not_opted_in_is_refused() -> None:
    result: Final = managed_write_fields({"identity": OKTA_IDENTITY}, None, "admin", {})

    assert isinstance(result, AgentIdentityFailure)
    assert "not opted in" in result.message


@pytest.mark.parametrize(("stored_org", "writes"), [("acme", False), ("acme-before-rename", True)])
def test_saving_an_unchanged_okta_binding_rewrites_it_only_when_its_org_changed(stored_org: str, writes: bool) -> None:
    result: Final = managed_write_fields(
        {"identity": OKTA_IDENTITY}, _okta_agent(stored_org), "admin", {OKTA_ISSUER: "acme"}
    )

    assert not isinstance(result, AgentIdentityFailure)
    assert ("identity" in result) is writes


@pytest.mark.parametrize(
    ("incoming", "active", "fails"),
    [
        pytest.param({"agent_name": "renamed"}, True, False, id="rename_omits_identity"),
        pytest.param({"agent_name": "renamed", "identity": OKTA_IDENTITY}, True, False, id="rename_echoes_unchanged"),
        pytest.param(
            {"identity": {**OKTA_IDENTITY, "client_id": "0oa2other"}}, True, True, id="changed_client_rejected"
        ),
        pytest.param({"identity": OKTA_IDENTITY}, False, True, id="rebind_inactive_rejected"),
    ],
)
def test_removed_okta_issuer_allows_unchanged_edit_but_refuses_binding_changes(
    incoming: dict[str, object], active: bool, fails: bool
) -> None:
    existing: Final = _okta_agent("acme")
    agent: Final = (
        existing
        if active
        else existing.model_copy(update={"identity": existing.identity.model_copy(update={"active": False})})
    )
    result: Final = managed_write_fields(incoming, agent, "admin", {})
    assert isinstance(result, AgentIdentityFailure) is fails
    if not fails:
        assert result == {}


@pytest.mark.parametrize("mode", ["autonomous", "delegated", "both"])
def test_okta_bindings_accept_every_execution_mode(mode: AgentExecutionMode) -> None:
    result: Final = managed_write_fields(
        {"identity": OKTA_IDENTITY, "execution_mode": mode}, None, "admin", {OKTA_ISSUER: "acme"}
    )

    assert not isinstance(result, AgentIdentityFailure)
    assert result["execution_mode"] == mode


@pytest.mark.parametrize("provider", ["microsoft_entra", "okta"])
def test_supported_providers_round_trip_through_the_agent_request(provider: str) -> None:
    from pydantic import TypeAdapter

    from litellm.types.agents import PatchAgentRequest

    client_id: Final = "11111111-1111-4111-8111-111111111111"
    binding: Final = (
        {"provider": provider, "tenant_id": client_id, "client_id": client_id}
        if provider == "microsoft_entra"
        else {"provider": provider, "issuer": "https://example.okta.test/oauth2/default", "client_id": "0oa123"}
    )
    adapter: Final = TypeAdapter(PatchAgentRequest)

    parsed: Final = adapter.validate_python({"identity": binding})

    assert adapter.dump_python(parsed, exclude_unset=True) == {"identity": binding}


OKTA_ORG_ISSUER: Final = "https://acme.okta.example"
ORG_IDENTITY: Final = {**OKTA_IDENTITY, "issuer": OKTA_ORG_ISSUER}
OKTA_ORGS: Final = {OKTA_ISSUER: "acme", OKTA_ORG_ISSUER: "acme"}
ENTRA_IDENTITY: Final = {
    "provider": "microsoft_entra",
    "tenant_id": TENANT,
    "client_id": CLIENT,
    "service_principal_id": PRINCIPAL,
}
REFUSAL: Final = (
    "Autonomous mode requires a custom Okta authorization server issuer "
    "(https://<org>/oauth2/<id>). Use one, or set execution_mode to "
    "delegated (on behalf of a user) or both"
)
UNBOUND: Final = AgentResponse(agent_id="agent-one", agent_name="agent", agent_card_params={})


def _okta_on(issuer: str, mode: AgentExecutionMode, *, active: bool = True) -> AgentResponse:
    agent: Final = _okta_agent("acme")
    assert agent.identity is not None
    return agent.model_copy(
        update={
            "identity": agent.identity.model_copy(update={"issuer": issuer, "active": active}),
            "execution_mode": mode,
        }
    )


@pytest.mark.parametrize(
    ("existing", "incoming"),
    [
        pytest.param(None, {"identity": ORG_IDENTITY}, id="create_mode_absent"),
        pytest.param(None, {"identity": ORG_IDENTITY, "execution_mode": "autonomous"}, id="create_autonomous"),
        pytest.param(None, {"identity": ORG_IDENTITY, "enabled": False}, id="create_disabled"),
        pytest.param(
            _okta_on(OKTA_ORG_ISSUER, "delegated"), {"execution_mode": "autonomous"}, id="delegated_to_autonomous"
        ),
        pytest.param(_okta_on(OKTA_ORG_ISSUER, "both"), {"execution_mode": "autonomous"}, id="both_to_autonomous"),
        pytest.param(UNBOUND, {"identity": ORG_IDENTITY}, id="bind_unbound"),
        pytest.param(
            _okta_on(OKTA_ORG_ISSUER, "autonomous", active=False), {"identity": ORG_IDENTITY}, id="rebind_inactive"
        ),
        pytest.param(managed_agent(), {"identity": ORG_IDENTITY}, id="move_from_entra"),
        pytest.param(_okta_on(OKTA_ISSUER, "autonomous"), {"identity": ORG_IDENTITY}, id="move_from_custom"),
    ],
)
def test_a_save_cannot_put_an_okta_agent_where_it_cannot_sign_in(
    existing: AgentResponse | None, incoming: dict[str, object]
) -> None:
    result: Final = managed_write_fields(incoming, existing, "admin", OKTA_ORGS)

    assert result == AgentIdentityFailure(message=REFUSAL)


@pytest.mark.parametrize(
    "incoming",
    [
        pytest.param({"agent_name": "renamed"}, id="rename"),
        pytest.param({"identity": ORG_IDENTITY, "execution_mode": "autonomous"}, id="echo"),
        pytest.param({"identity": {**ORG_IDENTITY, "client_id": "0oa2other"}}, id="new_client"),
        pytest.param({"identity": {**ORG_IDENTITY, "required_scopes": ["agents:invoke"]}}, id="other_scopes"),
        pytest.param({"enabled": True}, id="enable"),
        pytest.param({"enabled": False}, id="disable"),
    ],
)
def test_an_okta_agent_already_on_the_org_issuer_can_still_be_edited(incoming: dict[str, object]) -> None:
    result: Final = managed_write_fields(incoming, _okta_on(OKTA_ORG_ISSUER, "autonomous"), "admin", OKTA_ORGS)

    assert not isinstance(result, AgentIdentityFailure)


@pytest.mark.parametrize(
    ("existing", "incoming"),
    [
        pytest.param(None, {"identity": ORG_IDENTITY, "execution_mode": "delegated"}, id="create_delegated"),
        pytest.param(None, {"identity": ORG_IDENTITY, "execution_mode": "both"}, id="create_both"),
        pytest.param(_okta_on(OKTA_ISSUER, "delegated"), {"identity": ORG_IDENTITY}, id="edit_delegated"),
        pytest.param(_okta_on(OKTA_ISSUER, "both"), {"identity": ORG_IDENTITY}, id="edit_both"),
        pytest.param(
            _okta_on(OKTA_ORG_ISSUER, "autonomous"), {"execution_mode": "delegated"}, id="leave_by_delegated"
        ),
        pytest.param(_okta_on(OKTA_ORG_ISSUER, "autonomous"), {"execution_mode": "both"}, id="leave_by_both"),
        pytest.param(_okta_on(OKTA_ORG_ISSUER, "autonomous"), {"identity": OKTA_IDENTITY}, id="leave_by_issuer"),
    ],
)
def test_an_okta_agent_acting_for_a_person_can_use_the_org_issuer(
    existing: AgentResponse | None, incoming: dict[str, object]
) -> None:
    result: Final = managed_write_fields(incoming, existing, "admin", OKTA_ORGS)

    assert not isinstance(result, AgentIdentityFailure)


@pytest.mark.parametrize(
    ("existing", "incoming"),
    [
        *(
            pytest.param(None, {"identity": identity, "execution_mode": mode}, id=f"{identity['provider']}_{mode}")
            for identity, mode in product((OKTA_IDENTITY, ENTRA_IDENTITY), ("autonomous", "delegated", "both"))
        ),
        pytest.param(_okta_on(OKTA_ORG_ISSUER, "autonomous"), {"identity": None}, id="unbind"),
        pytest.param(
            _okta_on(OKTA_ORG_ISSUER, "autonomous", active=False), {"agent_name": "renamed"}, id="rename_inactive"
        ),
    ],
)
def test_the_org_issuer_rule_leaves_other_agents_alone(
    existing: AgentResponse | None, incoming: dict[str, object]
) -> None:
    result: Final = managed_write_fields(incoming, existing, "admin", OKTA_ORGS)

    assert not isinstance(result, AgentIdentityFailure)


# A custom-shaped stand-in for the org issuer: the same save against it gets the answer the shape rule never touches.
TWIN_ISSUER: Final = "https://acme.okta.example/oauth2/twin"
ABSENT: Final = "absent"
SAVES: Final = st.fixed_dictionaries(
    {
        "identity": st.sampled_from(
            (
                ABSENT,
                None,
                ORG_IDENTITY,
                {**ORG_IDENTITY, "client_id": "0oa2other"},
                OKTA_IDENTITY,
                ENTRA_IDENTITY,
                {**ENTRA_IDENTITY, "service_principal_id": None},
            )
        ),
        "execution_mode": st.sampled_from((ABSENT, "autonomous", "delegated", "both")),
        "enabled": st.sampled_from((ABSENT, True, False)),
        "opted_in": st.sampled_from((True, True, True, False)),
    }
)


def _after(existing: AgentResponse | None, fields: ManagedWriteFields) -> AgentResponse:
    agent: Final = existing or UNBOUND
    write: Final = fields.get("identity")
    values: Final = None if write is None else write.get("upsert", write).get("update", write.get("create"))
    identity: Final = (
        agent.identity
        if values is None
        else agent.identity.model_copy(update=dict(values))
        if agent.identity
        else AgentIdentityBinding.model_validate({"agent_id": agent.agent_id, **values})
    )
    return agent.model_copy(
        update={
            "identity": identity,
            **{key: fields[key] for key in ("identity_managed", "enabled", "execution_mode") if key in fields},
        }
    )


def _stuck(agent: AgentResponse | None, org_issuer: str) -> bool:
    return (
        agent is not None
        and agent.identity is not None
        and agent.identity.active
        and agent.identity.issuer == org_issuer
        and agent.execution_mode == "autonomous"
    )


def _on_twin(value: object) -> object:
    return TWIN_ISSUER if value == OKTA_ORG_ISSUER else value


def _comparable(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _comparable(item) for key, item in value.items() if key != "revision"}
    if isinstance(value, tuple):
        return tuple(_comparable(item) for item in value)
    if isinstance(value, AgentIdentityFailure):
        return _comparable(value.message)
    return value.replace(TWIN_ISSUER, OKTA_ORG_ISSUER) if isinstance(value, str) else value


def _save(existing: AgentResponse | None, save: Mapping[str, object]) -> AgentResponse | None:
    incoming: Final = {key: value for key, value in save.items() if key != "opted_in" and value != ABSENT}
    identity: Final = incoming.get("identity")
    twin_incoming: Final = {
        **incoming,
        **(
            {"identity": {key: _on_twin(value) for key, value in identity.items()}}
            if isinstance(identity, Mapping)
            else {}
        ),
    }
    twin_existing: Final = (
        existing.model_copy(
            update={
                "identity": existing.identity.model_copy(update={"issuer": _on_twin(existing.identity.issuer)})
            }
        )
        if existing and existing.identity
        else existing
    )
    orgs: Final = {**OKTA_ORGS, TWIN_ISSUER: "acme"} if save["opted_in"] else {}

    result: Final = managed_write_fields(incoming, existing, "admin", orgs)
    main_answer: Final = managed_write_fields(twin_incoming, twin_existing, "admin", orgs)

    moves_in: Final = (
        not isinstance(main_answer, AgentIdentityFailure)
        and _stuck(_after(twin_existing, main_answer), TWIN_ISSUER)
        and not _stuck(existing, OKTA_ORG_ISSUER)
    )
    if moves_in:
        assert result == AgentIdentityFailure(message=REFUSAL)
    else:
        assert _comparable(result) == _comparable(main_answer)
    return existing if isinstance(result, AgentIdentityFailure) else _after(existing, result)


@settings(max_examples=600, deadline=None, derandomize=True)
@given(st.lists(SAVES, min_size=1, max_size=6))
@example([{"identity": ORG_IDENTITY, "execution_mode": ABSENT, "enabled": ABSENT, "opted_in": True}])
def test_no_sequence_of_saves_moves_an_agent_into_the_refused_setup(  # test-quality-ok: _save asserts every step
    saves: list[dict[str, object]],
) -> None:
    reduce(_save, saves, None)
