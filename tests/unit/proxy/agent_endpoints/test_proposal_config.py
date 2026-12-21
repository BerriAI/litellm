import json
from collections.abc import Mapping
from functools import reduce
from importlib.resources import files
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_fields import PARAMS
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, canonical_json_bytes, same_configuration
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.proposal_config import MAX_CONFIG_BYTES, created
from tests.unit.proxy.agent_endpoints.agent_examples import agent, card, edited

MARKER: Final = REDACTED_BY_LITELM_STRING
ADMIN_ONLY: Final = (
    "kill_switch",
    "enabled",
    "execution_mode",
    "identity_managed",
    "identity",
    "access_group_ids",
    "agent_access_groups",
    "object_permission",
    "object_permission_id",
    "rpm_limit",
    "tpm_limit",
    "session_rpm_limit",
    "session_tpm_limit",
    "version",
    "spend",
    "agent_id",
    "created_by",
    "updated_by",
)


def _create(change: Mapping[str, object]) -> AgentSnapshot | Refused:
    return created(change, agent_id="new-id", proxy_url="https://proxy.example.com")


def _with_params(**params: object) -> AgentSnapshot | Refused:
    return edited(agent(), {"litellm_params": params})


def _why(result: AgentSnapshot | Refused) -> tuple[str, str | None]:
    assert isinstance(result, Refused), "The change was accepted"
    return result.code, result.field


def _stored(result: AgentSnapshot | Refused) -> dict[str, object]:
    assert isinstance(result, AgentSnapshot), result
    return json.loads(canonical_json_bytes(result))


def test_a_new_agent_serves_the_proxys_address_and_keeps_its_own_for_calls() -> None:
    stored: Final = _stored(
        _create(
            {
                "agent_name": "a",
                "agent_card_params": card(supportedInterfaces=[{"url": "http://127.0.0.1/ignored"}]),
                "litellm_params": {"api_key": "k", "cost_per_query": 0.5, "guardrails": []},
                "static_headers": {"X-Static": "v"},
                "extra_headers": ["X-Tenant"],
            }
        )
    )
    served: Final = stored["agent_card_params"]
    assert isinstance(served, dict)
    assert served["url"] == "https://a.example.com/v1"
    assert [interface["url"] for interface in served["supportedInterfaces"]] == ["https://proxy.example.com/a2a/new-id"]
    assert stored["litellm_params"] == {"api_key": "k", "cost_per_query": 0.5, "guardrails": []}
    assert (stored["static_headers"], stored["extra_headers"]) == ({"X-Static": "v"}, ["X-Tenant"])


@pytest.mark.parametrize("missing", ("id", "name", "description", "tags"))
def test_every_skill_needs_its_required_fields_on_creation_and_replacement(missing: str) -> None:
    skill: Final = {"id": "lookup", "name": "Lookup", "description": "Find a record", "tags": []}
    skills: Final = [skill, {key: value for key, value in skill.items() if key != missing}]
    expected: Final = ("invalid_field", "agent_card_params.skills")
    assert _why(_create({"agent_name": "a", "agent_card_params": card(skills=skills)})) == expected
    assert _why(edited(agent(agent_card_params=card()), {"agent_card_params": {"skills": skills}})) == expected


@pytest.mark.parametrize("provider", ({}, {"organization": "Example"}, {"url": "https://example.com"}))
def test_a_supplied_provider_needs_both_its_organization_and_url(provider: dict[str, str]) -> None:
    assert _why(_create({"agent_name": "a", "agent_card_params": card(provider=provider)})) == (
        "invalid_field",
        "agent_card_params.provider",
    )


def test_complete_provider_and_skills_reach_the_served_card() -> None:
    provider: Final = {"organization": "Example", "url": "https://example.com"}
    skills: Final = [{"id": "lookup", "name": "Lookup", "description": "Find a record", "tags": []}]
    served: Final = _stored(_create({"agent_name": "a", "agent_card_params": card(provider=provider, skills=skills)}))[
        "agent_card_params"
    ]
    assert isinstance(served, dict)
    assert (served["provider"], served["skills"]) == (provider, skills)


@pytest.mark.parametrize("field", ADMIN_ONLY)
def test_settings_that_belong_to_administrators_cannot_be_proposed(field: str) -> None:
    assert _why(edited(agent(), {field: "x"})) == ("forbidden_field", field)


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({}, ("invalid_field", "change")),
        ({"litellm_params": {"model": "m"}}, ("invalid_field", "agent_name")),
        ({"agent_name": "   "}, ("invalid_field", "agent_name")),
        ({"agent_name": "os.environ/SECRET"}, ("invalid_field", "agent_name")),
        ({"agent_name": "a", "tpm_limit": 1}, ("forbidden_field", "tpm_limit")),
        ({"agent_name": "a", "bogus": 1}, ("invalid_field", "bogus")),
        ({"agent_name": "a", "litellm_params": {"bogus": 1}}, ("invalid_field", "litellm_params.bogus")),
        ({"agent_name": "a", "litellm_params": {"is_public": True}}, ("forbidden_field", "litellm_params.is_public")),
        # Google's credential formats can name a file or an address for the proxy to read.
        (
            {"agent_name": "a", "litellm_params": {"vertex_credentials": "{}"}},
            ("invalid_field", "litellm_params.vertex_credentials"),
        ),
        (
            {"agent_name": "a", "litellm_params": {"databricks_oauth": {"bogus": "1"}}},
            ("invalid_field", "litellm_params.databricks_oauth.bogus"),
        ),
        ({"agent_name": "a", "agent_card_params": {}}, ("invalid_field", "agent_card_params")),
        ({"agent_name": "a", "agent_card_params": {"name": "n"}}, ("invalid_field", "agent_card_params")),
        ({"agent_name": "a", "agent_card_params": card(bogus=1)}, ("invalid_field", "agent_card_params.bogus")),
        (
            {"agent_name": "a", "agent_card_params": card(capabilities={"bogus": 1})},
            ("invalid_field", "agent_card_params.capabilities"),
        ),
        (
            {"agent_name": "a", "agent_card_params": card(protocolVersion="9.9")},
            ("invalid_field", "agent_card_params.protocolVersion"),
        ),
        (
            {"agent_name": "a", "agent_card_params": card(supportedInterfaces="no")},
            ("invalid_field", "agent_card_params.supportedInterfaces"),
        ),
        (
            {
                "agent_name": "a",
                "agent_card_params": {
                    **{name: value for name, value in card().items() if name != "url"},
                    "supportedInterfaces": [{"url": "https://a.example.com/v1"}],
                },
            },
            ("invalid_field", "agent_card_params"),
        ),
        ({"agent_name": "a", "static_headers": {"X": 1}}, ("invalid_field", "static_headers")),
        ({"agent_name": "a", "extra_headers": ["  "]}, ("invalid_field", "extra_headers")),
    ],
)
def test_a_mistake_in_a_new_agent_is_named(change: dict[str, object], refusal: tuple[str, str]) -> None:
    assert _why(_create(change)) == refusal


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("model", 3),
        ("aws_region_name", "evil.example.org/"),
        ("vertex_location", "x#"),
        ("vertex_project", "a@b"),
        ("tenant_id", "a\\b"),
        ("api_version", "1?x="),
        ("timeout", "5"),
        ("timeout", -1),
        ("timeout", True),
        ("timeout", 10**400),
        ("max_tokens", 1.5),
        ("max_tokens", -1),
        ("stream", 1),
        ("guardrails", [""]),
        ("extra_headers", {"X": 1}),
        ("extra_body", []),
        ("databricks_oauth", {"scope": 1}),
    ],
)
def test_each_parameter_has_one_type(name: str, bad: object) -> None:
    code, field = _why(_with_params(**{name: bad}))
    assert code == "invalid_field" and field is not None and field.startswith(f"litellm_params.{name}")


def test_every_parameter_the_create_form_asks_for_can_be_proposed() -> None:
    forms: Final = json.loads(
        files("litellm.proxy.public_endpoints").joinpath("agent_create_fields.json").read_text(encoding="utf-8")
    )
    asked: Final = {
        field["key"] for form in forms for field in form["credential_fields"] if field["include_in_litellm_params"]
    }
    assert "tenant_id" in asked
    assert asked - PARAMS.keys() == set()


@pytest.mark.parametrize("reference", ["os.environ/SECRET", " oidc/provider", "aws_kms/key-1", "a\x00b"])
def test_a_proposal_cannot_name_one_of_the_proxys_own_secrets(reference: str) -> None:
    for change in (
        {"litellm_params": {"api_key": reference}},
        {"litellm_params": {"extra_body": {"deep": [reference]}}},
        {"litellm_params": {"extra_body": {reference: 1}}},
        {"static_headers": {"X-Auth": reference}},
        {"extra_headers": [reference]},
    ):
        assert _why(edited(agent(), change))[0] == "invalid_field"


@pytest.mark.parametrize("field", ["is_public", "make_public", "unlisted_setting"])
def test_clearing_provider_settings_cannot_drop_admin_fields(field: str) -> None:
    live: Final = agent(litellm_params={field: True, "timeout": 30})
    assert _why(edited(live, {"litellm_params": None})) == ("forbidden_field", "litellm_params")
    cleared: Final = edited(live, {"litellm_params": {"timeout": None}})
    assert _stored(cleared)["litellm_params"] == {field: True}
    editable: Final = agent(litellm_params={"timeout": 30})
    assert _stored(edited(editable, {"litellm_params": None}))["litellm_params"] is None


def test_an_edit_changes_what_it_names_and_null_removes() -> None:
    live: Final = agent(
        agent_card_params=card(),
        litellm_params={"model": "m", "api_key": "k", "timeout": 30, "extra_body": {"a": 1, "b": 2}},
        static_headers={"X-Hidden": "h", "X-Gone": "v"},
        extra_headers=["X-Forwarded"],
        tpm_limit=1000,
    )
    change: Final = {
        "agent_card_params": {"description": "New", "skills": []},
        "litellm_params": {"timeout": 0, "extra_body": {"a": None, "c": ""}},
        "static_headers": {"X-Gone": None, "X-Added": "v2"},
    }
    assert _stored(edited(live, change)) == {
        **_stored(live),
        "agent_card_params": card(description="New", skills=[]),
        "litellm_params": {"model": "m", "api_key": "k", "timeout": 0, "extra_body": {"b": 2, "c": ""}},
        "static_headers": {"X-Hidden": "h", "X-Added": "v2"},
    }


@pytest.mark.parametrize(
    ("live", "change", "refusal"),
    [
        (agent(), {}, ("invalid_field", "change")),
        (agent(), {"agent_name": "renamed"}, ("forbidden_field", "agent_name")),
        (agent(), {"agent_card_params": {"description": "d"}}, ("invalid_field", "agent_card_params")),
        (agent(agent_card_params=card()), {"agent_card_params": {}}, ("invalid_field", "agent_card_params")),
        (
            agent(agent_card_params=card()),
            {"agent_card_params": {"name": "n"}},
            ("forbidden_field", "agent_card_params.name"),
        ),
        (agent(agent_card_params=card()), {"agent_card_params": {"url": None}}, ("invalid_field", "agent_card_params")),
    ],
)
def test_a_mistake_in_an_edit_is_named(
    live: AgentSnapshot, change: dict[str, object], refusal: tuple[str, str]
) -> None:
    assert _why(edited(live, change)) == refusal


def test_header_names_ignore_case_as_http_does() -> None:
    live: Final = agent(
        static_headers={"Authorization": "a", "X-Old": "b"}, litellm_params={"extra_headers": {"X-Trace": "c"}}
    )
    stored: Final = _stored(
        edited(
            live,
            {
                "static_headers": {"authorization": "new", "x-old": None, "X-New": "d"},
                "litellm_params": {"extra_headers": {"x-trace": "e"}},
            },
        )
    )
    assert stored["static_headers"] == {"Authorization": "new", "X-New": "d"}
    assert stored["litellm_params"] == {"extra_headers": {"X-Trace": "e"}}
    twice: Final = edited(live, {"static_headers": {"X-New": "1", "x-new": "2"}})
    assert _why(twice) == ("invalid_field", "static_headers")


def test_an_exact_duplicate_header_spelling_updates_or_removes_only_that_entry() -> None:
    names: Final = {"X-Trace": "first", "x-trace": "second"}
    live: Final = agent(static_headers=names, litellm_params={"extra_headers": names})
    change: Final = {"static_headers": {"X-Trace": None}, "litellm_params": {"extra_headers": {"X-Trace": "new"}}}
    stored: Final = _stored(edited(live, change))
    assert stored["static_headers"] == {"x-trace": "second"}
    assert stored["litellm_params"] == {"extra_headers": {"X-Trace": "new", "x-trace": "second"}}


def test_an_ambiguous_duplicate_header_needs_the_stored_spelling() -> None:
    names: Final = {"X-Trace": "first", "x-trace": "second"}
    live: Final = agent(static_headers=names, litellm_params={"extra_headers": names})
    assert _why(edited(live, {"static_headers": {"X-TRACE": None}})) == ("invalid_field", "static_headers")
    assert _why(edited(live, {"litellm_params": {"extra_headers": {"X-TRACE": "new"}}})) == (
        "invalid_field",
        "litellm_params.extra_headers",
    )


def test_forwarded_header_names_keep_the_stored_spelling_and_the_proposed_order() -> None:
    live: Final = agent(extra_headers=["X-Trace", "x-team"])
    assert edited(live, {"extra_headers": ["X-TRACE", "X-Team"]}) == live
    result: Final = _stored(edited(live, {"extra_headers": ["X-Team", "X-New", "x-trace"]}))
    assert result["extra_headers"] == ["x-team", "X-New", "X-Trace"]
    assert _stored(edited(live, {"extra_headers": None}))["extra_headers"] is None


def test_sending_back_the_proxys_address_keeps_the_one_it_stands_for() -> None:
    live: Final = agent(agent_card_params=card("https://upstream.example.com/a"), static_headers={"X": "secret"})
    served: Final = "https://proxy.example.com/a2a/agent-id"
    stored: Final = _stored(edited(live, {"agent_card_params": {"url": served, "description": "New"}}))
    assert stored["agent_card_params"] == card("https://upstream.example.com/a", description="New")
    other: Final = _stored(edited(live, {"agent_card_params": {"url": served}, "litellm_params": {"timeout": 5}}))
    assert other["agent_card_params"] == card("https://upstream.example.com/a")
    assert other["litellm_params"] == {"timeout": 5}
    assert _why(edited(live, {"agent_card_params": {"url": served}})) == ("invalid_field", "change")


def test_a_list_is_replaced_as_it_was_sent() -> None:
    items: Final = [{"value": None, "nested": {"a": None}}, None]
    live: Final = agent(litellm_params={"extra_body": {"items": [{"value": 1}], "kept": 1}})
    stored: Final = _stored(edited(live, {"litellm_params": {"extra_body": {"items": items}}}))
    assert stored["litellm_params"] == {"extra_body": {"items": items, "kept": 1}}


@given(st.dictionaries(st.sampled_from(("a", "b", "c")), st.integers() | st.text(alphabet="xyz"), max_size=3))
def test_proposing_the_current_values_changes_nothing(body: dict[str, object]) -> None:
    live: Final = agent(litellm_params={"extra_body": body, "timeout": 5})
    same: Final = edited(live, {"litellm_params": {"extra_body": body}})
    assert isinstance(same, AgentSnapshot) and same_configuration(same, live)


@pytest.mark.parametrize(("extra", "accepted"), [(-1, True), (0, True), (1, False)])
def test_a_configuration_may_fill_the_limit_exactly(extra: int, accepted: bool) -> None:
    empty: Final = len(canonical_json_bytes(agent(litellm_params={"model": ""})))
    change: Final = {"litellm_params": {"model": "a" * (MAX_CONFIG_BYTES - empty + extra)}}
    result: Final = edited(agent(), change)
    assert isinstance(result, AgentSnapshot) if accepted else _why(result) == ("config_too_large", "change")


@pytest.mark.parametrize(("levels", "accepted"), [(60, True), (65, False), (400, False)])
def test_a_deeply_nested_proposal_is_refused_without_a_recursion_error(levels: int, accepted: bool) -> None:
    nested: Final = reduce(lambda inner, _: {"n": inner}, range(levels), 1)
    assert isinstance(_with_params(extra_body={"root": nested}), AgentSnapshot if accepted else Refused)


A: Final = "https://a.example.com/v1"
B: Final = "https://b.example.com/v1"


@pytest.mark.parametrize(
    ("live", "change"),
    [
        (agent(litellm_params={"api_base": A, "api_key": "k"}), {"litellm_params": {"api_base": B}}),
        (agent(litellm_params={"api_key": "k"}), {"litellm_params": {"api_base": B}}),
        (
            agent(litellm_params={"api_base": A, "extra_body": {"items": [{"any": "secret"}]}}),
            {"litellm_params": {"api_base": B}},
        ),
        (agent(litellm_params={"api_base": A}, static_headers={"X": "h"}), {"litellm_params": {"api_base": B}}),
        (
            agent(agent_card_params=card(A), extra_headers=["X-Token"]),
            {"agent_card_params": {"url": B}, "extra_headers": ["x-token"]},
        ),
        (
            agent(agent_card_params=card(B), litellm_params={"api_base": A, "api_key": "k"}),
            {"litellm_params": {"api_base": None}},
        ),
        (
            agent(
                litellm_params={
                    "api_base": B,
                    "databricks_oauth": {"client_secret": "s", "workspace_url": "https://a.example.com"},
                }
            ),
            {"litellm_params": {"databricks_oauth": {"workspace_url": None}}},
        ),
        (
            agent(litellm_params={"model": "openai/m", "api_key": "k"}),
            {"litellm_params": {"model": "anthropic/m"}},
        ),
        (
            agent(
                agent_card_params=card(B),
                litellm_params={
                    "custom_llm_provider": "langgraph",
                    "model": "langgraph/m",
                    "api_base": A,
                    "api_key": "k",
                },
            ),
            {"litellm_params": {"custom_llm_provider": None}},
        ),
        (
            agent(litellm_params={"api_base": A, "auth_mode": "cp4d", "api_key": "k"}),
            {"litellm_params": {"auth_mode": "ibm_cloud"}},
        ),
    ],
)
def test_a_proposal_cannot_send_an_inherited_credential_somewhere_new(
    live: AgentSnapshot, change: dict[str, object]
) -> None:
    assert _why(edited(live, change))[0] == "invalid_field"


@pytest.mark.parametrize(
    ("live", "change"),
    [
        (
            agent(litellm_params={"api_base": A, "api_key": "k"}),
            {"litellm_params": {"api_base": "https://a.example.com/v2"}},
        ),
        (agent(litellm_params={"api_base": A, "auth_mode": "oauth"}), {"litellm_params": {"api_base": B}}),
        (
            agent(litellm_params={"api_base": A, "api_key": "k"}, static_headers={"X": "h"}, extra_headers=["X-Token"]),
            {
                "litellm_params": {"api_base": B, "api_key": "new"},
                "static_headers": {"X": "new"},
                "extra_headers": None,
            },
        ),
    ],
)
def test_an_agent_can_move_when_its_credentials_do_not_follow(live: AgentSnapshot, change: dict[str, object]) -> None:
    assert isinstance(edited(live, change), AgentSnapshot)


NEEDS_KEY: Final = ("invalid_field", "litellm_params.api_key")
OAUTH: Final = {"client_id": "i", "client_secret": "s"}
ENTRA: Final = {"tenant_id": "t", "client_id": "i", "client_secret": "s"}
AGENTCORE: Final = "agentcore/arn:aws:bedrock-agentcore:us-west-2:888602223428:runtime/agent"


@pytest.mark.parametrize(
    ("live", "params", "url", "refused"),
    [
        (None, {"custom_llm_provider": "langgraph"}, A, True),
        (None, {"custom_llm_provider": "langgraph", "client_secret": "s"}, A, True),
        (None, {"custom_llm_provider": "langgraph", "api_key": "own"}, A, False),
        (None, {"custom_llm_provider": "pydantic_ai_agents"}, A, False),
        (None, {"custom_llm_provider": "databricks", "client_secret": "s"}, A, True),
        (None, {"custom_llm_provider": "databricks", "client_id": "i", "client_secret": "s"}, A, True),
        (None, {"custom_llm_provider": "databricks_agent", "client_secret": "s"}, A, True),
        (None, {"custom_llm_provider": "databricks_agent", "client_id": "i", "client_secret": "s"}, A, False),
        (None, {"custom_llm_provider": "databricks_agent", "databricks_oauth": OAUTH}, A, False),
        (None, {"custom_llm_provider": "bedrock", "model": AGENTCORE}, A, False),
        (None, {"custom_llm_provider": "bedrock", "model": AGENTCORE, "api_base": B}, A, True),
        (None, {"custom_llm_provider": "bedrock", "model": "nova"}, A, True),
        (None, {"custom_llm_provider": "azure_ai", "model": "azure_ai/agents/a", **ENTRA}, A, True),
        (None, ENTRA, A, False),
        (None, {"model": "m"}, A, False),
        ({"custom_llm_provider": "langgraph"}, {"timeout": 5}, A, False),
        ({"custom_llm_provider": "langgraph"}, {}, "https://a.example.com/v2", False),
        ({"custom_llm_provider": "langgraph"}, {}, B, True),
        ({"custom_llm_provider": "langgraph"}, {"api_key": "own"}, B, False),
        ({"custom_llm_provider": "langgraph"}, {"custom_llm_provider": "azure_ai"}, A, True),
        ({"custom_llm_provider": "langgraph", "api_key": "k"}, {"api_key": None}, A, True),
        ({"model": "m"}, {"custom_llm_provider": "langgraph"}, A, True),
    ],
)
def test_the_proxys_own_provider_key_never_goes_somewhere_a_member_chose(
    live: dict[str, object] | None, params: dict[str, object], url: str, refused: bool
) -> None:
    result: Final = (
        _create({"agent_name": "a", "agent_card_params": card(url), "litellm_params": params})
        if live is None
        else edited(
            agent(agent_card_params=card(A), litellm_params=live),
            {"agent_card_params": {"url": url}, "litellm_params": params},
        )
    )
    assert _why(result) == NEEDS_KEY if refused else isinstance(result, AgentSnapshot)
