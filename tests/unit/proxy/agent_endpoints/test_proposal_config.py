import json
import tracemalloc
from collections.abc import Callable, Mapping
from functools import reduce
from importlib.resources import files
from itertools import chain
from typing import Final

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import litellm
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_destinations import refused_address
from litellm.proxy.agent_endpoints.agent_fields import PARAMS
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, canonical_json_bytes, same_configuration
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.proposal_config import proposed
from tests.unit.proxy.agent_endpoints.agent_examples import agent, agents, card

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


PROXY: Final = "https://proxy.example.com"
# The contract's limit on what one version may hold.
LIMIT: Final = 262_144


@pytest.fixture(autouse=True)
def _no_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Addresses are checked by their spelling here. ``test_agent_destinations`` covers what they resolve to."""
    monkeypatch.setattr(litellm, "user_url_validation", False, raising=False)


def edited(live: AgentSnapshot, change: Mapping[str, object]) -> AgentSnapshot | Refused:
    return proposed(live, change, agent_id="agent-id", proxy_url=PROXY)


def _create(change: Mapping[str, object]) -> AgentSnapshot | Refused:
    return proposed(None, change, agent_id="new-id", proxy_url=PROXY)


async def _submitted(live: AgentSnapshot | None, change: Mapping[str, object]) -> AgentSnapshot | Refused:
    """What proposing ``change`` answers: the settings rules, then the address rules."""
    candidate: Final = _create(change) if live is None else edited(live, change)
    if isinstance(candidate, Refused):
        return candidate
    return await refused_address(live, candidate) or candidate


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
    fields: Final = chain.from_iterable(form["credential_fields"] for form in forms)
    asked: Final = {field["key"] for field in fields if field["include_in_litellm_params"]}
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


def test_a_marker_keeps_the_value_it_stands_for_and_nothing_else() -> None:
    live: Final = agent(
        litellm_params={"model": "m", "api_key": "k", "extra_body": {"nested": {"token": "t"}, "list": ["a", "b"]}},
        static_headers={"X": "h"},
    )
    as_read: Final = {
        "litellm_params": {
            "model": "m",
            "api_key": MARKER,
            "extra_body": {"nested": {"token": MARKER}, "list": MARKER},
        },
        "static_headers": {"X": MARKER},
    }
    kept: Final = edited(live, as_read)
    assert isinstance(kept, AgentSnapshot) and same_configuration(kept, live)
    for change in (
        {"static_headers": {"X-Missing": MARKER}},
        {"litellm_params": {"api_base": f"https://a.example.com/?{MARKER}"}},
        {"litellm_params": {"client_secret": MARKER}},
    ):
        assert _why(edited(live, change))[0] == "invalid_field"
    assert _why(_with_params(api_key=MARKER)) == ("invalid_field", "litellm_params.api_key")


@given(st.dictionaries(st.sampled_from(("a", "b", "c")), st.integers() | st.text(alphabet="xyz"), max_size=3))
def test_proposing_the_current_values_changes_nothing(body: dict[str, object]) -> None:
    live: Final = agent(litellm_params={"extra_body": body, "timeout": 5})
    same: Final = edited(live, {"litellm_params": {"extra_body": body}})
    assert isinstance(same, AgentSnapshot) and same_configuration(same, live)


_WIDE_LIST: Final = [1] * 40_000
_LONG: Final = "k" * 100_000


@pytest.mark.parametrize(
    "change",
    [
        {"litellm_params": {"extra_body": {_LONG: _WIDE_LIST}}},
        {"litellm_params": {"extra_body": {_LONG: {str(i): 1 for i in range(10_000)}}}},
        {"litellm_params": {"extra_body": {"k" * 480: {str(i): 1 for i in range(20_000)}}}},
        {"agent_card_params": {"skills": [{"id": "s", "security": [{_LONG: _WIDE_LIST}]}]}},
        {"agent_card_params": {"security": [{_LONG: _WIDE_LIST}]}},
        {"static_headers": {_LONG: _WIDE_LIST}},
        {_LONG: _WIDE_LIST},
    ],
    ids=["list", "object", "many", "skill", "card", "headers", "top"],
)
@pytest.mark.parametrize("live", [agent(), None], ids=["existing", "new"])
def test_a_long_name_around_many_values_is_refused_before_it_is_repeated(
    live: AgentSnapshot | None, change: Mapping[str, object]
) -> None:
    edited(live, {"litellm_params": {"model": "m"}})
    tracemalloc.start()
    try:
        assert _why(edited(live, change)) == ("config_too_large", "change")
        assert tracemalloc.get_traced_memory()[1] < 30_000_000
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(("longer", "accepted"), [(0, True), (1, False)])
def test_the_full_names_in_a_change_add_up_to_at_most_1_mib(longer: int, accepted: bool) -> None:
    # Each full name counts with one character before it: ".litellm_params", ".litellm_params.extra_body", and so on.
    outer: Final = len(".litellm_params") + len(".litellm_params.extra_body")
    each: Final = len(".litellm_params.extra_body.")
    names: Final = (1_048_576 - outer) // 16
    rest: Final = 1_048_576 - outer - 15 * names
    body: Final = {str(i % 10) + chr(97 + i) + "k" * (names - each - 2): 1 for i in range(15)}
    last: Final = {"z" * (rest - each + longer): 1}
    found: Final = edited(agent(), {"litellm_params": {"extra_body": {**body, **last}}})
    # The names alone are over 256 KiB, so an accepted total is refused for the size of the configuration instead.
    message: Final = found.message if isinstance(found, Refused) else ""
    assert ("256 KiB" in message) is accepted


@pytest.mark.parametrize("value", ["new", None])
def test_a_header_stored_in_two_spellings_cannot_be_changed_by_halves(value: str | None) -> None:
    stored: Final = {"X-Key": "one", "x-key": "two", "X-Other": "three"}
    live: Final = agent(static_headers=stored, litellm_params={"extra_headers": stored})
    assert _why(edited(live, {"static_headers": {"X-Key": value}})) == ("invalid_field", "static_headers")
    params: Final = {"litellm_params": {"extra_headers": {"x-key": value}}}
    assert _why(edited(live, params)) == ("invalid_field", "litellm_params.extra_headers")
    assert isinstance(edited(live, {"static_headers": {"x-other": value}}), AgentSnapshot)


def test_a_marker_cannot_ask_for_the_name_of_a_forwarded_header() -> None:
    live: Final = agent(extra_headers=["X-Hidden-Name"])
    refused: Final = edited(live, {"extra_headers": [REDACTED_BY_LITELM_STRING, "x-mine"]})
    assert _why(refused) == ("invalid_field", "extra_headers[0]")


def test_a_refusal_deep_inside_a_change_spells_out_the_whole_path() -> None:
    refused: Final = _with_params(extra_body={"a": [{"b": [1, "os.environ/X"]}]})
    assert _why(refused) == ("invalid_field", "litellm_params.extra_body.a[0].b[1]")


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
            agent(litellm_params={"custom_llm_provider": "openai", "model": "m", "api_key": "k"}),
            {"litellm_params": {"custom_llm_provider": "anthropic"}},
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
async def test_a_proposal_cannot_send_an_inherited_credential_somewhere_new(
    live: AgentSnapshot, change: dict[str, object]
) -> None:
    assert _why(await _submitted(live, change))[0] == "invalid_field"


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
async def test_an_agent_can_move_when_its_credentials_do_not_follow(
    live: AgentSnapshot, change: dict[str, object]
) -> None:
    assert isinstance(await _submitted(live, change), AgentSnapshot)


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
        # The proxy's AWS sign-in would call a runtime that the member named.
        (None, {"custom_llm_provider": "bedrock", "model": AGENTCORE}, A, True),
        (None, {"custom_llm_provider": "bedrock", "model": AGENTCORE, "api_key": "own"}, A, False),
        (None, {"custom_llm_provider": "bedrock", "model": AGENTCORE, "api_base": B}, A, True),
        (None, {"custom_llm_provider": "bedrock", "model": "nova"}, A, True),
        (None, {"custom_llm_provider": "azure_ai", "model": "azure_ai/agents/a", **ENTRA}, A, True),
        (None, ENTRA, A, False),
        (None, {"model": "m"}, A, False),
        ({"custom_llm_provider": "langgraph"}, {"timeout": 5}, A, False),
        ({"custom_llm_provider": "langgraph"}, {}, "https://a.example.com/v2", True),
        ({"custom_llm_provider": "langgraph"}, {}, B, True),
        ({"custom_llm_provider": "langgraph"}, {"api_key": "own"}, B, False),
        ({"custom_llm_provider": "langgraph"}, {"custom_llm_provider": "azure_ai"}, A, True),
        ({"custom_llm_provider": "langgraph", "api_key": "k"}, {"api_key": None}, A, True),
        ({"model": "m"}, {"custom_llm_provider": "langgraph"}, A, True),
    ],
)
async def test_the_proxys_own_provider_key_never_goes_somewhere_a_member_chose(
    live: dict[str, object] | None, params: dict[str, object], url: str, refused: bool
) -> None:
    result: Final = (
        await _submitted(None, {"agent_name": "a", "agent_card_params": card(url), "litellm_params": params})
        if live is None
        else await _submitted(
            agent(agent_card_params=card(A), litellm_params=live),
            {"agent_card_params": {"url": url}, "litellm_params": params},
        )
    )
    assert _why(result) == NEEDS_KEY if refused else isinstance(result, AgentSnapshot)


# The rows of the change contract that no database is needed for.


def _current() -> AgentSnapshot:
    return agent(
        agent_card_params=card(),
        litellm_params={"model": "m", "api_key": "stored", "extra_body": {"password": "stored"}},
        static_headers={"X-Protected": "stored"},
    )


_SUPPLIED: Final = {
    "kill_switch": None,
    "enabled": False,
    "execution_mode": "autonomous",
    "identity_managed": False,
    "identity": None,
    "access_group_ids": [],
    "agent_access_groups": [],
    "object_permission": {},
    "object_permission_id": "",
    "rpm_limit": 0,
    "tpm_limit": 0,
    "session_rpm_limit": 0,
    "session_tpm_limit": 0,
    "version": 0,
    "spend": 0,
    "agent_id": "chosen",
    "created_by": "",
    "updated_by": "",
}


@pytest.mark.parametrize("field", _SUPPLIED)
def test_no_change_may_supply_an_admins_field(field: str) -> None:
    supplied: Final = {field: _SUPPLIED[field]}
    refused: Final = ("forbidden_field", field)
    assert _why(edited(_current(), {"agent_card_params": {"description": "d"}, **supplied})) == refused
    assert _why(_create({"agent_name": "a", **supplied})) == refused


def test_only_a_new_agent_is_named_by_its_author() -> None:
    assert isinstance(_create({"agent_name": "chosen"}), AgentSnapshot)
    assert _why(edited(_current(), {"agent_name": "chosen"})) == ("forbidden_field", "agent_name")


@pytest.mark.parametrize("create", [True, False])
@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"litellm_params": {"api_base": "os.environ/AGENT_URL"}}, ("invalid_field", "litellm_params.api_base")),
        ({"unheard_of": 1}, ("invalid_field", "unheard_of")),
    ],
    ids=["environment_ref", "unknown_field"],
)
def test_a_reference_or_an_unknown_field_is_refused(
    create: bool, change: dict[str, object], refusal: tuple[str, str]
) -> None:
    named: Final = {"agent_name": "a", **change}
    assert _why(_create(named) if create else edited(_current(), change)) == refusal


@pytest.mark.parametrize("create", [True, False])
async def test_an_invalid_url_is_refused(create: bool) -> None:
    change: Final = {"litellm_params": {"api_base": "ftp://example.org/agent", "api_key": "own"}}
    live: Final = None if create else _current()
    named: Final = {"agent_name": "a", **change} if create else change
    assert _why(await _submitted(live, named)) == ("invalid_field", "litellm_params.api_base")


def test_a_marker_on_an_edit_keeps_the_key_and_on_a_new_agent_is_refused() -> None:
    change: Final = {"litellm_params": {"api_key": MARKER}}
    kept: Final = _stored(edited(_current(), change))["litellm_params"]
    assert isinstance(kept, dict) and kept["api_key"] == "stored"
    assert _why(_create({"agent_name": "a", **change})) == ("invalid_field", "litellm_params.api_key")
    unresolved: Final = edited(_current(), {"litellm_params": {"client_secret": MARKER}})
    assert _why(unresolved) == ("invalid_field", "litellm_params.client_secret")


@pytest.mark.parametrize("cost", [0, 0.125])
def test_a_zero_or_fractional_cost_is_kept(cost: float) -> None:
    change: Final = {"litellm_params": {"cost_per_query": cost}}
    for result in (edited(_current(), change), _create({"agent_name": "a", **change})):
        params = _stored(result)["litellm_params"]
        assert isinstance(params, dict) and params["cost_per_query"] == cost


def test_adding_a_header_keeps_the_ones_already_there() -> None:
    stored: Final = _stored(edited(_current(), {"static_headers": {"X-Added": "public"}}))
    assert stored["static_headers"] == {"X-Protected": "stored", "X-Added": "public"}


def test_an_agent_without_a_card_has_no_description_to_change() -> None:
    cardless: Final = agent(agent_card_params={})
    change: Final = {"agent_card_params": {"description": "d"}}
    assert _why(edited(cardless, change)) == ("invalid_field", "agent_card_params")


def test_a_new_agent_must_be_named() -> None:
    assert _why(_create({"agent_card_params": card()})) == ("invalid_field", "agent_name")


def test_a_new_agent_with_no_provider_settings_stores_an_empty_object() -> None:
    assert _stored(_create({"agent_name": "a"}))["litellm_params"] == {}


@pytest.mark.parametrize("create", [True, False])
def test_the_limit_counts_the_agent_as_it_will_be_stored(create: bool) -> None:
    def sized(length: int) -> AgentSnapshot | Refused:
        change = {"litellm_params": {"model": "a" * length}}
        return _create({"agent_name": "a", **change}) if create else edited(_current(), change)

    spare: Final = LIMIT - len(canonical_json_bytes(sized(0)))
    assert len(canonical_json_bytes(sized(spare - 1))) == LIMIT - 1
    assert len(canonical_json_bytes(sized(spare))) == LIMIT
    assert _why(sized(spare + 1)) == ("config_too_large", "change")


@pytest.mark.parametrize(("extra", "accepted"), [(-1, True), (0, True), (1, False)])
def test_a_configuration_may_fill_the_limit_exactly(extra: int, accepted: bool) -> None:
    empty: Final = len(canonical_json_bytes(agent(litellm_params={"model": ""})))
    change: Final = {"litellm_params": {"model": "a" * (LIMIT - empty + extra)}}
    result: Final = edited(agent(), change)
    assert isinstance(result, AgentSnapshot) if accepted else _why(result) == ("config_too_large", "change")


@pytest.mark.parametrize(("levels", "accepted"), [(62, True), (63, False), (400, False)])
def test_a_deeply_nested_proposal_is_refused_without_a_recursion_error(levels: int, accepted: bool) -> None:
    nested: Final = reduce(lambda inner, _: {"n": inner}, range(levels), 1)
    assert isinstance(_with_params(extra_body={"root": nested}), AgentSnapshot if accepted else Refused)


@pytest.mark.parametrize("shape", [lambda inner: {"n": inner}, lambda inner: [inner]], ids=["objects", "lists"])
def test_depth_costs_no_stack(shape: Callable[[object], object]) -> None:
    nested: Final = reduce(lambda inner, _: shape(inner), range(100_000), 1)
    extensions: Final = card(capabilities={"extensions": [{"uri": "u", "params": {"deep": nested}}]})
    for result in (
        _with_params(extra_body={"root": nested}),
        _create({"agent_name": "a", "agent_card_params": extensions}),
        edited(_current(), {"static_headers": {"X": nested}}),
    ):
        assert _why(result)[0] == "config_too_large"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 10**5000, "\ud800"], ids=["nan", "inf", "int", "half"])
def test_what_json_cannot_write_is_refused(value: object) -> None:
    for change in ({"litellm_params": {"extra_body": {"v": value}}}, {"static_headers": {"X": value}}):
        assert _why(edited(_current(), change))[0] == "invalid_field"
        assert _why(_create({"agent_name": "a", **change}))[0] == "invalid_field"
    assert _why(_create({"agent_name": "\ud800"})) == ("invalid_field", "agent_name")
    refused: Final = edited(_current(), {"\ud800": 1})
    assert isinstance(refused, Refused) and json.dumps(dict(refused.detail), ensure_ascii=False).encode()


_EDITABLE: Final = ("agent_card_params", "litellm_params", "static_headers", "extra_headers")
_names: Final = st.sampled_from(
    (*_EDITABLE, *PARAMS, *_SUPPLIED, "agent_name", "description", "url", "skills", "X-Added", "a", "\ud800", "")
)
_scalars: Final = (
    st.none()
    | st.booleans()
    | st.integers(-1, 3)
    | st.floats()
    | st.text(st.characters(exclude_categories=()), max_size=4)
    | st.sampled_from((MARKER, "os.environ/X", "https://a.example.com", "0.3", 10**400))
)
_values: Final = st.recursive(
    _scalars, lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_names, inner, max_size=3), max_leaves=12
)
_params: Final = st.dictionaries(st.sampled_from((*PARAMS, "identity", "is_public", "unlisted")), _values, max_size=3)
_changes: Final = st.fixed_dictionaries(
    {},
    optional={
        "agent_name": _values,
        "agent_card_params": st.just(card())
        | st.fixed_dictionaries({}, optional={"description": _values, "url": _values, "skills": _values}),
        "litellm_params": st.none() | _params,
        "static_headers": st.none() | st.dictionaries(_names, st.none() | st.text(max_size=3), max_size=2),
        "extra_headers": st.none() | st.lists(st.text(max_size=3), max_size=2),
    },
) | st.dictionaries(_names, _values, max_size=3)


# The first draws of a recursive strategy are slow to generate.
_SLOW_DRAWS: Final = settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)


@_SLOW_DRAWS
@given(live=st.none() | agents, change=_changes)
def test_any_change_is_answered(live: AgentSnapshot | None, change: dict[str, object]) -> None:
    result: Final = _create(change) if live is None else edited(live, change)
    if isinstance(result, Refused):
        assert json.dumps(dict(result.detail), ensure_ascii=False).encode()
    else:
        assert len(canonical_json_bytes(result)) <= LIMIT


@_SLOW_DRAWS
@given(live=agents, change=_changes)
def test_what_a_change_does_not_name_stays_byte_for_byte(live: AgentSnapshot, change: dict[str, object]) -> None:
    result: Final = edited(live, change)
    if isinstance(result, Refused):
        return
    before: Final = live.normalized().columns()
    after: Final = result.columns()
    for column in before.keys() - (change.keys() & set(_EDITABLE)):
        assert canonical_json_bytes(after[column]) == canonical_json_bytes(before[column]), column
    given_params: Final = change.get("litellm_params", {})
    if isinstance(given_params, dict):
        old, new = before["litellm_params"] or {}, after["litellm_params"] or {}
        assert isinstance(old, Mapping) and isinstance(new, Mapping)
        for name in (old.keys() | new.keys()) - given_params.keys():
            assert canonical_json_bytes(new[name]) == canonical_json_bytes(old[name]), name


_REQUIRED: Final = ("name", "description", "url", "version", "capabilities", "defaultInputModes")
_INTERFACE: Final = {"url": "https://a.example.com", "protocolVersion": "1.0", "protocolBinding": "JSONRPC"}


def test_a_new_card_needs_no_more_than_the_required_settings_and_keeps_its_name() -> None:
    required: Final = {name: card()[name] for name in (*_REQUIRED, "defaultOutputModes", "skills")}
    interfaces: Final = [{**_INTERFACE, "tenant": "t"}]
    result: Final = _create(
        {
            "agent_name": "a",
            "agent_card_params": {**required, "supportedInterfaces": interfaces},
            "litellm_params": None,
        }
    )
    served: Final = _stored(result)["agent_card_params"]
    assert isinstance(served, dict)
    assert served["name"] == required["name"] != "a"


@pytest.mark.parametrize(
    "interface", [{"protocolVersion": "1.0"}, {"url": 7}, {**_INTERFACE, "bogus": "b"}], ids=["no-url", "url", "key"]
)
def test_an_interface_is_an_address_and_how_to_speak_to_it(interface: dict[str, object]) -> None:
    result: Final = _create({"agent_name": "a", "agent_card_params": card(supportedInterfaces=[interface])})
    assert _why(result) == ("invalid_field", "agent_card_params.supportedInterfaces")


def test_the_card_of_an_agent_cannot_be_removed() -> None:
    assert _why(edited(agent(), {"agent_card_params": None})) == ("invalid_field", "agent_card_params")


def test_an_edit_that_leaves_provider_settings_alone_keeps_an_admins() -> None:
    live: Final = agent(litellm_params={"is_public": True})
    assert _stored(edited(live, {"static_headers": {"X": "v"}}))["litellm_params"] == {"is_public": True}


def test_a_mistake_inside_a_list_is_named_by_its_place_and_nothing_stored_fills_it_in() -> None:
    skill: Final = {"id": "s", "name": "n", "description": "d", "tags": ["t"], "examples": ["e"]}
    live: Final = agent(agent_card_params=card(skills=[skill]))
    bad: Final = [skill, {**skill, "tags": ["os.environ/SECRET"]}]
    assert _why(edited(live, {"agent_card_params": {"skills": bad}})) == (
        "invalid_field",
        "agent_card_params.skills[1].tags[0]",
    )
    shorter: Final = {name: value for name, value in skill.items() if name != "examples"}
    stored: Final = _stored(edited(live, {"agent_card_params": {"skills": [shorter]}}))["agent_card_params"]
    assert isinstance(stored, dict)
    assert stored["skills"] == [shorter]
