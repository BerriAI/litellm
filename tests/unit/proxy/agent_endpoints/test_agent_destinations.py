from dataclasses import replace
from typing import Final

import pytest

import litellm
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_destinations import check_destinations, check_own_key, destinations
from litellm.proxy.agent_endpoints.agent_fields import public_url
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
from litellm.proxy.agent_endpoints.change_refusal import Refused
from tests.unit.proxy.agent_endpoints.agent_examples import agent, card


def test_every_destination_is_shown_without_credentials() -> None:
    snapshot: Final = agent(
        agent_card_params=card(
            "https://u:p@card.example.com/a",
            additionalInterfaces=[{"url": "https://unused.example.com/b", "transport": "JSONRPC"}],
            supportedInterfaces=[{"url": "http://127.0.0.1:4000/a2a/id"}],
        ),
        litellm_params={
            "model": "langgraph/https://model.example.com/c",
            "api_base": "https://base.example.com/d",
            "client_id": "id",
            "databricks_oauth": {"client_id": "id"},
        },
    )
    assert {field: public_url(url) for field, url in destinations(snapshot).items()} == {
        "agent_card_params.url": f"https://card.example.com/a?{REDACTED_BY_LITELM_STRING}",
        "litellm_params.api_base": "https://base.example.com/d",
        "litellm_params.workspace_url": "https://base.example.com/d",
        "litellm_params.databricks_oauth.workspace_url": "https://base.example.com/d",
        "litellm_params.model": "https://model.example.com/c",
    }


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/a",
        "https://u:p@example.com/a",
        "http://localhost:8080/a",
        "http://127.0.0.1/a",
        "http://2130706433/a",
        "http://0x7f000001/a",
        "http://10.0.0.1/a",
        "http://169.254.169.254/latest",
        "http://168.63.129.16/metadata",
        "http://192.0.0.1/a",
        "http://224.0.0.1/a",
        "http://[::ffff:127.0.0.1]/a",
        "https://example.com:0/a",
        "https://exa mple.com/a",
        "",
    ],
)
def test_the_proxy_never_calls_an_internal_or_malformed_address(url: str) -> None:
    refused: Final = check_destinations(None, agent(litellm_params={"api_base": url}))
    assert refused == Refused("invalid_field", "Destination not allowed.", "litellm_params.api_base")


def test_an_operator_can_allow_an_internal_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["localhost"], raising=False)
    assert check_destinations(None, agent(litellm_params={"api_base": "http://localhost:9000"})) is None


def test_an_address_nobody_is_changing_stays_allowed() -> None:
    live: Final = agent(agent_card_params=card("http://10.0.0.5/a2a"), litellm_params={"api_key": "k"})
    described: Final = replace(live, agent_card_params=card("http://10.0.0.5/a2a", description="d"))
    assert check_destinations(live, described) is None


@pytest.mark.parametrize(
    ("live", "candidate", "refused"),
    [
        ({"api_key": "k"}, {"api_key": "k"}, "litellm_params.api_base"),
        ({"api_key": "k"}, {"api_key": "new"}, None),
        ({}, {}, None),
    ],
)
def test_a_credential_stays_with_the_address_it_was_given_for(
    live: dict[str, object], candidate: dict[str, object], refused: str | None
) -> None:
    before: Final = agent(litellm_params={"api_base": "https://a.example.com", **live})
    after: Final = agent(litellm_params={"api_base": "https://b.example.com", **candidate})
    refusal: Final = check_destinations(before, after)
    assert (None if refusal is None else refusal.field) == refused


def test_the_proxys_own_provider_key_goes_only_where_it_already_went() -> None:
    def served_by(url: str, **params: object) -> AgentSnapshot:
        return agent(agent_card_params=card(url), litellm_params={"custom_llm_provider": "langgraph", **params})

    live: Final = served_by("https://a.example.com/v1")
    assert check_own_key(live, served_by("https://a.example.com/v2")) is None
    assert check_own_key(live, served_by("https://b.example.com", api_key="own")) is None
    for before in (live, None):
        refusal = check_own_key(before, served_by("https://b.example.com"))
        assert refusal == Refused("invalid_field", "Add the API key for this address.", "litellm_params.api_key")
