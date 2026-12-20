import socket
from collections.abc import Callable
from dataclasses import replace
from typing import Final

import pytest

import litellm
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints import agent_destinations
from litellm.proxy.agent_endpoints.agent_destinations import (
    check_destinations,
    check_own_key,
    check_resolution,
    destinations,
)
from litellm.proxy.agent_endpoints.agent_fields import public_url
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
from litellm.proxy.agent_endpoints.change_refusal import Refused
from tests.unit.proxy.agent_endpoints.agent_examples import agent, card

LOGIN: Final = ":".join(("u", "p")) + "@"


def _resolving_to(address: str) -> Callable[..., list[tuple[object, ...]]]:
    """A stand-in for the system's DNS, where every name has this one address."""

    def getaddrinfo(host: str, port: int, *_: object, **__: object) -> list[tuple[object, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    return getaddrinfo


def test_every_destination_is_shown_without_credentials() -> None:
    snapshot: Final = agent(
        agent_card_params=card(
            f"https://{LOGIN}card.example.com/a",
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
        f"https://{LOGIN}example.com/a",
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


@pytest.mark.parametrize(("region", "allowed"), [("us-west-2", True), ("example.com/", False), ("", False)])
def test_an_agentcore_model_cannot_name_a_host_outside_aws(region: str, allowed: bool) -> None:
    def runtime(region: str) -> AgentSnapshot:
        arn: Final = f"arn:aws:bedrock-agentcore:{region}:123456789012:runtime/r"
        return agent(litellm_params={"custom_llm_provider": "bedrock", "model": f"bedrock/agentcore/{arn}"})

    refused: Final = None if allowed else Refused("invalid_field", "Destination not allowed.", "litellm_params.model")
    assert check_destinations(None, runtime(region)) == refused
    assert check_destinations(runtime("eu-west-1"), runtime(region)) == refused
    assert check_destinations(runtime(region), runtime(region)) is None
    already: Final = runtime("example.org/")
    assert (check_destinations(already, runtime(region)) is None) is allowed
    assert check_destinations(already, already) is None


@pytest.mark.parametrize("field", ["aws_bedrock_runtime_endpoint", "aws_sts_endpoint", "sagemaker_base_url"])
def test_an_aws_address_is_held_to_the_same_rules(field: str) -> None:
    def calling(url: str) -> AgentSnapshot:
        params: Final = {"custom_llm_provider": "bedrock", "aws_secret_access_key": "stored", field: url}
        return agent(litellm_params=params)

    live: Final = calling("https://aws.example.com")
    internal: Final = check_destinations(live, calling("http://127.0.0.1:9"))
    elsewhere: Final = check_destinations(live, calling("https://other.example.com"))
    assert (internal and internal.message) == "Destination not allowed."
    assert (elsewhere and elsewhere.message) == "Replace inherited credentials before changing origin."
    assert check_own_key(live, calling("https://other.example.com")) is not None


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


@pytest.mark.parametrize("blank", ["", " ", "\t"])
def test_a_blank_credential_does_not_replace_the_proxys_own(blank: str) -> None:
    url: Final = "https://b.example.com"
    keyed: Final = agent(litellm_params={"custom_llm_provider": "anthropic", "api_base": url, "api_key": blank})
    client: Final = {"client_id": "id", "client_secret": blank, "workspace_url": url}
    signed: Final = agent(litellm_params={"custom_llm_provider": "databricks_agent", "databricks_oauth": client})
    for candidate in (keyed, signed):
        refusal = check_own_key(None, candidate)
        assert (refusal and refusal.message) == "Add the API key for this address."


def test_an_agentcore_key_does_not_follow_the_card_to_another_provider() -> None:
    def served_by(model: str, url: str) -> AgentSnapshot:
        params: Final = {"custom_llm_provider": "bedrock", "api_key": "stored", "model": model}
        return agent(agent_card_params=card(url), litellm_params=params)

    runtime: Final = "bedrock/agentcore/arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/r"
    live: Final = served_by(runtime, "https://card.example.com")
    moved: Final = check_destinations(live, served_by("bedrock/some-model", "https://card.example.com"))
    assert (moved and moved.message) == "Replace inherited credentials before changing origin."
    assert check_destinations(live, served_by(runtime, "https://new-card.example.com")) is None


@pytest.mark.parametrize("provider", ["vertex_ai", "vertex_ai_beta", "gigachat", "watsonx", "a_provider_added_later"])
def test_a_key_the_provider_may_ignore_does_not_open_a_new_address(provider: str) -> None:
    def served_by(url: str, **params: object) -> AgentSnapshot:
        return agent(litellm_params={"custom_llm_provider": provider, "api_base": url, "api_key": "made-up", **params})

    live: Final = served_by("https://a.example.com/v1")
    refused: Final = Refused(
        "invalid_field", "Only an admin can set the address for this provider.", "litellm_params.custom_llm_provider"
    )
    for before in (live, None):
        assert check_own_key(before, served_by("https://b.example.com")) == refused
    assert check_own_key(live, served_by("https://a.example.com/v2", timeout=9)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("address", "allowed"), [("93.184.216.34", True), ("10.0.0.5", False), ("127.0.0.1", False)])
async def test_a_public_name_for_an_internal_address_is_refused(
    monkeypatch: pytest.MonkeyPatch, address: str, allowed: bool
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True, raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", _resolving_to(address))
    live: Final = agent(litellm_params={"api_base": "https://a.example.com"})
    moved: Final = agent(litellm_params={"api_base": "https://b.example.com"})
    refusal: Final = Refused("invalid_field", "Destination not allowed.", "litellm_params.api_base")
    assert await check_resolution(live, moved) == (None if allowed else refusal)
    assert await check_resolution(live, live) is None


@pytest.mark.asyncio
async def test_a_name_that_does_not_resolve_in_time_is_an_outage_and_not_the_authors_mistake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True, raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", _resolving_to("93.184.216.34"))
    monkeypatch.setattr(agent_destinations, "_RESOLVE_SECONDS", 0)
    refused: Final = await check_resolution(None, agent(litellm_params={"api_base": "https://a.example.com"}))
    assert refused == Refused("store_unavailable", "Destination validation unavailable.")
