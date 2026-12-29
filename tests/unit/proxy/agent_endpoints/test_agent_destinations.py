import asyncio
import socket
from collections.abc import Iterator, Mapping
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv6Address
from threading import Thread
from types import MappingProxyType
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

import litellm
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints import agent_destinations
from litellm.proxy.agent_endpoints.agent_destinations import destinations, refused_address
from litellm.llms.a2a.common_utils import resolve_a2a_hop_auth_header
from litellm.proxy.agent_endpoints.agent_fields import public_url
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.types.agents import AgentResponse
from tests.unit.proxy.agent_endpoints.agent_examples import SECRET, agent, agents, card

LOGIN: Final = ":".join(("u", "p")) + "@"
PUBLIC: Final = "93.184.216.34"
_NAMES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "localhost": ("127.0.0.1",),
        "public-twice.example.com": (PUBLIC, "2606:4700:4700::1111"),
        "public-then-private.example.com": (PUBLIC, "10.0.0.5"),
        "private-then-public.example.com": ("10.0.0.5", PUBLIC),
        "public-then-metadata.example.com": (PUBLIC, "169.254.169.254"),
        "mapped.example.com": ("::ffff:10.0.0.5",),
        "nat64.example.com": ("64:ff9b::a9fe:a9fe",),
        "link-local.example.com": ("fe80::1",),
        "unique-local.example.com": ("fd00:ec2::254",),
        "unknown.example.com": (),
    }
)


def _dns(host: str, port: int, *_: object, **__: object) -> list[tuple[object, ...]]:
    """A stand-in for the system's DNS. A name it does not list has one public address."""
    addresses: Final = _NAMES.get(host.encode("idna").decode(), (PUBLIC,))
    if not addresses:
        raise socket.gaierror("Name or service not known")
    return [
        (socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
        for address in addresses
    ]


@pytest.fixture(autouse=True, scope="module")
def _network() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket, "getaddrinfo", _dns)
        patch.setattr(litellm, "user_url_validation", True, raising=False)
        patch.setattr(litellm, "user_url_allowed_hosts", [], raising=False)
        yield


# Every field that can hold an address the proxy calls, and an agent holding one there.
def _holding(field: str, url: str) -> AgentSnapshot:
    match field.split("."):
        case ["agent_card_params", "url"]:
            return agent(agent_card_params=card(url))
        case ["litellm_params", "model"]:
            return agent(litellm_params={"model": f"langgraph/{url}"})
        case ["litellm_params", "databricks_oauth", name]:
            return agent(litellm_params={"databricks_oauth": {name: url}})
        case [_, name]:
            return agent(litellm_params={name: url})
        case _:
            raise AssertionError(field)


_AGENTCORE_MODEL: Final = "bedrock/agentcore/arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/r"
_FIELDS: Final = (
    "agent_card_params.url",
    "litellm_params.api_base",
    "litellm_params.base_url",
    "litellm_params.cp4d_host",
    "litellm_params.aws_bedrock_runtime_endpoint",
    "litellm_params.aws_sts_endpoint",
    "litellm_params.sagemaker_base_url",
    "litellm_params.workspace_url",
    "litellm_params.databricks_oauth.workspace_url",
    "litellm_params.model",
)


def _not_allowed(field: str) -> Refused:
    return Refused("invalid_field", "Destination not allowed.", field)


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/a",
        "http://[::ffff:169.254.169.254]/latest",
        f"https://{LOGIN}a.example.com",
        "ftp://a.example.com/a",
        "https://public-then-private.example.com",
    ],
    ids=["loopback", "mapped-metadata", "user-info", "scheme", "resolves-inside"],
)
async def test_every_field_that_holds_an_address_is_checked(field: str, url: str) -> None:
    assert await refused_address(None, _holding(field, url)) == _not_allowed(field)


@pytest.mark.parametrize("field", _FIELDS)
async def test_every_field_that_holds_an_address_takes_a_public_one(field: str) -> None:
    assert await refused_address(None, _holding(field, "https://public-twice.example.com/a")) is None


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/a",
        "file:///etc/passwd",
        "gopher://example.com/a",
        "unix:///var/run/docker.sock",
        "ws://example.com/a",
        "javascript:alert(1)",
        f"https://{LOGIN}example.com/a",
        "https://:password@example.com/a",
        "https://@example.com/a",
        "http://localhost:8080/a",
        "http://LOCALHOST./a",
        "http://api.localhost/a",
        "http://127.0.0.1/a",
        "http://127.1/a",
        "http://0/a",
        "http://2130706433/a",
        "http://0x7f000001/a",
        "http://0177.0.0.1/a",
        "http://10.0.0.1/a",
        "http://100.100.100.200/a",
        "http://169.254.169.254/latest",
        "http://168.63.129.16/metadata",
        "http://192.0.0.1/a",
        "http://224.0.0.1/a",
        "http://[::1]/a",
        "http://[0:0:0:0:0:0:0:1]/a",
        "http://[::]/a",
        "http://[::127.0.0.1]/a",
        "http://[::ffff:127.0.0.1]/a",
        "http://[::ffff:7f00:1]/a",
        "http://[::ffff:a9fe:a9fe]/latest",
        "http://[64:ff9b::a9fe:a9fe]/latest",
        "http://[2002:7f00:1::]/a",
        "http://[fd00:ec2::254]/latest",
        "http://[fe80::1%25eth0]/a",
        "http://[::1/a",
        "https://example.com:0/a",
        "https://example.com:65536/a",
        "https://example.com:http/a",
        "https://exa mple.com/a",
        "https://example.com\\@10.0.0.1/a",
        "https://example.com\t/a",
        "https://example.com/a\x00",
        "",
        "//example.com/a",
        "example.com/a",
        "http:/example.com/a",
        "os.environ/OPENAI_API_BASE",
        "oidc/google/a",
        "https://mapped.example.com",
        "https://nat64.example.com",
        "https://link-local.example.com",
        "https://unique-local.example.com",
        "https://private-then-public.example.com",
        "https://public-then-metadata.example.com",
        "https://unknown.example.com",
        "https://\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54/a",
    ],
)
async def test_the_proxy_never_calls_an_internal_or_malformed_address(url: str) -> None:
    refused: Final = await refused_address(None, _holding("litellm_params.api_base", url))
    assert refused == _not_allowed("litellm_params.api_base")


_INSIDE_V4: Final = st.one_of(
    *(
        st.ip_addresses(v=4, network=network)
        for network in ("0.0.0.0/8", "10.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.168.0.0/16")
    )
)


def _spellings(address: IPv4Address) -> tuple[str, ...]:
    number: Final = int(address)
    return (
        str(address),
        str(number),
        hex(number),
        f"[{IPv6Address(0xFFFF_0000_0000 + number)}]",
        f"[::ffff:{address}]",
        f"[{IPv6Address((0x0064_FF9B << 96) + number)}]",
        f"[{IPv6Address((0x2002 << 112) + (number << 80))}]",
    )


@given(
    field=st.sampled_from(_FIELDS),
    host=_INSIDE_V4.flatmap(lambda address: st.sampled_from(_spellings(address)))
    | st.ip_addresses(v=6, network="fc00::/7").map(lambda address: f"[{address}]"),
    scheme=st.sampled_from(("http", "https", "HTTPS")),
)
def test_no_spelling_of_an_internal_address_is_called(field: str, host: str, scheme: str) -> None:
    candidate: Final = _holding(field, f"{scheme}://{host}/a")
    assert asyncio.run(refused_address(None, candidate)) == _not_allowed(field)


@given(live=st.none() | agents, candidate=agents)
def test_a_refusal_never_repeats_a_secret_or_an_address(live: AgentSnapshot | None, candidate: AgentSnapshot) -> None:
    refused: Final = asyncio.run(refused_address(live, candidate))
    assert refused is None or (SECRET not in repr(refused) and "://" not in repr(refused))


@given(snapshot=agents)
def test_an_agent_that_does_not_change_is_never_refused(snapshot: AgentSnapshot) -> None:
    assert asyncio.run(refused_address(snapshot, snapshot)) is None


_MOVED_FROM: Final = "https://a.example.com/v1"
_MOVED_TO: Final = "https://b.example.com/v1"
_INHERITED: Final = Refused(
    "invalid_field",
    "This changes where the agent is called or whose account it uses. "
    "Enter each of its credentials again and forward no caller headers.",
    "litellm_params.api_base",
)


def _nested(depth: int) -> object:
    value: object = "stored"
    for _ in range(depth):
        value = [{"key": value}]
    return value


@pytest.mark.parametrize(
    "columns",
    [
        {"litellm_params": {"api_key": "stored"}},
        {"litellm_params": {"api_key": "os.environ/OPENAI_API_KEY"}},
        {"litellm_params": {"client_secret": "stored"}},
        {"litellm_params": {"aws_access_key_id": "stored"}},
        {"litellm_params": {"aws_secret_access_key": "stored"}},
        {"litellm_params": {"aws_session_token": "stored"}},
        {"litellm_params": {"databricks_oauth": {"client_secret": "stored"}}},
        {"litellm_params": {"extra_headers": {"Authorization": "stored"}}},
        {"litellm_params": {"extra_body": {"a": [1, {"b": ["stored"]}]}}},
        {"litellm_params": {"extra_body": _nested(40)}},
        {"litellm_params": {"custom_inputs": ["stored"]}},
        {"litellm_params": {"a_setting_nobody_has_listed": "stored"}},
        {"static_headers": {"Authorization": "stored"}},
        {"extra_headers": ["Authorization"]},
        {"agent_card_params": card("https://card.example.com/?key=stored")},
        {"agent_card_params": card(f"https://{LOGIN}card.example.com")},
    ],
    ids=lambda columns: str(columns)[:60],
)
async def test_a_credential_anywhere_in_the_agent_does_not_follow_it_to_another_origin(
    columns: dict[str, object],
) -> None:
    def served_by(url: str) -> AgentSnapshot:
        params: Final = columns.get("litellm_params", {})
        assert isinstance(params, dict)
        return agent(**{**columns, "litellm_params": {**params, "api_base": url}})

    assert await refused_address(served_by(_MOVED_FROM), served_by(_MOVED_TO)) == _INHERITED
    # A secret the agent only names is the proxy's own, which stays with the exact address it was used at.
    named: Final = "os.environ/" in str(columns)
    assert (await refused_address(served_by(_MOVED_FROM), served_by(_MOVED_FROM + "/b")) is None) is not named


@pytest.mark.parametrize(
    "columns",
    [
        {},
        {"litellm_params": {"model": "m", "timeout": 3}},
        {"litellm_params": {"identity": {"tenant_id": "stored"}}},
        {"kill_switch": {"url": "http://10.0.0.1/stop", "token": "stored"}},
        {"agent_card_params": card("https://card.example.com", a_field_nobody_has_listed="stored")},
        {"agent_card_params": card("https://card.example.com", description="https://docs.example.com/?page=1")},
    ],
    ids=["nothing", "readable", "identity", "kill-switch", "card-text", "card-link"],
)
async def test_what_the_proxy_does_not_send_does_not_hold_an_address_in_place(columns: dict[str, object]) -> None:
    def served_by(url: str) -> AgentSnapshot:
        params: Final = columns.get("litellm_params", {})
        assert isinstance(params, dict)
        return agent(**{**columns, "litellm_params": {**params, "api_base": url}})

    assert await refused_address(served_by(_MOVED_FROM), served_by(_MOVED_TO)) is None


@pytest.mark.parametrize(
    ("url", "same_origin"),
    [
        ("https://A.EXAMPLE.COM/v2", True),
        ("https://a.example.com./v2", True),
        ("https://a.example.com:443/v2", True),
        ("http://a.example.com/v1", False),
        ("https://a.example.com:444/v1", False),
        ("https://a.example.com.evil.example.com/v1", False),
        ("https://evil.example.com/a.example.com", False),
        ("https://evil.example.com/?@a.example.com", False),
    ],
)
async def test_an_origin_is_a_scheme_a_host_and_a_port(url: str, same_origin: bool) -> None:
    def served_by(url: str) -> AgentSnapshot:
        return agent(litellm_params={"api_base": url, "api_key": "stored"})

    assert await refused_address(served_by(_MOVED_FROM), served_by(url)) == (None if same_origin else _INHERITED)


def test_every_destination_is_listed_by_the_field_holding_it() -> None:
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


@pytest.mark.parametrize("name", ["client_id", "client_secret"])
def test_either_half_of_a_client_makes_the_base_address_its_workspace(name: str) -> None:
    found: Final = destinations(agent(litellm_params={"api_base": _MOVED_FROM, name: "stored"}))
    assert found["litellm_params.workspace_url"] == _MOVED_FROM


@pytest.mark.parametrize("value", [None, 7, ["http://127.0.0.1"], {"url": "http://127.0.0.1"}])
def test_only_text_is_an_address(value: object) -> None:
    assert destinations(agent(litellm_params={"api_base": value})) == {}


@pytest.mark.parametrize(("region", "allowed"), [("us-west-2", True), ("example.com/", False), ("", False)])
async def test_an_agentcore_model_cannot_name_a_host_outside_aws(region: str, allowed: bool) -> None:
    def runtime(region: str) -> AgentSnapshot:
        arn: Final = f"arn:aws:bedrock-agentcore:{region}:123456789012:runtime/r"
        model: Final = f"bedrock/agentcore/{arn}"
        return agent(litellm_params={"custom_llm_provider": "bedrock", "model": model, "api_key": f"key for {region}"})

    refused: Final = None if allowed else _not_allowed("litellm_params.model")
    assert await refused_address(None, runtime(region)) == refused
    assert await refused_address(runtime("eu-west-1"), runtime(region)) == refused
    assert await refused_address(runtime(region), runtime(region)) is None
    already: Final = runtime("example.org/")
    assert (await refused_address(already, runtime(region)) is None) is allowed
    assert await refused_address(already, already) is None


@pytest.mark.parametrize("field", ["aws_bedrock_runtime_endpoint", "aws_sts_endpoint", "sagemaker_base_url"])
async def test_an_aws_address_keeps_its_credentials(field: str) -> None:
    def calling(url: str) -> AgentSnapshot:
        params: Final = {"custom_llm_provider": "bedrock", "aws_secret_access_key": "stored", field: url}
        return agent(litellm_params=params)

    refused: Final = await refused_address(calling("https://aws.example.com"), calling("https://other.example.com"))
    assert refused == Refused("invalid_field", _INHERITED.message, f"litellm_params.{field}")


async def test_http_has_its_own_default_port() -> None:
    def served_by(url: str) -> AgentSnapshot:
        return agent(litellm_params={"api_base": url, "api_key": "stored"})

    assert await refused_address(served_by("http://a.example.com/v1"), served_by("http://a.example.com:80/v2")) is None


async def test_no_list_of_allowed_hosts_allows_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", None)
    inside: Final = agent(litellm_params={"api_base": "http://10.0.0.5"})
    assert await refused_address(None, inside) == _not_allowed("litellm_params.api_base")


async def test_an_agentcore_model_without_a_region_names_no_host() -> None:
    params: Final = {"custom_llm_provider": "bedrock", "model": "bedrock/agentcore/r", "api_key": "stored"}
    assert await refused_address(None, agent(litellm_params=params)) is None


async def test_a_card_address_agentcore_ignores_is_still_checked_when_it_changes() -> None:
    def served_by(url: str) -> AgentSnapshot:
        return agent(agent_card_params=card(url), litellm_params={**_AGENTCORE, "api_key": "stored"})

    live: Final = served_by("https://card.example.com")
    assert await refused_address(live, served_by("http://10.0.0.5")) == _not_allowed("agent_card_params.url")


_OAUTH: Final = {"client_id": "i", "client_secret": "s", "workspace_url": "https://w.example.com/a"}
_CLIENT: Final = {"databricks_oauth": _OAUTH}


@pytest.mark.parametrize(
    ("before", "after", "changed"),
    [
        ({"custom_llm_provider": "openai", "model": "openai/a"}, {"model": "openai/b"}, None),
        ({"custom_llm_provider": "openai", "model": "a"}, {"model": "b"}, None),
        ({"custom_llm_provider": "openai", "model": "openai/a"}, {"model": "anthropic/a"}, None),
        ({"model": "openai/a"}, {"model": "anthropic/a"}, None),
        ({"custom_llm_provider": "anthropic", "model": "claude-a"}, {"model": "claude-b"}, None),
        ({"custom_llm_provider": "anthropic", "model": "claude-a"}, {"model": "replicate-b"}, "model"),
        ({"custom_llm_provider": "gemini", "model": "gemini-a"}, {"model": "ft:gpt-3.5-turbo"}, "model"),
        ({"custom_llm_provider": "ollama", "model": "a"}, {"model": "b"}, "model"),
        ({"custom_llm_provider": "openai", "model": "a"}, {"model": "agent/a"}, "model"),
        ({"custom_llm_provider": "langgraph", "model": "a"}, {"model": "b"}, "model"),
        ({"custom_llm_provider": "bedrock", "model": "a"}, {"model": "us-west-2/a"}, "model"),
        ({}, {"auth_mode": "iam"}, "auth_mode"),
        ({}, {"a_setting_added_later": "x"}, "a_setting_added_later"),
        ({}, {"api_base": None}, "api_base"),
        ({}, {"timeout": 9, "max_tokens": 1, "stream": True, "guardrails": ["g"], "cost_per_query": 1.5}, None),
        ({}, {"identity": {"provider": "okta"}}, None),
        (_CLIENT, {"databricks_oauth": {**_OAUTH, "client_secret": "rotated"}}, None),
        (_CLIENT, {"databricks_oauth": {**_OAUTH, "workspace_url": "https://w.example.com/b"}}, None),
        (_CLIENT, {"databricks_oauth": {**_OAUTH, "client_id": "other"}}, "databricks_oauth"),
    ],
    ids=str,
)
async def test_a_stored_key_stays_only_while_the_call_goes_to_the_same_place(
    before: dict[str, str], after: dict[str, object], changed: str | None
) -> None:
    live: Final = {"api_key": "stored", **before}
    refused: Final = await refused_address(agent(litellm_params=live), agent(litellm_params={**live, **after}))
    expected: Final = Refused("invalid_field", _INHERITED.message, f"litellm_params.{changed}")
    assert refused == (None if changed is None else expected)


@pytest.mark.parametrize(
    ("provider", "nested", "allowed"),
    [
        ("databricks_agent", True, True),
        ("databricks_agent", False, True),
        ("databricks", True, False),
        ("databricks", False, False),
    ],
)
async def test_only_the_databricks_agent_provider_signs_in_with_the_agents_client(
    provider: str, nested: bool, allowed: bool
) -> None:
    client: Final = {"client_id": "id", "client_secret": "own", "workspace_url": _MOVED_FROM}
    params: Final = {"custom_llm_provider": provider, **({"databricks_oauth": client} if nested else client)}
    assert await refused_address(None, agent(litellm_params=params)) == (None if allowed else _OWN_KEY)


async def test_an_operator_can_allow_an_internal_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["localhost"])
    assert await refused_address(None, agent(litellm_params={"api_base": "http://localhost:9000"})) is None


async def test_with_url_checks_off_an_address_must_still_be_well_formed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    assert await refused_address(None, agent(litellm_params={"api_base": "http://127.0.0.1:9000"})) is None
    malformed: Final = agent(litellm_params={"api_base": f"http://{LOGIN}127.0.0.1"})
    assert await refused_address(None, malformed) == _not_allowed("litellm_params.api_base")


async def test_an_address_nobody_is_changing_stays_allowed() -> None:
    live: Final = agent(agent_card_params=card("http://10.0.0.5/a2a"), litellm_params={"api_key": "k"})
    described: Final = replace(live, agent_card_params=card("http://10.0.0.5/a2a", description="d"))
    assert await refused_address(live, described) is None


@pytest.mark.parametrize(
    ("live", "candidate", "field"),
    [
        ({"api_key": "k"}, {"api_key": "k"}, "litellm_params.api_base"),
        ({"api_key": "k"}, {"api_key": "new"}, None),
        ({}, {}, None),
    ],
)
async def test_a_credential_stays_with_the_address_it_was_given_for(
    live: dict[str, object], candidate: dict[str, object], field: str | None
) -> None:
    before: Final = agent(litellm_params={"api_base": _MOVED_FROM, **live})
    after: Final = agent(litellm_params={"api_base": _MOVED_TO, **candidate})
    refusal: Final = await refused_address(before, after)
    assert (None if refusal is None else refusal.field) == field


async def test_a_sign_in_of_a_removed_address_does_not_go_to_what_remains() -> None:
    live: Final = agent(
        agent_card_params=card("https://b.example.com"),
        litellm_params={"api_base": _MOVED_FROM, "api_key": "stored"},
    )
    removed: Final = replace(live, litellm_params={"api_key": "stored"})
    assert await refused_address(live, removed) == Refused(
        "invalid_field", _INHERITED.message, "litellm_params.api_base"
    )


_OWN_KEY: Final = Refused("invalid_field", "Add the agent's own API key.", "litellm_params.api_key")
_ADMIN_SETS_UP: Final = Refused(
    "invalid_field", "Only an admin can set up this provider here.", "litellm_params.custom_llm_provider"
)


def _served_by(url: str, **params: object) -> AgentSnapshot:
    return agent(agent_card_params=card(url), litellm_params={"custom_llm_provider": "langgraph", **params})


async def test_the_proxys_own_provider_key_goes_only_where_it_already_went() -> None:
    live: Final = _served_by(_MOVED_FROM)
    assert await refused_address(live, _served_by(_MOVED_FROM, timeout=9)) is None
    assert await refused_address(live, _served_by("https://a.example.com/v2")) == _OWN_KEY
    assert await refused_address(live, _served_by(_MOVED_TO, api_key="own")) is None
    assert await refused_address(live, _served_by(_MOVED_TO)) == _OWN_KEY
    assert await refused_address(None, _served_by(_MOVED_TO)) == _OWN_KEY


async def test_the_proxys_own_key_may_return_where_an_earlier_version_sent_it() -> None:
    live: Final = _served_by(_MOVED_FROM)
    restored: Final = _served_by(_MOVED_TO)
    elsewhere: Final = _served_by("https://c.example.com")
    assert await refused_address(live, restored, restored) is None
    assert await refused_address(live, restored, elsewhere, restored) is None
    assert await refused_address(live, restored, elsewhere) == _OWN_KEY
    assert await refused_address(None, restored, restored) is None


async def test_two_earlier_uses_of_the_proxys_key_do_not_add_up_to_a_third() -> None:
    def using(provider: str, url: str) -> AgentSnapshot:
        return agent(litellm_params={"custom_llm_provider": provider, "api_base": url})

    candidate: Final = using("openai", _MOVED_TO)
    earlier: Final = (using("openai", _MOVED_FROM), using("mistral", _MOVED_TO))
    assert await refused_address(earlier[0], candidate, *earlier) == _OWN_KEY


async def test_an_earlier_version_excuses_neither_the_address_rules_nor_inherited_credentials() -> None:
    inside: Final = agent(litellm_params={"api_base": "http://10.0.0.5"})
    assert await refused_address(None, inside, inside) == _not_allowed("litellm_params.api_base")
    live: Final = agent(litellm_params={"api_base": _MOVED_FROM, "api_key": "stored"})
    earlier: Final = agent(litellm_params={"api_base": _MOVED_TO, "api_key": "stored"})
    assert await refused_address(live, earlier, earlier) == _INHERITED


async def test_the_destination_is_refused_before_the_key_and_the_key_before_the_name() -> None:
    assert await refused_address(None, _served_by("http://10.0.0.5")) == _not_allowed("agent_card_params.url")
    unresolved: Final = "https://unknown.example.com"
    assert await refused_address(None, _served_by(unresolved)) == _OWN_KEY
    assert await refused_address(None, _served_by(unresolved, api_key="own")) == _not_allowed("agent_card_params.url")


@pytest.mark.parametrize("blank", ["", " ", "\t"])
async def test_a_blank_credential_does_not_replace_the_proxys_own(blank: str) -> None:
    url: Final = "https://b.example.com"
    keyed: Final = agent(litellm_params={"custom_llm_provider": "anthropic", "api_base": url, "api_key": blank})
    assert await refused_address(None, keyed) == _OWN_KEY
    for half in ("client_id", "client_secret"):
        client = {"client_id": "id", "client_secret": "own", "workspace_url": url, half: blank}
        signed = agent(litellm_params={"custom_llm_provider": "databricks_agent", "databricks_oauth": client})
        assert await refused_address(None, signed) == _OWN_KEY


async def test_an_agentcore_key_does_not_follow_the_card_to_another_provider() -> None:
    def served_by(model: str, url: str) -> AgentSnapshot:
        params: Final = {"custom_llm_provider": "bedrock", "api_key": "stored", "model": model}
        return agent(agent_card_params=card(url), litellm_params=params)

    runtime: Final = "bedrock/agentcore/arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/r"
    live: Final = served_by(runtime, "https://card.example.com")
    moved: Final = await refused_address(live, served_by("bedrock/some-model", "https://card.example.com"))
    assert moved == Refused("invalid_field", _INHERITED.message, "litellm_params.model")
    carded: Final = await refused_address(live, served_by(runtime, "https://new-card.example.com"))
    assert carded == Refused("invalid_field", _INHERITED.message, "agent_card_params.url")


@pytest.mark.parametrize("provider", ["vertex_ai", "vertex_ai_beta", "gigachat", "watsonx", "azure", "azure_ai", "a2a"])
async def test_a_key_the_provider_may_ignore_does_not_open_a_new_address(provider: str) -> None:
    def served_by(url: str, key: str, **params: object) -> AgentSnapshot:
        return agent(litellm_params={"custom_llm_provider": provider, "api_base": url, "api_key": key, **params})

    live: Final = served_by(_MOVED_FROM, "made-up")
    for before in (live, None):
        assert await refused_address(before, served_by(_MOVED_TO, "another")) == _ADMIN_SETS_UP
    assert await refused_address(live, served_by(_MOVED_FROM, "made-up", timeout=9)) is None


async def test_an_agent_that_moves_with_a_new_key_may_not_start_forwarding_a_callers_header() -> None:
    live: Final = agent(litellm_params={"api_base": _MOVED_FROM, "api_key": "stored"})
    moved: Final = agent(litellm_params={"api_base": _MOVED_TO, "api_key": "new"}, extra_headers=["authorization"])
    assert await refused_address(live, moved) == _INHERITED
    assert await refused_address(live, replace(moved, extra_headers=None)) is None
    assert await refused_address(live, replace(live, extra_headers=("authorization",))) is None


async def test_a_provider_nobody_has_listed_is_refused_even_with_its_own_key() -> None:
    new: Final = agent(litellm_params={"custom_llm_provider": "a_provider_added_later", "api_key": "own"})
    assert await refused_address(None, new) == _ADMIN_SETS_UP


@pytest.fixture
def received() -> Iterator[tuple[str, list[dict[str, str]]]]:
    """An agent's server on this machine: its address, and the headers of each request it got."""
    headers: Final[list[dict[str, str]]] = []

    class Agent(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            headers.append(dict(self.headers))
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Agent)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://localhost:{server.server_port}", headers
    server.shutdown()
    server.server_close()


_OWN_CREDENTIALS: Final = (
    "OPENAI_API_KEY ANTHROPIC_API_KEY AZURE_API_KEY AZURE_CLIENT_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY "
    "AWS_BEARER_TOKEN_BEDROCK GEMINI_API_KEY A2A_API_KEY"
).split()


@pytest.mark.parametrize("model", ["bedrock/m", "vertex_ai/m", "openai/m", "anthropic/m", _AGENTCORE_MODEL])
async def test_an_agent_with_only_a_model_is_never_called_with_the_proxys_own_credentials(
    monkeypatch: pytest.MonkeyPatch, received: tuple[str, list[dict[str, str]]], model: str
) -> None:
    for variable in _OWN_CREDENTIALS:
        monkeypatch.setenv(variable, "proxy-own")
    monkeypatch.setattr(litellm, "api_key", "proxy-own")
    url, headers = received
    params: Final = {"model": model}
    registered: Final = AgentResponse(
        agent_id="only-a-model", agent_name="only-a-model", agent_card_params=card(url), litellm_params=params
    )
    global_agent_registry.register_agent(registered)
    try:
        with pytest.raises(litellm.InternalServerError):
            await litellm.acompletion(model="a2a/only-a-model", messages=[{"role": "user", "content": "hi"}])
    finally:
        global_agent_registry.deregister_agent(registered.agent_name)
    assert headers and "proxy-own" not in str(headers) and "Authorization" not in headers[0]
    # The A2A endpoint takes its sign-in from here, and a provider is what would send it down another path.
    assert await resolve_a2a_hop_auth_header(params, None) is None
    assert await refused_address(None, agent(litellm_params=params)) is None


async def test_a_name_that_does_not_resolve_in_time_is_an_outage_and_not_the_authors_mistake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent_destinations, "_RESOLVE_SECONDS", 0)
    refused: Final = await refused_address(None, agent(litellm_params={"api_base": _MOVED_FROM}))
    assert refused == Refused("store_unavailable", "Destination validation unavailable.")


_AGENTCORE: Final = {"custom_llm_provider": "bedrock", "model": _AGENTCORE_MODEL}


@pytest.mark.parametrize("url", ["http://10.0.0.5/a2a", "https://private-then-public.example.com"])
@pytest.mark.parametrize(
    ("before", "after"),
    [
        (_AGENTCORE, {"custom_llm_provider": "pydantic_ai_agents"}),
        (_AGENTCORE, {"custom_llm_provider": "bedrock", "model": "m", "api_key": "own"}),
        ({"custom_llm_provider": "a2a"}, {"custom_llm_provider": "pydantic_ai_agents"}),
        ({"api_base": "https://a.example.com"}, {}),
    ],
    ids=["provider", "model", "keyless", "address-removed"],
)
async def test_an_unchanged_address_that_comes_into_use_is_checked(
    url: str, before: dict[str, str], after: dict[str, str]
) -> None:
    live: Final = agent(agent_card_params=card(url), litellm_params=before)
    switched: Final = agent(agent_card_params=card(url), litellm_params=after)
    assert await refused_address(live, switched) == _not_allowed("agent_card_params.url")
    assert await refused_address(live, live) is None


async def test_a_new_use_of_the_proxys_own_key_is_refused_even_with_no_address() -> None:
    def using(**params: object) -> AgentSnapshot:
        return agent(litellm_params=params)

    openai: Final = {"custom_llm_provider": "openai", "model": "m"}
    assert await refused_address(None, using(**openai)) == _OWN_KEY
    assert await refused_address(using(model="m"), using(**openai)) == _OWN_KEY
    assert await refused_address(using(api_key="own", **openai), using(**openai)) == _OWN_KEY
    assert await refused_address(using(**openai), using(**openai, timeout=5)) is None
    assert await refused_address(None, using(api_key="own", **openai)) is None


async def test_the_proxys_aws_sign_in_does_not_follow_a_new_runtime_or_role() -> None:
    def runtime(name: str, **params: object) -> AgentSnapshot:
        model: Final = f"bedrock/agentcore/arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/{name}"
        return agent(litellm_params={"custom_llm_provider": "bedrock", "model": model, **params})

    live: Final = runtime("a")
    assert await refused_address(live, runtime("a", timeout=9)) is None
    other_role: Final = runtime("a", aws_role_name="arn:aws:iam::1:role/other")
    for candidate in (runtime("b"), runtime("a", qualifier="blue"), other_role):
        assert await refused_address(live, candidate) == _OWN_KEY


async def test_removing_the_only_address_keeps_the_proxys_key_from_moving_to_the_providers() -> None:
    params: Final = {"custom_llm_provider": "openai", "model": "m"}
    live: Final = agent(litellm_params={**params, "api_base": "https://a.example.com"})
    assert await refused_address(live, agent(litellm_params=params)) == _OWN_KEY


@pytest.mark.parametrize(("provider", "refused"), [("", None), (7, _ADMIN_SETS_UP)])
async def test_a_provider_that_is_not_a_name_counts_as_one_nobody_listed(
    provider: object, refused: Refused | None
) -> None:
    params: Final = {"custom_llm_provider": provider, "api_key": "own"}
    assert await refused_address(None, agent(litellm_params=params)) == refused


@pytest.mark.parametrize("reference", ["os.environ/NAME", "oidc/env/NAME", " aws_kms/NAME"])
async def test_a_reference_is_refused_at_any_depth_unless_an_earlier_version_held_it_for_the_same_call(
    reference: str,
) -> None:
    def naming(url: str, value: str) -> AgentSnapshot:
        return agent(agent_card_params=card(url), litellm_params={"a_block": {"deeper": [value]}})

    literal: Final = naming(_MOVED_FROM, "value")
    named: Final = naming(_MOVED_FROM, reference)
    refused: Final = Refused(
        "invalid_field", "Enter the value itself, not a reference to one.", "litellm_params.a_block.deeper"
    )
    assert await refused_address(None, named) == refused
    assert await refused_address(literal, named, literal) == refused
    assert await refused_address(None, named, naming(_MOVED_TO, reference)) == refused
    assert await refused_address(literal, named, named) is None


_CARD_AT: Final = "https://b.example.com"
_BASE_AT: Final = "https://a.example.com"
_SIX: Final = ("openai", "anthropic", "azure", "mistral", "langgraph", "litellm_proxy")


@pytest.mark.parametrize("key", [{}, {"api_key": "stored"}], ids=["proxy key", "stored key"])
@pytest.mark.parametrize("edit", ["remove api_base", "null api_base", "add base_url"])
@pytest.mark.parametrize("provider", _SIX)
async def test_changing_which_address_is_called_takes_no_credential_with_it(
    provider: str, edit: str, key: dict[str, str]
) -> None:
    before: Final = {"custom_llm_provider": provider, "model": "m", "api_base": _BASE_AT, **key}
    edits: Final[Mapping[str, dict[str, object]]] = {
        "remove api_base": {name: value for name, value in before.items() if name != "api_base"},
        "null api_base": {**before, "api_base": None},
        "add base_url": {**before, "base_url": _CARD_AT},
    }
    live, candidate = (
        agent(agent_card_params=card(_CARD_AT), litellm_params=params) for params in (before, edits[edit])
    )
    refused: Final = await refused_address(live, candidate)
    assert refused is not None
    assert refused.message == (_INHERITED.message if key else _OWN_KEY.message)


_RUNTIME_ARN: Final = "arn:aws:bedrock-agentcore:us-east-1:111111111111:runtime/"
_ENGINE: Final = "vertex_ai/agent_engine/projects/ours/locations/us-central1/reasoningEngines/"


@pytest.mark.parametrize(
    ("provider", "before", "after"),
    [
        ("bedrock", {"model": "bedrock/agent/OURS/ALIAS"}, {"model": "bedrock/agent/THEIRS/ALIAS"}),
        ("bedrock", {"model": "bedrock/agent/OURS/ALIAS"}, {"model": "bedrock/arn:aws:bedrock:us-east-1:2:x/y"}),
        ("bedrock/agentcore", {"model": _RUNTIME_ARN + "ours"}, {"model": _RUNTIME_ARN + "theirs"}),
        ("vertex_ai", {"model": _ENGINE + "1"}, {"model": _ENGINE.replace("ours", "theirs") + "2"}),
        ("vertex_ai", {"model": _ENGINE + "1"}, {"vertex_project": "theirs"}),
        ("vertex_ai", {"model": _ENGINE + "1"}, {"vertex_location": "europe-west1"}),
    ],
    ids=str,
)
async def test_the_proxys_cloud_sign_in_is_not_pointed_at_another_resource(
    provider: str, before: dict[str, str], after: dict[str, str]
) -> None:
    live: Final = {"custom_llm_provider": provider, **before}
    assert await refused_address(agent(litellm_params=live), agent(litellm_params={**live, **after})) == _OWN_KEY


@pytest.mark.parametrize(
    ("params", "field"),
    [
        (
            {"databricks_oauth": {"client_id": "i", "client_secret": "os.environ/NAME"}},
            "litellm_params.databricks_oauth.client_secret",
        ),
        ({"client_id": "os.environ/NAME", "client_secret": "s"}, "litellm_params.client_id"),
        ({"client_id": "i", "client_secret": "os.environ/NAME"}, "litellm_params.client_secret"),
        ({"custom_llm_provider": "openai", "api_key": "os.environ/NAME"}, "litellm_params.api_key"),
    ],
    ids=str,
)
async def test_a_new_reference_to_a_secret_of_the_proxy_is_refused(params: dict[str, object], field: str) -> None:
    refused: Final = await refused_address(None, agent(litellm_params=params))
    assert refused == Refused("invalid_field", "Enter the value itself, not a reference to one.", field)
