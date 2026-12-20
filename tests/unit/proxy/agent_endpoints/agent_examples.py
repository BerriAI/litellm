from collections.abc import Iterator, Mapping
from typing import Final

from hypothesis import strategies as st

from litellm.proxy.agent_endpoints import proposal_config
from litellm.proxy.agent_endpoints.agent_fields import PARAMS, ParamKind
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, FrozenJsonValue
from litellm.proxy.agent_endpoints.change_refusal import Refused

SECRET: Final = "hidden-"


def card(url: str = "https://a.example.com/v1", **changes: object) -> dict[str, object]:
    return {
        "name": "Agent One",
        "description": "Helpful agent",
        "url": url,
        "version": "1.0.0",
        "protocolVersion": "0.3.0",
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "capabilities": {"streaming": True},
        "skills": [{"id": "s1", "name": "Search", "description": "Find docs", "tags": ["docs"]}],
        **changes,
    }


def agent(**columns: object) -> AgentSnapshot:
    return AgentSnapshot.from_mapping({"agent_name": "agent-one", **columns})


def edited(live: AgentSnapshot, change: Mapping[str, object]) -> AgentSnapshot | Refused:
    return proposal_config.edited(live, change, agent_id="agent-id", proxy_url="https://proxy.example.com")


def strings(value: FrozenJsonValue) -> Iterator[str]:
    """Every string in a JSON value, including the names of its fields."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for name, item in value.items():
            yield name
            yield from strings(item)
    elif isinstance(value, tuple):
        for item in value:
            yield from strings(item)


# An apostrophe may stand in a URL, so a secret in one does not end there.
_secrets: Final = st.integers(0, 10**9).map(lambda n: f"it's-{SECRET}{n}")
_words: Final = st.sampled_from(("alpha", "beta", "gamma"))
_urls: Final = st.builds(
    lambda host, user, query: f"https://{user}{host}.example.com/v1{query}",
    _words,
    st.just("") | _secrets.map(lambda secret: f"{secret}:x@"),
    st.just("") | _secrets.map(lambda secret: f"?token={secret}"),
)
_by_kind: Final[Mapping[ParamKind, st.SearchStrategy[object]]] = {
    "text": _words,
    "name": _words,
    "path": st.builds(
        lambda start, query: f"{start}card.json{query}",
        st.sampled_from(("", "/")),
        st.just("") | _secrets.map(lambda secret: f"?token={secret}&next=https://a.example.com"),
    ),
    "url": _urls,
    "secret": _secrets,
    "amount": st.integers(0, 3) | st.floats(0, 3),
    "count": st.integers(0, 3),
    "flag": st.booleans(),
    "names": st.lists(_words, max_size=2),
    "headers": st.dictionaries(_words, _secrets, max_size=2),
    "values": st.lists(_secrets, max_size=2)
    | st.dictionaries(_words, _secrets | st.dictionaries(_words, _secrets, max_size=2), max_size=2),
    "oauth": st.fixed_dictionaries(
        {}, optional={"client_id": _words, "client_secret": _secrets, "workspace_url": _urls, "scope": _words}
    ),
}
params: Final = st.fixed_dictionaries(
    {},
    optional={
        **{name: _by_kind[kind] for name, kind in PARAMS.items()},
        "identity": st.fixed_dictionaries({"tenant_id": _secrets}),
        "make_public": st.booleans(),
        "a_setting_nobody_has_listed": _secrets | st.lists(_secrets, max_size=2),
    },
)
cards: Final = st.builds(
    lambda url, description, extra: card(url, description=description, **extra),
    _urls,
    _words | _urls.map(lambda url: f"See {url} for more"),
    st.fixed_dictionaries({}, optional={"a_card_field_nobody_has_listed": _secrets}),
)
agents: Final = st.builds(
    agent,
    agent_card_params=st.none() | cards,
    litellm_params=st.none() | params,
    static_headers=st.none() | st.dictionaries(_words, _secrets, max_size=2),
    extra_headers=st.none() | st.lists(_words, max_size=2),
    kill_switch=st.none() | st.fixed_dictionaries({"url": _urls, "token": _secrets}),
    tpm_limit=st.none() | st.integers(0, 3),
)
