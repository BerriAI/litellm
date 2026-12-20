import asyncio
import re
from collections.abc import Iterator, Mapping
from ipaddress import ip_address
from itertools import chain
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

from pydantic import TypeAdapter

import litellm
from litellm.a2a_protocol.providers.config_manager import is_bedrock_agentcore
from litellm.litellm_core_utils.url_utils import (
    SSRFError,
    async_validate_outbound_url,
    is_blocked_ip,
    is_local_host,
    is_url_destination_allowed_by_host,
)
from litellm.proxy.agent_endpoints.agent_fields import Leaf, Path, leaves
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, FrozenJsonValue
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.databricks_oauth import DATABRICKS_AGENT_PROVIDER

_RESOLVE_SECONDS: Final = 5
_HOSTS: Final = TypeAdapter(list[str])
_PROVIDERS_WITHOUT_KEYS: Final = frozenset(("pydantic_ai_agents",))
# Others, such as vertex_ai, can send the proxy's own sign-in even when the agent brings a key.
_PROVIDERS_USING_THE_AGENTS_KEY: Final = frozenset(
    "a2a anthropic azure azure_ai bedrock custom_openai databricks_agent gemini hosted_vllm langflow langgraph "
    "litellm_proxy mistral ollama ollama_chat openai openrouter watsonx_orchestrate".split()
)
_REGION: Final = re.compile(r"\A[a-z0-9-]+\Z")
_DEFAULT_PORTS: Final = MappingProxyType({"http": 80, "https": 443})


def _embedded_url(model: FrozenJsonValue) -> str | None:
    """Some providers put the endpoint in the model name, as in ``langgraph/https://host/path``."""
    if not isinstance(model, str) or "://" not in model:
        return None
    return model[model.partition("://")[0].rfind("/") + 1 :]


def _model(agent: AgentSnapshot | None) -> FrozenJsonValue:
    return ((agent.litellm_params if agent else None) or {}).get("model")


def _leaves_aws(model: FrozenJsonValue) -> bool:
    """AgentCore puts the region in a model's ARN into its host name, where other text could name another host."""
    if not isinstance(model, str) or "agentcore/" not in model:
        return False
    region: Final = model.partition("agentcore/")[2].split(":")[3:4]
    return bool(region) and _REGION.match(region[0]) is None


def destinations(snapshot: AgentSnapshot | None) -> Mapping[str, str]:
    """Every address a call to the agent can reach. The proxy never calls the interfaces a card lists.

    What only an admin's own save can change needs no entry: the kill switch, and any setting ``PARAMS`` does not list.
    """
    if snapshot is None:
        return MappingProxyType({})
    params, card = snapshot.litellm_params or {}, snapshot.agent_card_params or {}
    base, oauth = params.get("api_base"), params.get("databricks_oauth")
    uses_oauth: Final = bool(params.get("client_id") or params.get("client_secret"))
    found: Final = (
        ("agent_card_params.url", card.get("url")),
        ("litellm_params.api_base", base),
        ("litellm_params.base_url", params.get("base_url")),
        ("litellm_params.cp4d_host", params.get("cp4d_host")),
        ("litellm_params.aws_bedrock_runtime_endpoint", params.get("aws_bedrock_runtime_endpoint")),
        ("litellm_params.aws_sts_endpoint", params.get("aws_sts_endpoint")),
        ("litellm_params.sagemaker_base_url", params.get("sagemaker_base_url")),
        ("litellm_params.workspace_url", params.get("workspace_url", base if uses_oauth else None)),
        (
            "litellm_params.databricks_oauth.workspace_url",
            oauth.get("workspace_url", base) if isinstance(oauth, Mapping) else None,
        ),
        ("litellm_params.model", _embedded_url(params.get("model"))),
    )
    return MappingProxyType({field: url for field, url in found if isinstance(url, str)})


def _origin(url: str) -> tuple[str, str, int] | None:
    try:
        parts: Final = urlsplit(url)
        port: Final = parts.port
    except ValueError:
        return None
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname or parts.username is not None:
        return None
    if port == 0 or any(char.isspace() or char in "\\\x00" for char in url):
        return None
    return parts.scheme, parts.hostname.lower().rstrip("."), port or _DEFAULT_PORTS[parts.scheme]


def _is_internal(host: str) -> bool:
    try:
        ip_address(host)
    except ValueError:
        return is_local_host(host) or all(part.isdigit() or part.startswith("0x") for part in host.split("."))
    return is_blocked_ip(host)


def _is_allowed(url: str) -> bool:
    origin: Final = _origin(url)
    if origin is None:
        return False
    if not getattr(litellm, "user_url_validation", True):
        return True
    trusted: Final = _HOSTS.validate_python(getattr(litellm, "user_url_allowed_hosts", None) or [])
    return is_url_destination_allowed_by_host(url, trusted) or not _is_internal(origin[1])


def _recipient(snapshot: AgentSnapshot) -> tuple[FrozenJsonValue, ...]:
    """The settings that decide which of an agent's addresses, or of its provider's own, its credentials go to."""
    params: Final = snapshot.litellm_params or {}
    provider, model = params.get("custom_llm_provider"), params.get("model")
    prefix: Final = model.partition("/")[0] if isinstance(model, str) and "/" in model else None
    return provider, provider or prefix, params.get("auth_mode")


def _strings(value: FrozenJsonValue) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        yield from chain.from_iterable(map(_strings, value.values()))
    elif isinstance(value, tuple):
        yield from chain.from_iterable(map(_strings, value))


def _texts(leaf: Leaf) -> Iterator[tuple[Path, str]]:
    return ((leaf.path, text) for text in _strings(leaf.value))


def _sent_credentials(snapshot: AgentSnapshot) -> frozenset[tuple[Path, str]]:
    """What the proxy sends an agent that a reviewer cannot read, with each caller header it forwards."""
    sent: Final = tuple(
        leaf
        for leaf in leaves(snapshot).values()
        if leaf.hides_something and leaf.path[0] != "kill_switch" and leaf.path[:2] != ("litellm_params", "identity")
    )
    forwarded: Final = frozenset((("extra_headers",), name.lower()) for name in snapshot.extra_headers or ())
    return forwarded | frozenset(chain.from_iterable(map(_texts, sent)))


def _moved(live: AgentSnapshot | None, candidate: AgentSnapshot) -> Mapping[str, str]:
    old: Final = destinations(live)
    return MappingProxyType({field: url for field, url in destinations(candidate).items() if url != old.get(field)})


def _signed_in(agent: AgentSnapshot | None) -> Mapping[str, str]:
    """The destinations that get credentials. AgentCore ignores the card's, and takes its own from the model."""
    params: Final = (agent.litellm_params if agent else None) or {}
    if not is_bedrock_agentcore(params.get("custom_llm_provider"), params.get("model")):
        return destinations(agent)
    return {field: url for field, url in destinations(agent).items() if field != "agent_card_params.url"}


def _filled(value: FrozenJsonValue) -> bool:
    """Whether a provider would use this credential. Some fall back to the proxy's own when it is blank."""
    return isinstance(value, str) and bool(value.strip())


def check_destinations(live: AgentSnapshot | None, candidate: AgentSnapshot) -> Refused | None:
    """Refuse a new address the proxy must not call, or one that would receive credentials meant for another."""
    if _leaves_aws(_model(candidate)) and _model(candidate) != _model(live):
        return Refused("invalid_field", "Destination not allowed.", "litellm_params.model")
    blocked: Final = next((field for field, url in _moved(live, candidate).items() if not _is_allowed(url)), None)
    if blocked is not None:
        return Refused("invalid_field", "Destination not allowed.", blocked)
    if live is None or not _sent_credentials(live) & _sent_credentials(candidate):
        return None
    old, new = _signed_in(live), _signed_in(candidate)
    known: Final = frozenset(map(_origin, old.values()))
    for field, url in new.items():
        if url != old.get(field) and _origin(url) not in ((_origin(old[field]),) if field in old else known):
            return Refused("invalid_field", "Replace inherited credentials before changing origin.", field)
    remaining: Final = frozenset(map(_origin, new.values()))
    redirected: Final = any(remaining != frozenset((_origin(url),)) for field, url in old.items() if field not in new)
    if redirected or _recipient(live) != _recipient(candidate):
        return Refused("invalid_field", "The new destination requires fresh credentials.", "litellm_params")
    return None


def _receives_proxy_key(agent: AgentSnapshot | None) -> frozenset[tuple[FrozenJsonValue, tuple[str, str, int] | None]]:
    """Where the proxy may send its own provider credentials, because the agent's key does not replace them."""
    params: Final = (agent.litellm_params if agent else None) or {}
    provider: Final = params.get("custom_llm_provider")
    if not provider or provider in _PROVIDERS_WITHOUT_KEYS:
        return frozenset()
    if _filled(params.get("api_key")) and provider in _PROVIDERS_USING_THE_AGENTS_KEY:
        return frozenset()
    nested: Final = params.get("databricks_oauth")
    oauth: Final = nested if isinstance(nested, Mapping) else params
    # The plain databricks provider ignores an agent's own client and signs in with the proxy's.
    if (
        provider == DATABRICKS_AGENT_PROVIDER
        and _filled(oauth.get("client_id"))
        and _filled(oauth.get("client_secret"))
    ):
        return frozenset()
    return frozenset((provider, _origin(url)) for url in _signed_in(agent).values())


def check_own_key(live: AgentSnapshot | None, candidate: AgentSnapshot) -> Refused | None:
    """Refuse a proposal that would send the proxy's own provider credentials somewhere new."""
    if _receives_proxy_key(candidate) <= _receives_proxy_key(live):
        return None
    if _filled((candidate.litellm_params or {}).get("api_key")):
        field: Final = "litellm_params.custom_llm_provider"
        return Refused("invalid_field", "Only an admin can set the address for this provider.", field)
    return Refused("invalid_field", "Add the API key for this address.", "litellm_params.api_key")


async def check_resolution(live: AgentSnapshot | None, candidate: AgentSnapshot) -> Refused | None:
    """Resolve each new address. This can take seconds, so never call it inside a transaction."""

    async def resolve() -> Refused | None:
        for field, url in _moved(live, candidate).items():
            try:
                await async_validate_outbound_url(url)
            except (SSRFError, ValueError):
                return Refused("invalid_field", "Destination not allowed.", field)
        return None

    try:
        return await asyncio.wait_for(resolve(), timeout=_RESOLVE_SECONDS)
    except (OSError, asyncio.TimeoutError):
        return Refused("store_unavailable", "Destination validation unavailable.")
