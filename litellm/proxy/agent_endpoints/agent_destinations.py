import asyncio
import re
from collections.abc import Callable, Iterator, Mapping
from ipaddress import ip_address
from itertools import chain
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.url_utils import (
    SSRFError,
    async_validate_outbound_url,
    is_blocked_ip,
    is_local_host,
    is_url_destination_allowed_by_host,
)
from litellm.proxy.agent_endpoints.agent_fields import (
    ADMIN_PARAMS,
    PARAMS,
    SECRET_REFERENCES,
    Leaf,
    Path,
    leaves,
    name_of,
    values_inside,
)
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, FrozenJsonValue, canonical_json_bytes
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.databricks_oauth import DATABRICKS_AGENT_PROVIDER

_RESOLVE_SECONDS: Final = 5
_HOSTS: Final = TypeAdapter(list[str])
_PROVIDERS_WITHOUT_KEYS: Final = frozenset(("pydantic_ai_agents",))
# List a provider only if a call carrying the agent's api_key can never also use a credential the agent does not hold.
# One left off is refused, so only an admin can set it up.
_PROVIDERS_USING_THE_AGENTS_KEY: Final = frozenset(
    "anthropic bedrock custom_openai databricks_agent gemini hosted_vllm langflow langgraph litellm_proxy mistral "
    "ollama ollama_chat openai openrouter watsonx_orchestrate".split()
)
# The whole of a model name that picks a model and nothing else, by provider. Any other name is part of where a call
# goes: litellm.completion also routes on what it finds anywhere in the name, such as "ft:gpt-3.5-turbo". A provider
# without an entry has no such names, since there a name can pick the provider too. custom_openai is one of those.
_PLAIN_MODELS: Final = MappingProxyType(
    {
        "openai": re.compile(r".+"),
        **dict.fromkeys(("hosted_vllm", "litellm_proxy"), re.compile(r"[\w./@+-]+")),
        "mistral": re.compile(r"[\w.-]+"),
        "anthropic": re.compile(r"claude-[\w.-]+"),
        "gemini": re.compile(r"gemini-[\w.-]+"),
    }
)
_NOT_JUST_A_MODEL: Final = re.compile(r"arn:|agent|engine|interaction|replicate|://|\.\.", re.IGNORECASE)
# Settings that change neither where a call goes nor whose account runs it. Secrets are checked as credentials.
_SAME_TARGET: Final = (
    frozenset(name for name, kind in PARAMS.items() if kind in ("secret", "amount", "count", "flag", "names"))
    | ADMIN_PARAMS
    | {"identity"}
)
_URL_PARAMS: Final = frozenset(name for name, kind in PARAMS.items() if kind == "url")
_ROUTES_BY: Final = tuple(f"litellm_params.{name}" for name in ("custom_llm_provider", "model", "auth_mode"))
_SIGN_IN: Final = "sign-in"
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
    """Every address a call to the agent can reach, by the field holding it. A caller must not show one as it is.

    A card's listed interfaces are never called. The kill switch and unlisted settings change only by an admin's save.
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


def _texts(leaf: Leaf) -> Iterator[tuple[Path, str]]:
    return ((leaf.path, item) for item in values_inside(leaf.value) if isinstance(item, str))


def _is_sent(path: Path) -> bool:
    """Whether the proxy sends this setting on. Of a card, it only uses the address."""
    match path:
        case ("litellm_params", "identity", *_):
            return False
        case ("litellm_params" | "static_headers", *_) | ("agent_card_params", "url"):
            return True
        case _:
            return False


def _sent_credentials(snapshot: AgentSnapshot) -> frozenset[tuple[Path, str]]:
    """What the proxy sends an agent that a reviewer cannot read."""
    sent: Final = tuple(leaf for leaf in leaves(snapshot).values() if _is_sent(leaf.path) and leaf.hides_something)
    return frozenset(chain.from_iterable(map(_texts, sent)))


def _filled(value: FrozenJsonValue) -> bool:
    """Whether a provider would use this credential. Some fall back to the proxy's own when it is blank."""
    return isinstance(value, str) and bool(value.strip())


def _as_written(address: FrozenJsonValue) -> FrozenJsonValue:
    return address


def _as_origin(address: FrozenJsonValue) -> FrozenJsonValue:
    origin: Final = _origin(address) if isinstance(address, str) else None
    return address if origin is None else origin


def _is_just_a_model(provider: FrozenJsonValue, model: FrozenJsonValue) -> bool:
    if not provider:
        return True  # the proxy speaks A2A to the address itself and never reads the model
    if not isinstance(provider, str) or not isinstance(model, str) or provider not in _PLAIN_MODELS:
        return False
    return _PLAIN_MODELS[provider].fullmatch(model) is not None and _NOT_JUST_A_MODEL.search(model) is None


def _target(agent: AgentSnapshot, address: Callable[[FrozenJsonValue], FrozenJsonValue]) -> Mapping[str, bytes]:
    """Every setting that can decide where a call goes or whose account runs it, by name.

    A setting counts unless it is known not to, and an absent one differs from a null one.
    """
    params: Final = agent.litellm_params or {}
    plain: Final = _is_just_a_model(params.get("custom_llm_provider"), params.get("model"))
    settings: Final = {
        f"litellm_params.{name}": address(value) if name in _URL_PARAMS else value
        for name, value in params.items()
        if name not in _SAME_TARGET and not (plain and name == "model")
    }
    oauth: Final = params.get("databricks_oauth")
    if isinstance(oauth, Mapping):
        settings["litellm_params.databricks_oauth"] = {
            name: address(value) if name in _URL_PARAMS else value
            for name, value in oauth.items()
            if name != "client_secret"
        }
    card: Final = agent.agent_card_params or {}
    if "url" in card:
        settings["agent_card_params.url"] = address(card["url"])
    if agent.static_headers:
        settings["static_headers"] = agent.static_headers
    return {name: canonical_json_bytes(value) for name, value in settings.items()}


def _moved(live: AgentSnapshot | None, candidate: AgentSnapshot) -> Mapping[str, str]:
    """The addresses that are new, or all of them once another one may have come into use."""
    old: Final = destinations(live)
    switched: Final = live is not None and (
        bool(old.keys() - destinations(candidate).keys())
        or any(_target(live, _as_written).get(name) != _target(candidate, _as_written).get(name) for name in _ROUTES_BY)
    )
    return MappingProxyType(
        {field: url for field, url in destinations(candidate).items() if switched or url != old.get(field)}
    )


def _refused_destination(live: AgentSnapshot | None, candidate: AgentSnapshot) -> Refused | None:
    if _leaves_aws(_model(candidate)) and _model(candidate) != _model(live):
        return Refused("invalid_field", "Destination not allowed.", "litellm_params.model")
    blocked: Final = next((field for field, url in _moved(live, candidate).items() if not _is_allowed(url)), None)
    return None if blocked is None else Refused("invalid_field", "Destination not allowed.", blocked)


def _refused_stored_credential(live: AgentSnapshot | None, candidate: AgentSnapshot) -> Refused | None:
    """A stored key may move to another path of the same origin, and nowhere else. A caller's header may not move."""
    if live is None or not (candidate.extra_headers or _sent_credentials(live) & _sent_credentials(candidate)):
        return None
    old, new = _target(live, _as_origin), _target(candidate, _as_origin)
    changed: Final = next((name for name in sorted(old.keys() | new.keys()) if old.get(name) != new.get(name)), None)
    if changed is None:
        return None
    message: Final = (
        "This changes where the agent is called or whose account it uses. "
        "Enter each of its credentials again and forward no caller headers."
    )
    return Refused("invalid_field", message, changed)


def _signs_in_as_proxy(agent: AgentSnapshot) -> bool:
    """Whether a call to the agent can use the proxy's own provider credentials."""
    params: Final = agent.litellm_params or {}
    provider: Final = params.get("custom_llm_provider")
    # With no provider the proxy speaks A2A to the address itself, using only what the agent holds, whatever the model.
    if not provider or not isinstance(provider, str):
        return bool(provider)
    if provider in _PROVIDERS_WITHOUT_KEYS:
        return False
    if _filled(params.get("api_key")) and provider in _PROVIDERS_USING_THE_AGENTS_KEY:
        return False
    nested: Final = params.get("databricks_oauth")
    oauth: Final = nested if isinstance(nested, Mapping) else params
    # The plain databricks provider ignores an agent's own client and signs in with the proxy's.
    own_client: Final = _filled(oauth.get("client_id")) and _filled(oauth.get("client_secret"))
    return not (provider == DATABRICKS_AGENT_PROVIDER and own_client)


def _proxy_credentials(agent: AgentSnapshot) -> frozenset[tuple[str, str]]:
    """What a call takes from the proxy itself: its provider sign-in, and each secret the agent only names."""
    sent: Final = chain.from_iterable(_texts(leaf) for leaf in leaves(agent).values() if _is_sent(leaf.path))
    references: Final = frozenset(
        (name_of(path), text) for path, text in sent if text.strip().startswith(SECRET_REFERENCES)
    )
    return references | {(_SIGN_IN, "")} if _signs_in_as_proxy(agent) else references


def _secret_settings(agent: AgentSnapshot) -> frozenset[Path]:
    return frozenset(path for path, value in _sent_credentials(agent) if _filled(value))


def _refused_proxy_credential(candidate: AgentSnapshot, *sent_before: AgentSnapshot | None) -> Refused | None:
    """Refuse the proxy's own credentials unless one earlier version used them to call exactly the same thing."""
    uses: Final = _proxy_credentials(candidate)
    target: Final = _target(candidate, _as_written)
    secrets: Final = _secret_settings(candidate)
    # A secret that is gone may have been what stood in for the proxy's own, so dropping one is a new use.
    if not uses or any(
        version is not None
        and uses <= _proxy_credentials(version)
        and target == _target(version, _as_written)
        and _secret_settings(version) <= secrets
        for version in sent_before
    ):
        return None
    reference: Final = next((field for field, _ in sorted(uses) if field != _SIGN_IN), None)
    if reference is not None:
        return Refused("invalid_field", "Enter the value itself, not a reference to one.", reference)
    if _filled((candidate.litellm_params or {}).get("api_key")):
        field: Final = "litellm_params.custom_llm_provider"
        return Refused("invalid_field", "Only an admin can set up this provider here.", field)
    return Refused("invalid_field", "Add the agent's own API key.", "litellm_params.api_key")


async def _refused_resolution(live: AgentSnapshot | None, candidate: AgentSnapshot) -> Refused | None:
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


async def refused_address(
    live: AgentSnapshot | None, candidate: AgentSnapshot, *earlier: AgentSnapshot
) -> Refused | None:
    """Why the proxy may not call ``candidate`` where it points, or None.

    A change to where a call goes or whose account runs it must bring every credential the call needs: none stored
    on the agent, and none of the proxy's own. The proxy's own may stay where ``live`` or an ``earlier`` version
    used them. It resolves new addresses, which can take 5 seconds, so never call it inside a transaction.
    """
    return (
        _refused_destination(live, candidate)
        or _refused_stored_credential(live, candidate)
        or _refused_proxy_credential(candidate, live, *earlier)
        or await _refused_resolution(live, candidate)
    )
