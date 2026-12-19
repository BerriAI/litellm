import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from urllib.parse import urlsplit

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, FrozenJsonValue
from litellm.types.agents import AgentCard

ParamKind: TypeAlias = Literal[
    "text", "url", "secret", "amount", "count", "flag", "names", "headers", "values", "oauth"
]
PARAMS: Final[Mapping[str, ParamKind]] = MappingProxyType(
    {
        **dict.fromkeys(
            "model custom_llm_provider api_version client_id scope aws_region_name aws_role_name vertex_project "
            "vertex_location instance_id wxo_agent_id username auth_mode thread_id agent_card_path "
            "a2a_protocol_version".split(),
            "text",
        ),
        **dict.fromkeys("api_base base_url workspace_url cp4d_host".split(), "url"),
        **dict.fromkeys(
            "api_key client_secret aws_access_key_id aws_secret_access_key aws_session_token".split(),
            "secret",
        ),
        **dict.fromkeys(
            "cost_per_query cost_per_second input_cost_per_second output_cost_per_second input_cost_per_token "
            "output_cost_per_token input_cost_per_character output_cost_per_character input_cost_per_query "
            "cache_read_input_token_cost cache_creation_input_token_cost timeout temperature top_p".split(),
            "amount",
        ),
        **dict.fromkeys(("max_tokens", "max_retries"), "count"),
        **dict.fromkeys(("drop_params", "stream", "require_trace_id_on_calls_to_agent"), "flag"),
        "guardrails": "names",
        "extra_headers": "headers",
        "extra_body": "values",
        "custom_inputs": "values",
        "databricks_oauth": "oauth",
    }
)
OAUTH_PARAMS: Final[Mapping[str, ParamKind]] = MappingProxyType(
    {"client_id": "text", "client_secret": "secret", "workspace_url": "url", "scope": "text"}
)
CARD_FIELDS: Final = frozenset(AgentCard.__annotations__) | {"supportedInterfaces"}
PROXY_CARD_FIELDS: Final = frozenset(("supportedInterfaces", "securitySchemes", "security"))
_HIDDEN_KINDS: Final = frozenset(("secret", "headers", "values"))
ADMIN_PARAMS: Final = frozenset(("is_public", "make_public"))
_HIDDEN_COLUMNS: Final = frozenset(("static_headers", "kill_switch"))
_URL_END: Final = frozenset(' \t\r\n"<>')
_PARAMETERS: Final = re.compile("[;?#]")
Path: TypeAlias = tuple[str, ...]


def is_public(path: Path) -> bool:
    """Whether the value at ``path`` may leave the proxy. A field nobody has listed as public stays hidden."""
    match path:
        case ("agent_card_params", name, *_):
            return name in CARD_FIELDS
        case ("litellm_params", "databricks_oauth", name, *_):
            return OAUTH_PARAMS.get(name, "secret") not in _HIDDEN_KINDS
        case ("litellm_params", name, *_):
            return name in ADMIN_PARAMS or PARAMS.get(name, "secret") not in _HIDDEN_KINDS
        case (column, *_):
            return column not in _HIDDEN_COLUMNS
        case _:
            return False


def public_url(url: str) -> str:
    """Scheme, host, port, and path. Credentials hide in the rest."""
    try:
        parts: Final = urlsplit(url)
        port: Final = "" if parts.port is None else f":{parts.port}"
    except ValueError:
        return REDACTED_BY_LITELM_STRING
    if not parts.hostname:
        return REDACTED_BY_LITELM_STRING
    host: Final = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    shown: Final = f"{parts.scheme}://{host}{port}{parts.path}"
    hides: Final = parts.username is not None or _PARAMETERS.search(url)
    return f"{_PARAMETERS.split(shown)[0]}?{REDACTED_BY_LITELM_STRING}" if hides else shown


def _scheme_start(text: str) -> int:
    return next((i + 1 for i in range(len(text) - 1, -1, -1) if not text[i].isalnum() and text[i] not in "+-."), 0)


def _url_length(tail: str) -> int:
    """Where a URL ends. Another may follow it directly, but one inside its parameters is part of it."""
    whole: Final = tail[: next((i for i, char in enumerate(tail) if char in _URL_END), len(tail))]
    before, another, _ = whole.partition("://")
    return _scheme_start(before) if another and not _PARAMETERS.search(before) else len(whole)


def _public_text(text: str) -> str:
    head, separator, tail = text.partition("://")
    if not separator:
        relative: Final = text.startswith("/") and _PARAMETERS.search(text)
        return f"{_PARAMETERS.split(text)[0]}?{REDACTED_BY_LITELM_STRING}" if relative else text
    start, end = _scheme_start(head), _url_length(tail)
    return f"{head[:start]}{public_url(f'{head[start:]}://{tail[:end]}')}{_public_text(tail[end:])}"


def shown(value: FrozenJsonValue) -> FrozenJsonValue:
    """A public value without the credentials that URLs inside it may carry."""
    if isinstance(value, str):
        return _public_text(value)
    if isinstance(value, Mapping):
        return MappingProxyType({key: shown(item) for key, item in value.items()})
    if isinstance(value, tuple):
        return tuple(shown(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class Leaf:
    path: Path
    value: FrozenJsonValue

    @property
    def display(self) -> FrozenJsonValue:
        empty: Final = self.value is None or self.value == {}
        return shown(self.value) if empty or is_public(self.path) else REDACTED_BY_LITELM_STRING

    @property
    def hides_something(self) -> bool:
        return self.display != self.value


def name_of(path: Path) -> str:
    return ".".join(key.replace("\\", "\\\\").replace(".", "\\.") for key in path)


def _walk(value: FrozenJsonValue, path: Path) -> Iterator[Leaf]:
    if isinstance(value, Mapping) and value:
        for key, item in value.items():
            yield from _walk(item, (*path, key))
    else:
        yield Leaf(path, value)


def leaves(snapshot: AgentSnapshot) -> Mapping[Path, Leaf]:
    """Every setting of an agent by its path. Lists and empty objects are single settings."""
    return MappingProxyType({leaf.path: leaf for leaf in _walk(snapshot.columns(), ())})
