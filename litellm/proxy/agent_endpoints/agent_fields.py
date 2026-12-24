import re
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from urllib.parse import urlsplit

from typing_extensions import assert_never

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, FrozenJsonValue
from litellm.types.agents import AgentCard

ParamKind: TypeAlias = Literal[
    "text", "name", "path", "url", "secret", "amount", "count", "flag", "names", "headers", "values", "oauth"
]
PARAMS: Final[Mapping[str, ParamKind]] = MappingProxyType(
    {
        **dict.fromkeys(
            "model client_id scope aws_role_name instance_id wxo_agent_id username auth_mode thread_id "
            "a2a_protocol_version".split(),
            "text",
        ),
        **dict.fromkeys(
            "custom_llm_provider api_version aws_region_name vertex_project vertex_location tenant_id qualifier".split(),
            "name",
        ),
        "agent_card_path": "path",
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
        "max_budget_per_session": "amount",
        **dict.fromkeys(("max_tokens", "max_retries", "max_iterations"), "count"),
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
# The proxy resolves these against its own environment and secret store.
SECRET_REFERENCES: Final = ("os.environ/", "oidc/", "aws_kms/")
# The two objects are listed because one that is empty is shown as itself. What is inside them has its own rules.
_PUBLIC_COLUMNS: Final = frozenset(
    "agent_name agent_card_params litellm_params extra_headers enabled execution_mode tpm_limit rpm_limit "
    "session_tpm_limit session_rpm_limit".split()
)
_URL_CLOSING: Final = re.compile(r'[ \t\r\n"<>]')
_URL_STOP: Final = re.compile(rf"://|{_URL_CLOSING.pattern}")
_PARAMETERS: Final = re.compile("[;?#]")
_PORT: Final = re.compile(r":\d*$")
# Where an address may start: a ":" before a slash or backslash, or two of those in a row. URL parsers accept both
# kinds of slash, any number of them, and drop the tabs and line breaks in between. A space does not count.
_ADDRESS: Final = re.compile(r"(?::[\t\r\n]*[/\\]|[/\\][\t\r\n]*[/\\])(?:[\t\r\n]*[/\\])*[\t\r\n]*")
# The forms ``public_url`` can read.
_PLAIN_ADDRESS: Final = re.compile(r":///*|//(?!\s)")
_PLAIN_VALUE: Final = re.compile(r"true|false|[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d+)?", re.IGNORECASE)
Path: TypeAlias = tuple[str, ...]


def _param_kind(path: Path) -> ParamKind:
    """The kind of the setting at ``path`` inside litellm_params. Anything nobody has listed is a secret."""
    match path:
        case (name,):
            return "flag" if name in ADMIN_PARAMS else PARAMS.get(name, "secret")
        case ("databricks_oauth", name):
            return OAUTH_PARAMS.get(name, "secret")
        case _:
            return "secret"


def is_public(path: Path) -> bool:
    """Whether the value at ``path`` may leave the proxy. A field nobody has listed as public stays hidden."""
    match path:
        case ("agent_card_params", name, *_):
            return name in CARD_FIELDS
        case ("litellm_params", first, *rest):
            return _param_kind((first, *rest)) not in _HIDDEN_KINDS
        case (column, *_):
            return column in _PUBLIC_COLUMNS
        case _:
            return False


def public_url(url: str) -> str:
    """Scheme, host, port, and path. Credentials hide in the rest, so an unclear sign-in hides the whole address."""
    try:
        parts: Final = urlsplit(url)
        _ = parts.port
    except ValueError:
        return REDACTED_BY_LITELM_STRING
    written_port: Final = _PORT.search(parts.netloc)
    port: Final = "" if written_port is None else written_port[0]
    # A "/", "?" or "#" inside a password ends the host early, which leaves the "@" behind it.
    after_host: Final = f"{parts.path}{parts.query}{parts.fragment}"
    unclear_sign_in: Final = "@" in after_host or ("@" in url and _URL_CLOSING.search(url) is not None)
    if not parts.hostname or unclear_sign_in:
        return REDACTED_BY_LITELM_STRING
    host: Final = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    scheme: Final = f"{parts.scheme}:" if parts.scheme else ""
    shown: Final = f"{scheme}//{host}{port}{parts.path}"
    hides: Final = parts.username is not None or _PARAMETERS.search(url)
    if hides:
        return f"{_PARAMETERS.split(shown)[0]}?{REDACTED_BY_LITELM_STRING}"
    return url if url.lower() == shown.lower() else shown


def _scheme_start(text: str, begin: int, end: int) -> int:
    return next((i + 1 for i in range(end - 1, begin - 1, -1) if not text[i].isalnum() and text[i] not in "+-."), begin)


def _url_end(text: str, begin: int) -> int:
    """Where a URL ends. Another may follow it directly, but one inside its parameters is part of it."""
    stop: Final = _URL_STOP.search(text, begin)
    if stop is None or stop[0] != "://":
        return len(text) if stop is None else stop.start()
    if not _PARAMETERS.search(text, begin, stop.start()):
        return _scheme_start(text, begin, stop.start())
    closing: Final = _URL_CLOSING.search(text, stop.end())
    return len(text) if closing is None else closing.start()


def _public_address_at(text: str, done: int, separator: re.Match[str]) -> Generator[str, None, int]:
    """The text from ``done`` through the address at ``separator``, cleaned. Returns where that address ends."""
    at: Final = separator.start()
    start: Final = _scheme_start(text, done, at) if separator[0].startswith(":") else at
    end: Final = _url_end(text, separator.end())
    address: Final = text[start:end]
    plain: Final = _PLAIN_ADDRESS.match(text, at)
    yield text[done:start]
    if plain is not None and plain.end() == separator.end():
        yield public_url(address)
    else:
        # ``urlsplit`` does not read the other forms as a browser does, so one with parameters is hidden whole.
        yield REDACTED_BY_LITELM_STRING if _PARAMETERS.search(address) else address
    return end


def _public_pieces(text: str) -> Iterator[str]:
    done = 0  # rebind-ok: how far one pass over the text has come
    for separator in _ADDRESS.finditer(text):
        if separator.start() >= done:
            done = yield from _public_address_at(text, done, separator)
    yield text[done:]


def _clean_urls(text: str) -> str:
    """The text with every URL in it cleaned.

    A password may hold any character, so no rule can say where one ends. It does stand between the start of its
    URL and an "@", so everything from the first URL to the word holding the last "@" is hidden.
    """
    first: Final = _ADDRESS.search(text)
    at: Final = text.rfind("@")
    if first is None or at < first.end():
        return "".join(_public_pieces(text))
    start: Final = _scheme_start(text, 0, first.start()) if first[0].startswith(":") else first.start()
    closing: Final = _URL_CLOSING.search(text, at)
    after: Final = "" if closing is None else "".join(_public_pieces(text[closing.start() :]))
    return f"{text[:start]}{REDACTED_BY_LITELM_STRING}{after}"


def _public_path(text: str) -> str:
    """A path, perhaps after a host, without its parameters."""
    # URLs are cleaned before the cut, which would otherwise take away the "@" that shows a password was there.
    path: Final = _clean_urls(text)
    if text.startswith("//") or _PARAMETERS.search(text) is None:
        return path
    return f"{_PARAMETERS.split(path, maxsplit=1)[0]}?{REDACTED_BY_LITELM_STRING}"


def _public_text(text: str) -> str:
    return _public_path(text) if text.startswith("/") else _clean_urls(text)


def _public_address(text: str) -> str:
    """A setting that holds one address, so nothing else in it can be told apart from a sign-in."""
    if "://" in text or text.startswith("//"):
        return public_url(text)
    return REDACTED_BY_LITELM_STRING if "@" in text else _public_path(text)


def values_inside(value: FrozenJsonValue) -> Sequence[FrozenJsonValue]:
    """``value`` and everything nested in it, each object and list before what it holds."""
    found: Final = [value]
    for item in found:
        if isinstance(item, Mapping):
            found.extend(item.values())
        elif isinstance(item, tuple):
            found.extend(item)
    return found


def shown(value: FrozenJsonValue) -> FrozenJsonValue:
    """A public value without the credentials that URLs inside it may carry."""
    cleaned: Final[dict[int, FrozenJsonValue]] = {}  # mutable-ok: filled from the innermost values outwards
    for item in reversed(values_inside(value)):
        if isinstance(item, str):
            cleaned[id(item)] = _public_text(item)
        elif isinstance(item, Mapping):
            cleaned[id(item)] = MappingProxyType({key: cleaned[id(inner)] for key, inner in item.items()})
        elif isinstance(item, tuple):
            cleaned[id(item)] = tuple(cleaned[id(inner)] for inner in item)
        else:
            cleaned[id(item)] = item
    return cleaned[id(value)]


def _has_shape(kind: ParamKind, value: FrozenJsonValue) -> bool:
    """Whether a public setting holds what its kind says. Anything else could hold a credential."""
    match kind:
        case "names":
            return isinstance(value, tuple) and all(isinstance(item, str) for item in value)
        case "amount" | "count" | "flag":
            return isinstance(value, (bool, int, float)) or (
                isinstance(value, str) and _PLAIN_VALUE.fullmatch(value) is not None
            )
        case "text" | "name" | "path" | "url":
            return isinstance(value, (str, bool, int, float))
        case "oauth" | "secret" | "headers" | "values":
            return False
        case _:
            assert_never(kind)


@dataclass(frozen=True, slots=True)
class Leaf:
    """One setting of an agent: where it is, what it holds, and what of that may be displayed."""

    path: Path
    value: FrozenJsonValue

    @property
    def display(self) -> FrozenJsonValue:
        if self.value is None or self.value == {}:
            return self.value
        if not is_public(self.path):
            return REDACTED_BY_LITELM_STRING
        kind: Final = _param_kind(self.path[1:]) if self.path[0] == "litellm_params" else None
        if kind is not None and not _has_shape(kind, self.value):
            return REDACTED_BY_LITELM_STRING
        if not isinstance(self.value, str):
            return shown(self.value)
        if kind == "url" or self.path == ("agent_card_params", "url"):
            return _public_address(self.value)
        return _public_path(self.value) if kind == "path" else _public_text(self.value)

    @property
    def hides_something(self) -> bool:
        return self.display != self.value


def name_of(path: Path) -> str:
    """``path`` as one string. A dot inside a name is escaped, so two settings never share a name."""
    return ".".join(key.replace("\\", "\\\\").replace(".", "\\.") for key in path)


def leaves(snapshot: AgentSnapshot) -> Mapping[Path, Leaf]:
    """Every setting of an agent by its path. Lists and empty objects are single settings."""
    pending: Final[list[tuple[Path, FrozenJsonValue]]] = [  # mutable-ok: grows while read, so no recursion
        ((), snapshot.columns())
    ]
    found: Final[dict[Path, Leaf]] = {}  # mutable-ok: collects the settings the walk ends on
    for path, value in pending:
        if isinstance(value, Mapping) and value:
            pending.extend(((*path, key), item) for key, item in value.items())
        else:
            found[path] = Leaf(path, value)
    return MappingProxyType(found)
