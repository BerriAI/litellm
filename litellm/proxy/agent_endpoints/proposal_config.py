from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Final, Protocol, TypeAlias

from pydantic import Field, StrictStr, StringConstraints, TypeAdapter, ValidationError

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.a2a.agent_card import merge_agent_card, normalize_protocol_version
from litellm.proxy.agent_endpoints.agent_fields import (
    ADMIN_PARAMS,
    CARD_FIELDS,
    OAUTH_PARAMS,
    PARAMS,
    SECRET_REFERENCES,
    ParamKind,
)
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, FrozenJsonValue, canonical_json_bytes
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.types.agents import AgentCard


class _Kind(Protocol):
    def validate_python(self, object: object, /, *, strict: bool | None = None) -> object: ...


# Where a merged value goes, what was sent and stored there, its path, whether nulls stay, and its depth.
_Step: TypeAlias = tuple[dict[str, object], str, object, FrozenJsonValue, str, bool, int]
_Name: TypeAlias = Annotated[str, StringConstraints(pattern=r"\S")]
# Providers put these into a host name, where a separator would name another host.
_AddressPart: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[^/\\?#@\s]*$")]
_MAX_CONFIG_BYTES: Final = 262_144
_MAX_DEPTH: Final = 64
_MAX_NAMES: Final = 1_048_576
# A save keeps only an approximation of a whole number outside these.
_SMALLEST: Final = -(2**63)
_LARGEST: Final = 2**64 - 1
_CHECK_FIELD: Final = "Check the proposed field and submit again."
_EDITABLE: Final = frozenset(("agent_card_params", "litellm_params", "static_headers", "extra_headers"))
_ADMIN_ONLY: Final = frozenset(
    "agent_name kill_switch enabled execution_mode identity_managed identity access_group_ids agent_access_groups "
    "object_permission object_permission_id rpm_limit tpm_limit session_rpm_limit session_tpm_limit "
    "version spend agent_id created_by updated_by".split()
)
_EDITABLE_CARD: Final = frozenset(("description", "url", "skills"))
_REQUIRED_CARD: Final = frozenset(
    "name description url version capabilities defaultInputModes defaultOutputModes skills".split()
)
_INTERFACE: Final = frozenset(("url", "protocolVersion", "protocolBinding", "tenant"))
_MAP: Final = TypeAdapter(dict[str, object])
_LIST: Final = TypeAdapter(list[object])
_CARD: Final = TypeAdapter(AgentCard)
_INTERFACES: Final = TypeAdapter(list[dict[str, object]])
_HEADERS: Final = TypeAdapter(dict[str, StrictStr | None])
_NAMES: Final = TypeAdapter(list[_Name])
_TEXT: Final[_Kind] = TypeAdapter(str)
_ADDRESS_PART: Final[TypeAdapter[str]] = TypeAdapter(_AddressPart)
_NAME: Final[TypeAdapter[str]] = TypeAdapter(_Name)
_AMOUNT: Final[TypeAdapter[float]] = TypeAdapter(Annotated[float, Field(ge=0, allow_inf_nan=False)])
_COUNT: Final[TypeAdapter[int]] = TypeAdapter(Annotated[int, Field(ge=0)])
_FLAG: Final[_Kind] = TypeAdapter(bool)
_KINDS: Final[Mapping[ParamKind, _Kind]] = MappingProxyType(
    {
        "text": _TEXT,
        "name": _ADDRESS_PART,
        "path": _TEXT,
        "url": _TEXT,
        "secret": _TEXT,
        "amount": _AMOUNT,
        "count": _COUNT,
        "flag": _FLAG,
        "names": _NAMES,
        "headers": _HEADERS,
        "values": _MAP,
        "oauth": _MAP,
    }
)


class _Invalid(Exception):
    def __init__(self, path: str, *, admin_only: bool = False) -> None:
        super().__init__(path)
        # A name may hold half of a surrogate pair, which no response can carry.
        field: Final = path.encode(errors="backslashreplace").decode()
        self.refusal: Final = Refused("forbidden_field" if admin_only else "invalid_field", _CHECK_FIELD, field)


def _check(kind: _Kind, value: object, path: str) -> None:
    try:
        kind.validate_python(value, strict=True)
    except ValidationError:
        raise _Invalid(path) from None


def _names_too_long(change: Mapping[str, object]) -> bool:
    """Whether the full names of everything in ``change``, such as ``litellm_params.model``, are too long together.

    A type error or a review spells out a full name per value, so one long name around many values would become far
    larger than the change itself.
    """
    total = 0  # rebind-ok: a running sum, so the walk can stop early
    pending: Final[list[tuple[int, object]]] = [(0, change)]  # mutable-ok: a stack, so no recursion
    while pending and total <= _MAX_NAMES:
        length, item = pending.pop()
        total += length
        inside = as_str_mapping(item)
        if inside is not None:
            pending.extend((length + 1 + len(name), inner) for name, inner in inside.items())
        elif isinstance(item, list):
            pending.extend((length + 2 + len(str(i)), inner) for i, inner in enumerate(_LIST.validate_python(item)))
    return total > _MAX_NAMES


def _object(value: object, path: str) -> Mapping[str, object]:
    _check(_MAP, value, path)
    return _MAP.validate_python(value)


def _check_names(given: Mapping[str, object], allowed: frozenset[str], admin_only: frozenset[str], prefix: str) -> None:
    for name in sorted(given.keys() - allowed):
        raise _Invalid(f"{prefix}{name}", admin_only=name in admin_only)


def _check_params(value: object, kinds: Mapping[str, ParamKind], path: str) -> Mapping[str, object]:
    params: Final = _object(value, path)
    _check_names(params, frozenset(kinds), _ADMIN_ONLY | ADMIN_PARAMS, f"{path}.")
    for name, item in params.items():
        if item is not None:
            _check(_KINDS[kinds[name]], item, f"{path}.{name}")
    return params


def _check_card(value: object, live: AgentSnapshot | None) -> None:
    path: Final = "agent_card_params"
    if value is None and live is None:
        return
    card: Final = _object(value, path)
    _check_names(card, CARD_FIELDS if live is None else _EDITABLE_CARD, CARD_FIELDS, f"{path}.")
    if not card or (live is not None and not live.agent_card_params):
        raise _Invalid(path)
    if live is None and not card.keys() >= _REQUIRED_CARD:
        raise _Invalid(path)
    if "protocolVersion" in card and normalize_protocol_version(card["protocolVersion"]) is None:
        raise _Invalid(f"{path}.protocolVersion")
    if "supportedInterfaces" in card:
        _check(_INTERFACES, card["supportedInterfaces"], f"{path}.supportedInterfaces")
        for interface in _INTERFACES.validate_python(card["supportedInterfaces"]):
            if not isinstance(interface.get("url"), str) or interface.keys() - _INTERFACE:
                raise _Invalid(f"{path}.supportedInterfaces")
    _check(_CARD, card, path)
    # Validation drops the fields a card does not define, at any depth.
    for name, known in _CARD.validate_python(card).items():
        if known != card[name]:
            raise _Invalid(f"{path}.{name}")


def _check_change(change: Mapping[str, object], live: AgentSnapshot | None) -> None:
    if not change:
        raise _Invalid("change")
    _check_names(change, _EDITABLE if live else _EDITABLE | {"agent_name"}, _ADMIN_ONLY, "")
    if live is None:
        _check(_NAME, change.get("agent_name"), "agent_name")
    if "agent_card_params" in change:
        _check_card(change["agent_card_params"], live)
    if change.get("litellm_params") is not None:
        params: Final = _check_params(change["litellm_params"], PARAMS, "litellm_params")
        if params.get("databricks_oauth") is not None:
            _check_params(params["databricks_oauth"], OAUTH_PARAMS, "litellm_params.databricks_oauth")
    elif "litellm_params" in change and live:
        current: Final = live.litellm_params
        if current and current.keys() - PARAMS.keys():
            raise _Invalid("litellm_params", admin_only=True)
    if change.get("static_headers") is not None:
        _check(_HEADERS, change["static_headers"], "static_headers")
    if change.get("extra_headers") is not None:
        _check(_NAMES, change["extra_headers"], "extra_headers")


def _text(value: str, previous: FrozenJsonValue, path: str) -> FrozenJsonValue:
    if value == REDACTED_BY_LITELM_STRING and previous not in (None, value):
        return previous
    if REDACTED_BY_LITELM_STRING in value or "\x00" in value or value.strip().startswith(SECRET_REFERENCES):
        raise _Invalid(path)
    return value


def _as_stored(number: float) -> float:
    """``number`` as a save gives it back: with no negative zero, and a large whole one written out as an integer."""
    if number.is_integer() and abs(number) >= 1e16 and _SMALLEST <= number <= _LARGEST:
        return int(number)
    return number + 0.0


def _kept_exactly(number: int, stored: FrozenJsonValue) -> bool:
    """Whether a save gives ``number`` back unchanged. One the agent already holds is not the caller's to fix."""
    return number == stored or _SMALLEST <= number <= _LARGEST


def _merged(value: object, previous: FrozenJsonValue, path: str) -> object:
    """Apply a change to the value it edits: objects merge, null removes, and a marker keeps what it stands for.

    A list is replaced whole, so a null inside one is a value like any other.
    """
    root: Final[dict[str, object]] = {}  # mutable-ok: the result is filled from the outside inwards
    lists: Final[list[tuple[dict[str, object], str]]] = []  # mutable-ok: where a list is still a dict of its items
    pending: Final[list[_Step]] = [(root, "", value, previous, path, False, 0)]  # mutable-ok: a stack, so no recursion
    while pending:
        into, key, item, old, at, whole, depth = pending.pop()
        if depth > _MAX_DEPTH:
            raise _Invalid(at)
        given = as_str_mapping(item)
        if given is not None:
            stored: Mapping[str, FrozenJsonValue] = old if isinstance(old, Mapping) else {}
            new = _object(given, at)
            for name in new:
                _text(name, None, at)
            sent = {name: inner for name, inner in new.items() if whole or inner is not None}
            kept = {name: inner for name, inner in stored.items() if name not in new and not whole}
            filled: dict[str, object] = {**kept, **dict.fromkeys(sent)}  # mutable-ok: later steps fill it
            into[key] = filled
            pending.extend(
                (filled, name, inner, stored.get(name), f"{at}.{name}", whole, depth + 1)
                for name, inner in reversed(sent.items())
            )
        elif isinstance(item, list):
            items: tuple[FrozenJsonValue, ...] = old if isinstance(old, tuple) else ()
            inners = _LIST.validate_python(item)
            listed: dict[str, object] = {str(i): None for i in range(len(inners))}  # mutable-ok: later steps fill it
            into[key] = listed
            lists.append((into, key))
            pending.extend(
                (listed, str(i), inner, items[i] if i < len(items) else None, f"{at}[{i}]", True, depth + 1)
                for i, inner in reversed(tuple(enumerate(inners)))
            )
        elif isinstance(item, str):
            into[key] = _text(item, old, at)
        elif isinstance(item, float):
            into[key] = _as_stored(item)
        elif item is None or (isinstance(item, int) and _kept_exactly(item, old)):
            into[key] = item
        else:
            raise _Invalid(at)
    for into, key in reversed(lists):
        into[key] = list(_MAP.validate_python(into[key]).values())
    return root[""]


def _respelled(headers: object, live: FrozenJsonValue, path: str) -> object:
    """``headers`` by the names the agent already uses, since HTTP ignores their case."""
    given: Final = as_str_mapping(headers)
    if given is None:
        return headers
    names: Final = {name.lower() for name in given}
    stored: Final = tuple(live) if isinstance(live, Mapping) else ()
    known: Final = {name.lower(): name for name in stored}
    # Two spellings of one header cannot be told apart, so changing one would leave the other in use.
    if len(names) < len(given) or any(name.lower() in names and known[name.lower()] != name for name in stored):
        raise _Invalid(path)
    return {known.get(name.lower(), name): value for name, value in given.items()}


def _with_known_headers(column: str, value: object, live: FrozenJsonValue) -> object:
    if column == "static_headers":
        return _respelled(value, live, column)
    params: Final = as_str_mapping(value) if column == "litellm_params" else None
    if params is None or "extra_headers" not in params:
        return value
    stored: Final = live.get("extra_headers") if isinstance(live, Mapping) else None
    return {**params, "extra_headers": _respelled(params["extra_headers"], stored, "litellm_params.extra_headers")}


def _in_stored_terms(change: Mapping[str, object], served_at: str) -> Mapping[str, object]:
    """``change`` without the proxy's own address, which members read in place of the agent's."""
    card: Final = as_str_mapping(change.get("agent_card_params"))
    if card is None or card.get("url") != served_at:
        return change
    others: Final = {name: value for name, value in change.items() if name != "agent_card_params"}
    rest: Final = {name: value for name, value in card.items() if name != "url"}
    return {**others, "agent_card_params": rest} if rest else others


def _applied(live: AgentSnapshot | None, change: Mapping[str, object]) -> AgentSnapshot:
    _check_change(change, live)
    base: Final = live or AgentSnapshot(str(_merged(change["agent_name"], None, "agent_name")))
    current: Final = base.columns()
    # A member is never shown which headers are forwarded, not even as a marker, so a marker there stands for nothing.
    previous: Final = {**current, "extra_headers": None}
    edits: Final = {
        name: _merged(_with_known_headers(name, change[name], current[name]), previous[name], name)
        for name in _EDITABLE & change.keys()
    }
    return AgentSnapshot.from_mapping({**current, **edits}).normalized()


def _new_agent(change: Mapping[str, object], served_at: str, proxy_url: str) -> AgentSnapshot:
    """The agent ``change`` describes, with the card the proxy will serve for it."""
    new: Final = _applied(None, change)
    card: Final = _MAP.validate_json(canonical_json_bytes(new.agent_card_params or {}))
    served: Final = (
        merge_agent_card(
            card, proxy_url=served_at, proxy_base_url=proxy_url, name=None if card.get("name") else new.agent_name
        )
        if card
        else card
    )
    return AgentSnapshot.from_mapping(
        {**new.columns(), "agent_card_params": served, "litellm_params": new.litellm_params or {}}
    ).normalized()


def proposed(
    live: AgentSnapshot | None, change: Mapping[str, object], *, agent_id: str, proxy_url: str
) -> AgentSnapshot | Refused:
    """The agent as it would be after a member's ``change``, or why they may not propose it. Never raises.

    ``live`` is None for a new agent. Only the card, the provider settings and the headers can change, and a new agent
    is also named. Where the result would send credentials is not checked here: ``refused_address`` does that.
    """
    served_at: Final = f"{proxy_url}/a2a/{agent_id}"
    if _names_too_long(change):
        return Refused("config_too_large", "Send fewer settings, or shorten their names.", "change")
    try:
        candidate: Final = (
            _new_agent(change, served_at, proxy_url)
            if live is None
            else _applied(live, _in_stored_terms(change, served_at))
        )
        # Not every Python number or string can be written as JSON, so a candidate counts only once it has been.
        size: Final = len(canonical_json_bytes(candidate))
    except _Invalid as exc:
        return exc.refusal
    except (TypeError, ValueError):
        return Refused("invalid_field", _CHECK_FIELD, "change")
    if size > _MAX_CONFIG_BYTES:
        return Refused("config_too_large", "Reduce the proposed configuration to 256 KiB or less.", "change")
    return candidate
