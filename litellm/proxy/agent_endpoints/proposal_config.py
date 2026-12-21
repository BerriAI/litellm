from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Final, Protocol, TypeAlias

from pydantic import (
    Field,
    StrictStr,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.a2a.agent_card import merge_agent_card, normalize_protocol_version
from litellm.proxy.agent_endpoints.agent_destinations import check_destinations, check_own_key
from litellm.proxy.agent_endpoints.agent_fields import ADMIN_PARAMS, CARD_FIELDS, OAUTH_PARAMS, PARAMS, ParamKind
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, FrozenJsonValue, canonical_json_bytes
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.types.agents import AgentCard


class _Kind(Protocol):
    def validate_python(self, object: object, /, *, strict: bool | None = None) -> object: ...


_Name: TypeAlias = Annotated[str, StringConstraints(pattern=r"\S")]
# Providers put these into a host name, where a separator would name another host.
_AddressPart: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[^/\\?#@\s]*$")]
MAX_CONFIG_BYTES: Final = 262_144
_MAX_DEPTH: Final = 64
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
_REQUIRED_SKILL: Final = frozenset(("id", "name", "description", "tags"))
_REQUIRED_PROVIDER: Final = frozenset(("organization", "url"))
_INTERFACE: Final = frozenset(("url", "protocolVersion", "protocolBinding", "tenant"))
# The proxy resolves these against its own environment, so a proposal must not be able to name one.
_SECRET_REFERENCES: Final = ("os.environ/", "oidc/", "aws_kms/")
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
        self.refusal: Final = Refused(
            "forbidden_field" if admin_only else "invalid_field", "Check the proposed field and submit again.", path
        )


def _check(kind: _Kind, value: object, path: str) -> None:
    try:
        kind.validate_python(value, strict=True)
    except ValidationError:
        raise _Invalid(path) from None


def _object(value: object, path: str) -> Mapping[str, object]:
    _check(_MAP, value, path)
    return _MAP.validate_python(value)


def _check_names(given: Mapping[str, object], allowed: frozenset[str], admin_only: frozenset[str], prefix: str) -> None:
    for name in sorted(given.keys() - allowed):
        raise _Invalid(f"{prefix}{name}", admin_only=name in admin_only)


def _check_params(value: object, kinds: Mapping[str, ParamKind], path: str) -> None:
    params: Final = _object(value, path)
    _check_names(params, frozenset(kinds), _ADMIN_ONLY | ADMIN_PARAMS, f"{path}.")
    for name, item in params.items():
        if item is None:
            continue
        _check(_KINDS[kinds[name]], item, f"{path}.{name}")
        if kinds[name] == "oauth":
            _check_params(item, OAUTH_PARAMS, f"{path}.{name}")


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
    validated: Final = _CARD.validate_python(card)
    if any(not _REQUIRED_SKILL.issubset(skill) for skill in validated.get("skills", ())):
        raise _Invalid(f"{path}.skills")
    provider: Final = validated.get("provider")
    if provider is not None and not _REQUIRED_PROVIDER.issubset(provider):
        raise _Invalid(f"{path}.provider")
    # Validation drops the fields a card does not define, at any depth.
    for name, known in validated.items():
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
        _check_params(change["litellm_params"], PARAMS, "litellm_params")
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
    if REDACTED_BY_LITELM_STRING in value or "\x00" in value or value.strip().startswith(_SECRET_REFERENCES):
        raise _Invalid(path)
    return value


def _merged(
    value: object, previous: FrozenJsonValue, path: str, *, depth: int = 0, whole: bool = False
) -> FrozenJsonValue:
    """Apply a change to the value it edits: objects merge, null removes, and a marker keeps what it stands for.

    A list is replaced ``whole``, so a null inside one is a value like any other.
    """
    if depth > _MAX_DEPTH:
        raise _Invalid(path)
    given: Final = as_str_mapping(value)
    if given is not None:
        old: Final[Mapping[str, FrozenJsonValue]] = previous if isinstance(previous, Mapping) else {}
        new: Final = _object(given, path)
        for name in new:
            _text(name, None, path)
        return {
            **{name: item for name, item in old.items() if name not in new and not whole},
            **{
                name: _merged(item, old.get(name), f"{path}.{name}", depth=depth + 1, whole=whole)
                for name, item in new.items()
                if whole or item is not None
            },
        }
    if isinstance(value, list):
        items: Final = previous if isinstance(previous, tuple) else ()
        return tuple(
            _merged(item, items[i] if i < len(items) else None, f"{path}[{i}]", depth=depth + 1, whole=True)
            for i, item in enumerate(_LIST.validate_python(value))
        )
    if isinstance(value, str):
        return _text(value, previous, path)
    if value is None or isinstance(value, (int, float)):
        return value
    raise _Invalid(path)


def _respelled(headers: object, live: FrozenJsonValue, path: str) -> object:
    """``headers`` by the names the agent already uses, since HTTP ignores their case."""
    given: Final = as_str_mapping(headers)
    if given is None:
        return headers
    if len({name.lower() for name in given}) < len(given):
        raise _Invalid(path)
    known: Final = {name.lower(): name for name in live} if isinstance(live, Mapping) else {}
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


def _proposed(change: Mapping[str, object], live: AgentSnapshot | None) -> AgentSnapshot:
    _check_change(change, live)
    base: Final = live or AgentSnapshot(str(_merged(change["agent_name"], None, "agent_name")))
    current: Final = base.columns()
    edits: Final = {
        name: _merged(_with_known_headers(name, change[name], current[name]), current[name], name)
        for name in _EDITABLE & change.keys()
    }
    try:
        candidate: Final = AgentSnapshot.from_mapping({**current, **edits}).normalized()
        # Not every Python number can be written as JSON, so a candidate counts only once it has been.
        canonical_json_bytes(candidate)
    except (TypeError, ValueError):
        raise _Invalid("change") from None
    return candidate


def _accepted(live: AgentSnapshot | None, candidate: AgentSnapshot) -> AgentSnapshot | Refused:
    if len(canonical_json_bytes(candidate)) > MAX_CONFIG_BYTES:
        return Refused("config_too_large", "Reduce the proposed configuration to 256 KiB or less.", "change")
    return check_destinations(live, candidate) or check_own_key(live, candidate) or candidate


def edited(
    live: AgentSnapshot, change: Mapping[str, object], *, agent_id: str, proxy_url: str
) -> AgentSnapshot | Refused:
    """The agent as it would be after ``change``, or why its author may not propose that."""
    try:
        return _accepted(live, _proposed(_in_stored_terms(change, f"{proxy_url}/a2a/{agent_id}"), live))
    except _Invalid as exc:
        return exc.refusal


def created(change: Mapping[str, object], *, agent_id: str, proxy_url: str) -> AgentSnapshot | Refused:
    """The new agent ``change`` describes, with the card the proxy will serve for it under ``agent_id``."""
    try:
        new: Final = _proposed(change, None)
    except _Invalid as exc:
        return exc.refusal
    card: Final = _MAP.validate_json(canonical_json_bytes(new.agent_card_params or {}))
    served: Final = (
        merge_agent_card(
            card,
            proxy_url=f"{proxy_url}/a2a/{agent_id}",
            proxy_base_url=proxy_url,
            name=None if card.get("name") else new.agent_name,
        )
        if card
        else card
    )
    complete: Final = AgentSnapshot.from_mapping(
        {
            "agent_name": new.agent_name,
            "agent_card_params": served,
            "litellm_params": new.litellm_params or {},
            "static_headers": new.static_headers,
            "extra_headers": new.extra_headers,
        }
    )
    return _accepted(None, complete.normalized())
