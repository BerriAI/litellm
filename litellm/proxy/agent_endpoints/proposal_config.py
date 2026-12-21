from collections import Counter
from collections.abc import Iterator, Mapping
from itertools import groupby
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
# The proxy resolves these against its own environment, so a proposal must not be able to name one.
_SECRET_REFERENCES: Final = ("os.environ/", "oidc/", "aws_kms/")
_MAP: Final = TypeAdapter(dict[str, object])
_LIST: Final = TypeAdapter(list[object])
_CARD: Final = TypeAdapter(AgentCard)
_HEADERS: Final = TypeAdapter(dict[str, StrictStr | None])
_NAMES: Final = TypeAdapter(list[_Name])
_TEXT: Final[_Kind] = TypeAdapter(str)
_AMOUNT: Final[TypeAdapter[float]] = TypeAdapter(Annotated[float, Field(ge=0, allow_inf_nan=False)])
_COUNT: Final[TypeAdapter[int]] = TypeAdapter(Annotated[int, Field(ge=0)])
_ADDRESS_PART: Final[TypeAdapter[str]] = TypeAdapter(_AddressPart)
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


def _invalid(path: str, *, admin_only: bool = False) -> Refused:
    return Refused(
        "forbidden_field" if admin_only else "invalid_field", "Check the proposed field and submit again.", path
    )


def _check(kind: _Kind, value: object, path: str) -> Refused | None:
    try:
        kind.validate_python(value, strict=True)
    except ValidationError:
        return _invalid(path)
    return None


def _object(value: object, path: str) -> Mapping[str, object] | Refused:
    try:
        return _MAP.validate_python(value, strict=True)
    except ValidationError:
        return _invalid(path)


def _check_names(
    given: Mapping[str, object], allowed: frozenset[str], admin_only: frozenset[str], prefix: str
) -> Refused | None:
    name: Final = min(given.keys() - allowed, default=None)
    return None if name is None else _invalid(f"{prefix}{name}", admin_only=name in admin_only)


def _check_params(value: object, kinds: Mapping[str, ParamKind], path: str) -> Refused | None:
    params: Final = _object(value, path)
    if isinstance(params, Refused):
        return params
    if bad_name := _check_names(params, frozenset(kinds), _ADMIN_ONLY | ADMIN_PARAMS, f"{path}."):
        return bad_name
    for name, item in params.items():
        if item is None:
            continue
        kind = kinds[name]
        field = f"{path}.{name}"
        error = _check_params(item, OAUTH_PARAMS, field) if kind == "oauth" else _check(_KINDS[kind], item, field)
        if error:
            return error
    return None


def _check_card(value: object, live: AgentSnapshot) -> Refused | None:
    path: Final = "agent_card_params"
    card: Final = _object(value, path)
    if isinstance(card, Refused):
        return card
    if bad_name := _check_names(card, _EDITABLE_CARD, CARD_FIELDS, f"{path}."):
        return bad_name
    if not card or not live.agent_card_params:
        return _invalid(path)
    if bad_field := _check(_CARD, card, path):
        return bad_field
    # Validation drops the fields a card does not define, at any depth.
    for name, known in _CARD.validate_python(card).items():
        if known != card[name]:
            return _invalid(f"{path}.{name}")
    return None


def _check_change(change: Mapping[str, object], live: AgentSnapshot) -> Refused | None:
    if not change:
        return _invalid("change")
    if bad_name := _check_names(change, _EDITABLE, _ADMIN_ONLY, ""):
        return bad_name
    if "agent_card_params" in change and (bad_card := _check_card(change["agent_card_params"], live)):
        return bad_card
    if change.get("litellm_params") is not None:
        if bad_params := _check_params(change["litellm_params"], PARAMS, "litellm_params"):
            return bad_params
    elif "litellm_params" in change and live:
        current: Final = live.litellm_params
        if current and current.keys() - PARAMS.keys():
            return _invalid("litellm_params", admin_only=True)
    if change.get("static_headers") is not None and (
        bad_headers := _check(_HEADERS, change["static_headers"], "static_headers")
    ):
        return bad_headers
    if change.get("extra_headers") is not None and (
        bad_forwarded := _check(_NAMES, change["extra_headers"], "extra_headers")
    ):
        return bad_forwarded
    return None


def _text(value: str, previous: FrozenJsonValue, path: str) -> FrozenJsonValue | Refused:
    if value == REDACTED_BY_LITELM_STRING and previous not in (None, value):
        return previous
    if REDACTED_BY_LITELM_STRING in value or "\x00" in value or value.strip().startswith(_SECRET_REFERENCES):
        return _invalid(path)
    return value


def _values(items: Iterator[FrozenJsonValue | Refused]) -> tuple[FrozenJsonValue, ...] | Refused:
    groups: Final = groupby(items, lambda item: item if isinstance(item, Refused) else None)
    first, valid = next(groups, (None, ()))
    if first:
        return first
    values: Final = tuple(item for item in valid if not isinstance(item, Refused))
    failure, _ = next(groups, (None, ()))
    return failure or values


def _merged(
    value: object, previous: FrozenJsonValue, path: str, *, depth: int = 0, whole: bool = False
) -> FrozenJsonValue | Refused:
    """Apply a change to the value it edits: objects merge, null removes, and a marker keeps what it stands for.

    A list is replaced ``whole``, so a null inside one is a value like any other.
    """
    if depth > _MAX_DEPTH:
        return _invalid(path)
    given: Final = as_str_mapping(value)
    if given is not None:
        old: Final[Mapping[str, FrozenJsonValue]] = previous if isinstance(previous, Mapping) else {}
        new: Final = _object(given, path)
        if isinstance(new, Refused):
            return new
        for name in new:
            checked = _text(name, None, path)
            if isinstance(checked, Refused):
                return checked
        names: Final = tuple(name for name, item in new.items() if whole or item is not None)
        edits: Final = _values(
            _merged(new[name], old.get(name), f"{path}.{name}", depth=depth + 1, whole=whole) for name in names
        )
        if isinstance(edits, Refused):
            return edits
        return {
            **{name: item for name, item in old.items() if name not in new and not whole},
            **dict(zip(names, edits, strict=True)),
        }
    if isinstance(value, list):
        items: Final = previous if isinstance(previous, tuple) else ()
        return _values(
            _merged(item, items[i] if i < len(items) else None, f"{path}[{i}]", depth=depth + 1, whole=True)
            for i, item in enumerate(_LIST.validate_python(value))
        )
    if isinstance(value, str):
        return _text(value, previous, path)
    if value is None or isinstance(value, (int, float)):
        return value
    return _invalid(path)


def _respelled(headers: object, live: FrozenJsonValue, path: str) -> object:
    """``headers`` by the names the agent already uses, since HTTP ignores their case."""
    stored: Final[frozenset[str]] = (
        frozenset(name for name in live if isinstance(name, str)) if isinstance(live, (Mapping, tuple)) else frozenset()
    )
    counts: Final = Counter(name.lower() for name in stored)
    known: Final = {name.lower(): name for name in stored}

    given: Final = as_str_mapping(headers)
    names: Final = _NAMES.validate_python(headers) if isinstance(headers, list) else tuple(given or ())
    if any(name not in stored and counts[name.lower()] > 1 for name in names):
        return _invalid(path)

    def spelling(name: str) -> str:
        return name if name in stored else known.get(name.lower(), name)

    if isinstance(headers, list):
        return [spelling(name) for name in names]
    if given is None:
        return headers
    if len({name.lower() for name in given}) < len(given):
        return _invalid(path)
    return {spelling(name): value for name, value in given.items()}


def _with_known_headers(column: str, value: object, live: FrozenJsonValue) -> object:
    if column in ("static_headers", "extra_headers"):
        return _respelled(value, live, column)
    params: Final = as_str_mapping(value) if column == "litellm_params" else None
    if params is None or "extra_headers" not in params:
        return value
    stored: Final = live.get("extra_headers") if isinstance(live, Mapping) else None
    headers: Final = _respelled(params["extra_headers"], stored, "litellm_params.extra_headers")
    return headers if isinstance(headers, Refused) else {**params, "extra_headers": headers}


def _in_stored_terms(change: Mapping[str, object], served_at: str) -> Mapping[str, object]:
    """``change`` without the proxy's own address, which members read in place of the agent's."""
    card: Final = as_str_mapping(change.get("agent_card_params"))
    if card is None or card.get("url") != served_at:
        return change
    others: Final = {name: value for name, value in change.items() if name != "agent_card_params"}
    rest: Final = {name: value for name, value in card.items() if name != "url"}
    return {**others, "agent_card_params": rest} if rest else others


def _proposed(change: Mapping[str, object], live: AgentSnapshot) -> AgentSnapshot | Refused:
    if error := _check_change(change, live):
        return error
    current: Final = live.columns()

    def edit(column: str) -> FrozenJsonValue | Refused:
        value: Final = _with_known_headers(column, change[column], current[column])
        return value if isinstance(value, Refused) else _merged(value, current[column], column)

    columns: Final = tuple(_EDITABLE & change.keys())
    edits: Final = _values(edit(column) for column in columns)
    if isinstance(edits, Refused):
        return edits
    try:
        candidate: Final = AgentSnapshot.from_mapping(
            {**current, **dict(zip(columns, edits, strict=True))}
        ).normalized()
        # Not every Python number can be written as JSON, so a candidate counts only once it has been.
        canonical_json_bytes(candidate)
    except (TypeError, ValueError):
        return _invalid("change")
    return candidate


def _accepted(live: AgentSnapshot, candidate: AgentSnapshot) -> AgentSnapshot | Refused:
    if len(canonical_json_bytes(candidate)) > MAX_CONFIG_BYTES:
        return Refused("config_too_large", "Reduce the proposed configuration to 256 KiB or less.", "change")
    return check_destinations(live, candidate) or check_own_key(live, candidate) or candidate


def edited(
    live: AgentSnapshot, change: Mapping[str, object], *, agent_id: str, proxy_url: str
) -> AgentSnapshot | Refused:
    """The agent as it would be after ``change``, or why its author may not propose that."""
    candidate: Final = _proposed(_in_stored_terms(change, f"{proxy_url}/a2a/{agent_id}"), live)
    return candidate if isinstance(candidate, Refused) else _accepted(live, candidate)
