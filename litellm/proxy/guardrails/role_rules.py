"""What a role sees of a guardrail. A setting is hidden unless it is named here. No I/O."""

from collections.abc import Mapping
from typing import Final
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError

from litellm.proxy.management.roles.untyped import as_fields

_HIDDEN: Final = "[hidden]"
_SHOWN_PARAMS: Final = frozenset({"guardrail", "mode", "default_on"})
# A reviewer judges where a submitted guardrail sends each request.
_SHOWN_PARAMS_TO_REVIEWER: Final = _SHOWN_PARAMS | {"api_base"}
_SHOWN_INFO: Final = frozenset({"description", "params", "team_guardrail"})
_FLAG: Final = TypeAdapter(bool)


def _flag(value: object) -> bool | None:
    """How the gateway reads ``default_on``. A team's submission is saved unchecked, so it may be any text."""
    try:
        return _FLAG.validate_python(value)
    except ValidationError:
        return None


def _destination(address: object) -> str:
    """The host and path that a reviewer judges. A user name or a query can carry a key."""
    try:
        parts: Final = urlsplit(str(address))
        named: Final = bool(parts.scheme and parts.hostname)
    except ValueError:
        return _HIDDEN
    # A login holding an unescaped "/", "?" or "#" ends the host early, which leaves its "@" in a later part.
    if not named or "@" in f"{parts.path}{parts.query}{parts.fragment}":
        return _HIDDEN
    query: Final = f"?{_HIDDEN}" if parts.query else ""
    return f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}{parts.path}{query}"


def _shown_value(name: str, value: object) -> object:
    if name == "api_base":
        return _destination(value)
    if name == "default_on":
        flag: Final = _flag(value)
        return _HIDDEN if flag is None else flag
    return value


def _params_for_role(params: Mapping[str, object], shown: frozenset[str], *, omit_hidden: bool) -> Mapping[str, object]:
    seen: Final = {
        name: _shown_value(name, value) if name in shown else _HIDDEN
        for name, value in params.items()
        if value is not None
    }
    return {name: value for name, value in seen.items() if value != _HIDDEN} if omit_hidden else seen


def guardrail_for_role(
    guardrail: Mapping[str, object], *, reviewing: bool = False, omit_hidden: bool = False
) -> Mapping[str, object]:
    """``guardrail`` without its settings. ``reviewing`` also shows where it sends requests. A hidden setting is marked
    as such, or left out with ``omit_hidden``, for an answer whose settings are typed.
    """
    shown: Final = _SHOWN_PARAMS_TO_REVIEWER if reviewing else _SHOWN_PARAMS
    info: Final = as_fields(guardrail.get("guardrail_info"))
    return {
        **{name: guardrail.get(name) for name in ("guardrail_id", "guardrail_name", "created_at", "updated_at")},
        "litellm_params": _params_for_role(as_fields(guardrail.get("litellm_params")), shown, omit_hidden=omit_hidden),
        "guardrail_info": {name: value for name, value in info.items() if name in _SHOWN_INFO},
    }
