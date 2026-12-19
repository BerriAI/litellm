"""What a role may do to a guardrail, and what it sees of one. Anything not listed needs a proxy admin. No I/O."""

from collections.abc import Iterable, Mapping
from typing import Final

from pydantic import BaseModel

from litellm.proxy.management.roles.authorize import Needs, NeedsPermissions, NeedsProxyAdmin
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management.roles.untyped import is_list, is_mapping
from litellm.types.guardrails import SupportedGuardrailIntegrations

HIDDEN: Final = "[hidden]"
_ENVIRONMENT_REFERENCE: Final = "os.environ/"
_BUILT_IN: Final = frozenset(integration.value for integration in SupportedGuardrailIntegrations)
_SHOWN_PARAMS: Final = frozenset({"guardrail", "mode", "default_on"})
_SHOWN_INFO: Final = frozenset({"description", "params", "team_guardrail"})


def _names_a_gateway_variable(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().startswith(_ENVIRONMENT_REFERENCE)
    if is_mapping(value):
        return any(map(_names_a_gateway_variable, value.values()))
    return is_list(value) and any(map(_names_a_gateway_variable, value))


def as_fields(value: object) -> Mapping[str, object]:
    """The settings a caller sent or a row holds. One sent as null is kept: it clears what is stored."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_unset=True)
    return {str(key): item for key, item in value.items()} if is_mapping(value) else {}


def decide_needs(
    params: Mapping[str, object], submitted_by: object, caller_id: str | None, *, approving: bool
) -> Needs:
    """Nobody decides their own submission, and an unknown submitter could be the reviewer."""
    own: Final = not submitted_by or submitted_by == caller_id
    reaches_the_gateway: Final = params.get("guardrail") not in _BUILT_IN or _names_a_gateway_variable(params)
    if own or (approving and reaches_the_gateway):
        return NeedsProxyAdmin()
    return NeedsPermissions(frozenset({Permission.GUARDRAIL_APPROVE}))


def shown_params(params: Mapping[str, object]) -> Mapping[str, object]:
    """A team's submission is saved unchecked, so its ``default_on`` may be text, which the answer cannot hold."""
    shown: Final = {name: value for name, value in params.items() if name in _SHOWN_PARAMS and value is not None}
    return {name: value for name, value in shown.items() if name != "default_on" or isinstance(value, bool)}


def params_for_role(params: Mapping[str, object], also_shown: Iterable[str] = ()) -> Mapping[str, object]:
    shown: Final = _SHOWN_PARAMS.union(also_shown)
    return {name: value if name in shown else HIDDEN for name, value in params.items() if value is not None}


def info_for_role(info: object) -> Mapping[str, object]:
    return {name: value for name, value in as_fields(info).items() if name in _SHOWN_INFO}
