"""
What of LiteLLM's logged call goes to Meteroid: the usage part of its ``StandardLoggingPayload``, never the
messages. Meteroid's LiteLLM endpoint splits it into what it bills (token classes, units, pricing tier, the cost
beyond them) and names the customer, so LiteLLM and Meteroid's own generic-logger endpoint bill a call alike.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import reduce
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.integrations.meteroid import CustomerSource, LoggedUsage

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

# The payload's own fields Meteroid reads.
_CALL_FIELDS: Final = (
    "id",
    "call_type",
    "model",
    "model_group",
    "custom_llm_provider",
    "status",
    "cache_hit",
    "prompt_tokens",
    "completion_tokens",
    "startTime",
    "endTime",
)

# The metadata Meteroid reads each customer source from. Only the configured sources are sent: the others
# (a user's email, a key's name) are not Meteroid's to see.
_SOURCE_METADATA: Final[Mapping[CustomerSource, str]] = MappingProxyType(
    {
        "customer_org_alias": "user_api_key_customer_org_alias",
        "customer_member_id": "user_api_key_customer_member_id",
        "end_user": "user_api_key_end_user_id",
        "team_id": "user_api_key_team_id",
        "team_alias": "user_api_key_team_alias",
        "user_id": "user_api_key_user_id",
        "key_alias": "user_api_key_alias",
    }
)


def _plain(value: object) -> object:
    """A logged value as JSON: LiteLLM logs some usage as pydantic objects."""
    dump: Final[object] = getattr(value, "model_dump", None)
    return dump() if callable(dump) else value


def _step(value: object, key: str) -> object:
    mapping: Final = as_str_mapping(_plain(value))
    return mapping.get(key) if mapping is not None else None


def _at(value: object, *path: str) -> object:
    """The value at ``path``, ``None`` when a step of it is not a mapping."""
    return reduce(_step, path, value)


def decimal_text(value: object) -> str | None:
    """A cost as plain decimal text (``0.00001``, never ``1e-05``), as Meteroid parses it exactly."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        number: Final = Decimal(str(value))
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    text: Final = format(number.normalize(), "f")
    return "0" if text in ("", "-0") else text


def _present(fields: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in fields.items() if value is not None})


def usage_of(payload: Mapping[str, object], call_id: str, sources: Sequence[CustomerSource]) -> LoggedUsage:
    """The usage of a call, under ``call_id``: Meteroid keys its events by it and the call's start. Of who made
    the call, only the identities of ``sources`` are sent, the ones Meteroid names the customer from."""
    metadata: Final = as_str_mapping(_plain(payload.get("metadata"))) or {}
    payer: Final = _at(metadata, "requester_metadata", "payer")
    return _present(
        {
            **{field: _plain(payload.get(field)) for field in _CALL_FIELDS},
            **(_end_user_of(payload) if "end_user" in sources else {}),
            "litellm_call_id": call_id,
            "response_cost": decimal_text(payload.get("response_cost")),
            "cost_breakdown": _present({"service_tier": _at(payload, "cost_breakdown", "service_tier")}) or None,
            "standard_built_in_tools_params": _search_context_size(payload),
            "metadata": _present(
                {
                    "usage_object": _plain(metadata.get("usage_object")),
                    "requester_metadata": {"payer": payer} if isinstance(payer, str) else None,
                    **{_SOURCE_METADATA[source]: metadata.get(_SOURCE_METADATA[source]) for source in sources},
                }
            ),
        }
    )


def _end_user_of(payload: Mapping[str, object]) -> Mapping[str, object]:
    """The call's own fields Meteroid also reads the end user from, beside the key's metadata."""
    return {
        "end_user": payload.get("end_user"),
        "model_parameters": _present({"user": _at(payload, "model_parameters", "user")}) or None,
    }


def _search_context_size(payload: Mapping[str, object]) -> Mapping[str, object] | None:
    size: Final = _at(payload, "standard_built_in_tools_params", "web_search_options", "search_context_size")
    return {"web_search_options": {"search_context_size": size}} if isinstance(size, str) else None


@dataclass(frozen=True, slots=True)
class CustomerIdentities:
    customer_org_alias: str | None
    customer_member_id: str | None
    end_user: str | None
    team_id: str | None
    team_alias: str | None
    user_id: str | None
    key_alias: str | None


def identities_before_call(auth: "UserAPIKeyAuth", body_user: str | None) -> CustomerIdentities:
    """What the call's log will carry, from the authenticated key alone: a request body can name anyone."""
    hierarchy: Final = auth.customer_hierarchy
    return CustomerIdentities(
        customer_org_alias=hierarchy.customer_org_alias if hierarchy else None,
        customer_member_id=hierarchy.customer_member_id if hierarchy else None,
        end_user=auth.end_user_id or body_user,
        team_id=auth.team_id,
        team_alias=auth.team_alias,
        user_id=auth.user_id,
        key_alias=auth.key_alias,
    )


def _identity(identities: CustomerIdentities, source: CustomerSource) -> str | None:
    match source:
        case "customer_org_alias":
            return identities.customer_org_alias
        case "customer_member_id":
            return identities.customer_member_id
        case "end_user":
            return identities.end_user
        case "team_id":
            return identities.team_id
        case "team_alias":
            return identities.team_alias
        case "user_id":
            return identities.user_id
        case "key_alias":
            return identities.key_alias


def customer_of(identities: CustomerIdentities, sources: Sequence[CustomerSource]) -> str | None:
    """The first identity of ``sources`` the call carries, which is the Meteroid customer's alias, as Meteroid
    reads it from the logged call."""
    for source in sources:
        value = _identity(identities, source)
        if value is None or not value.strip():
            continue
        # Taken as written: trimmed, a team id "acme " would be billed to the customer "acme".
        return value if value == value.strip() else None
    return None
