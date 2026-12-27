"""
Tenant-isolation helpers for managed file/batch/vector-store resources.

Returns a Prisma filter and an ownership check that scope managed resources
to the caller's identity: proxy admins see everything, user-keyed callers
see records they created, service-account keys (no user_id) fall back to
the resource's owning team, and keys with neither a user_id nor a team_id
fall back to their own hashed token so they can still reach the resources
they created. Callers with no admin role and no identifying ids at all
are denied so an empty user_id can never select an unscoped query.
"""

from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.types.proxy.auth.user_api_key_auth import (
    UserAPIKeyAuth,
)
from litellm.types.proxy.auth.user_api_key_auth import (
    user_api_key_has_admin_view as _user_has_admin_view,
)


def resolve_resource_owner_id(
    user_api_key_dict: UserAPIKeyAuth,
) -> str | None:
    """Return the identity to stamp on (and match against) a managed
    resource's ``created_by``.

    A key with neither a user_id nor a team_id would otherwise stamp
    ``created_by=None`` and be locked out of its own resources, so it owns
    them under its hashed token instead, using the ``key:`` scope prefix
    already used by ``litellm_core_utils/resource_ownership.py``. ``None``
    means the caller has no usable identity of its own and must fall back
    to team scoping, or be denied.
    """
    if user_api_key_dict.user_id is not None:
        return user_api_key_dict.user_id

    if user_api_key_dict.team_id is not None:
        return None

    token: Final = user_api_key_dict.token or user_api_key_dict.api_key
    if token:
        return f"key:{token}"

    return None


class _Identified(Protocol):
    @property
    def id(self) -> object: ...


def build_list_page(items: Sequence[object], has_more: bool = False) -> dict[str, object]:
    """Build the OpenAI-style paginated list response shape used by managed
    file/batch/vector-store listings. ``first_id`` and ``last_id`` are
    sourced from each item's ``.id`` attribute."""
    return {
        "object": "list",
        "data": items,
        "first_id": require_attributes(items[0], _Identified, "id").id if items else None,
        "last_id": require_attributes(items[-1], _Identified, "id").id if items else None,
        "has_more": has_more,
    }


def build_owner_filter(
    user_api_key_dict: UserAPIKeyAuth,
) -> dict[str, str | Sequence[Mapping[str, str]]] | None:
    """Return a Prisma `where` fragment that scopes a managed-resource listing
    to records the caller is allowed to see.

    - ``{}`` means no scoping (proxy admins).
    - ``{"created_by": <owner_id>}`` for user-keyed callers, and for keys
      with no user_id and no team_id (owner id is their hashed token).
    - ``{"team_id": <team_id>}`` for service-account callers
      that have a team but no user_id.
    - ``{"OR": [...]}`` when the caller has both — listing must include
      both their own resources and team-shared ones so it stays consistent
      with ``can_access_resource``.
    - ``None`` means deny: callers MUST skip the query rather than fall
      back to an unscoped fetch.
    """
    if _user_has_admin_view(user_api_key_dict):
        return {}

    user_id: Final = user_api_key_dict.user_id
    team_id: Final = user_api_key_dict.team_id

    if user_id is not None and team_id is not None:
        return {
            "OR": [
                {"created_by": user_id},
                {"team_id": team_id},
            ]
        }

    if team_id is not None:
        return {"team_id": team_id}

    owner_id: Final = resolve_resource_owner_id(user_api_key_dict)
    if owner_id is not None:
        return {"created_by": owner_id}

    return None


def can_access_resource(
    user_api_key_dict: UserAPIKeyAuth,
    created_by: object,
    resource_team_id: object,
) -> bool:
    """Return True iff the caller may read/modify a managed resource.

    The resource's ``created_by`` and ``team_id`` fields must be non-None
    to match the caller's identity — guarding against the ``None == None``
    bypass that previously let service-account keys read every keyless
    resource.
    """
    if _user_has_admin_view(user_api_key_dict):
        return True

    owner_id: Final = resolve_resource_owner_id(user_api_key_dict)
    if owner_id is not None and created_by is not None and created_by == owner_id:
        return True

    team_id: Final = user_api_key_dict.team_id
    if team_id is not None and resource_team_id is not None and resource_team_id == team_id:
        return True

    return False


def owner_scope(owner_filter: Mapping[str, object]) -> tuple[bool, str | None, str | None]:
    match owner_filter:
        case {"OR": [{"created_by": str() as user_id}, {"team_id": str() as team_id}]}:
            return False, user_id, team_id
        case {"created_by": str() as user_id}:
            return False, user_id, None
        case {"team_id": str() as team_id}:
            return False, None, team_id
        case _:
            return not owner_filter, None, None
