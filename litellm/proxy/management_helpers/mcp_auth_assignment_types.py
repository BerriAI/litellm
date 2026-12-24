"""What a request asks of a holder's account map, what a check answers, and the errors a refusal becomes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.object_permission import StoredProfileGrantError
from litellm.proxy.mcp_server.auth_profile_selection import ProfileRefusal, unusable_profile_detail
from litellm.types.proxy.management_endpoints.key_requests import (
    NewKeyPermission,
    RegenerateKeyRequest,
    UpdateKeyRequest,
)
from litellm.types.proxy.management_endpoints.request_base import LiteLLM_ObjectPermissionBase

_SENT: Final[TypeAdapter[Mapping[str, str] | None]] = TypeAdapter(Mapping[str, str] | None)
SERVER_LIST: Final[TypeAdapter[Sequence[str] | None]] = TypeAdapter(Sequence[str] | None)


@dataclass(frozen=True, slots=True)
class KeepAssignment:
    pass


@dataclass(frozen=True, slots=True)
class ClearAssignment:
    pass


@dataclass(frozen=True, slots=True)
class ReplaceAssignment:
    grants: Mapping[str, str]


RequestedAssignment: TypeAlias = KeepAssignment | ClearAssignment | ReplaceAssignment


@dataclass(frozen=True, slots=True)
class StoredGrant:
    """What a holder's permission row has now. No row, or no map, is an empty map."""

    assignment: Mapping[str, str] | StoredProfileGrantError
    mcp_servers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NothingToWrite:
    pass


@dataclass(frozen=True, slots=True)
class WriteAssignment:
    grants: Mapping[str, str]  # account ids in the accounts' own spelling; empty clears


@dataclass(frozen=True, slots=True)
class NotProxyAdmin:
    pass


@dataclass(frozen=True, slots=True)
class UnknownServer:
    server_id: str


@dataclass(frozen=True, slots=True)
class UnlistedServer:
    """The server is not in the holder's mcp_servers after this edit."""

    server_id: str


AssignmentRefusal: TypeAlias = NotProxyAdmin | UnknownServer | UnlistedServer | ProfileRefusal


class AssignmentNotSaved(HTTPException):
    """The permission row did not take the map. Raised inside the owner's transaction, so it rolls back."""

    def __init__(self) -> None:
        super().__init__(status_code=409, detail="Could not save mcp_auth_profiles. Retry the request.")


def requested_assignment(
    object_permission: LiteLLM_ObjectPermissionBase | Mapping[str, object] | None,
) -> RequestedAssignment:
    """Field left out or no object_permission keeps; null or {} clears; a map replaces the whole map."""
    if isinstance(object_permission, NewKeyPermission) and "mcp_auth_profiles" in object_permission.model_fields_set:
        return _replacing(object_permission.mcp_auth_profiles)
    if isinstance(object_permission, Mapping) and "mcp_auth_profiles" in object_permission:
        return _replacing(_SENT.validate_python(object_permission["mcp_auth_profiles"]))
    return KeepAssignment()


def _replacing(sent: Mapping[str, str] | None) -> RequestedAssignment:
    return ReplaceAssignment(sent) if sent else ClearAssignment()


def refusal_error(refusal: AssignmentRefusal) -> HTTPException:
    """403 for a caller who may not change the map, else 400 naming the server and the reason."""
    match refusal:
        case NotProxyAdmin():
            return HTTPException(status_code=403, detail="Only a proxy admin can set mcp_auth_profiles.")
        case UnknownServer(server_id=server_id):
            return _bad_request(f"MCP server '{server_id}' does not exist")
        case UnlistedServer(server_id=server_id):
            return _bad_request(
                f"Add MCP server '{server_id}' to object_permission.mcp_servers to assign it an account"
            )
        case _:
            return _bad_request(unusable_profile_detail(refusal))


def _bad_request(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def map_to_write(checked: NothingToWrite | WriteAssignment | AssignmentRefusal) -> Mapping[str, str] | None:
    """The map a check says to save, None when there is nothing to write. A refusal is raised."""
    match checked:
        case NothingToWrite():
            return None
        case WriteAssignment(grants=grants):
            return grants
        case _:
            raise refusal_error(checked)


def with_map(info: Mapping[str, object], grants: Mapping[str, str] | StoredProfileGrantError) -> Mapping[str, object]:
    """A key answer with ``grants`` as its permission's account map."""
    permission: Final = as_str_mapping(info.get("object_permission")) or {}
    return {**info, "object_permission": {**permission, "mcp_auth_profiles": grants}}


def sends_accounts(data: UpdateKeyRequest | RegenerateKeyRequest | None) -> bool:
    """Whether the request changes the account map, so what it merges over is read on the writer."""
    return not isinstance(requested_assignment(data.object_permission if data else None), KeepAssignment)


def carrying_accounts(
    rebuilt: Mapping[str, object], sent: LiteLLM_ObjectPermissionBase | None
) -> LiteLLM_ObjectPermissionBase:
    """A rebuilt permission keeps the map the request sent, for the policy hooks and the save."""
    if isinstance(sent, NewKeyPermission) and "mcp_auth_profiles" in sent.model_fields_set:
        return NewKeyPermission.model_validate({**rebuilt, "mcp_auth_profiles": sent.mcp_auth_profiles})
    return LiteLLM_ObjectPermissionBase.model_validate(rebuilt)
