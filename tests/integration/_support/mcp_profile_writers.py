from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from integration._support.mcp_profile_matrix import AGENT_CARD, ProfileRig
from pydantic import JsonValue

WriterKind = Literal[
    "key-create", "key-update", "key-bulk", "team-create", "team-update", "agent-create", "agent-put", "agent-patch"
]
WRITERS: Final[tuple[WriterKind, ...]] = (
    "key-create",
    "key-update",
    "key-bulk",
    "team-create",
    "team-update",
    "agent-create",
    "agent-put",
    "agent-patch",
)
CREATES: Final = frozenset({"key-create", "team-create", "agent-create"})

_STORED: Final = {
    "key": 'SELECT p.mcp_auth_profiles FROM "LiteLLM_VerificationToken" o '
    'LEFT JOIN "LiteLLM_ObjectPermissionTable" p ON p.object_permission_id = o.object_permission_id '
    "WHERE o.key_alias = %s",
    "team": 'SELECT p.mcp_auth_profiles FROM "LiteLLM_TeamTable" o '
    'LEFT JOIN "LiteLLM_ObjectPermissionTable" p ON p.object_permission_id = o.object_permission_id '
    "WHERE o.team_alias = %s",
    "agent": 'SELECT p.mcp_auth_profiles FROM "LiteLLM_AgentsTable" o '
    'LEFT JOIN "LiteLLM_ObjectPermissionTable" p ON p.object_permission_id = o.object_permission_id '
    "WHERE o.agent_name = %s",
}


@dataclass(frozen=True, slots=True)
class Attempt:
    status: int
    text: str


@dataclass(frozen=True, slots=True)
class Handle:
    """What a writer needs to send its grant: the owner it prepared, or the label a creation will use."""

    kind: WriterKind
    label: str
    reach: tuple[str, ...]
    key: str | None = None
    team_id: str | None = None
    agent_id: str | None = None


def owner_family(kind: WriterKind) -> str:
    return kind.split("-")[0]


def permission(reach: Sequence[str], grants: Mapping[str, str] | None) -> dict[str, JsonValue]:
    return {"mcp_servers": list(reach), **({} if grants is None else {"mcp_auth_profiles": dict(grants)})}


def _agent_body(label: str, reach: Sequence[str], grants: Mapping[str, str] | None) -> dict[str, JsonValue]:
    return {"agent_name": label, "agent_card_params": dict(AGENT_CARD), "object_permission": permission(reach, grants)}


def prepare(rig: ProfileRig, kind: WriterKind, label: str, reach: Sequence[str]) -> Handle:
    handle: Final = Handle(kind, label, tuple(reach))
    if kind in CREATES:
        return handle
    match owner_family(kind):
        case "key":
            created: Final = rig.request(
                "POST", "/key/generate", {"key_alias": label, "object_permission": permission(reach, None)}
            )
            assert created.status_code == 200, created.text
            return Handle(kind, label, handle.reach, key=str(created.json()["key"]))
        case "team":
            created = rig.request(
                "POST", "/team/new", {"team_alias": label, "object_permission": permission(reach, None)}
            )
            assert created.status_code == 200, created.text
            return Handle(kind, label, handle.reach, team_id=str(created.json()["team_id"]))
        case _:
            created = rig.request("POST", "/v1/agents", _agent_body(label, reach, None))
            assert created.status_code == 200, created.text
            return Handle(kind, label, handle.reach, agent_id=str(created.json()["agent_id"]))


def submit(rig: ProfileRig, handle: Handle, grants: Mapping[str, str]) -> Attempt:
    body: Final = permission(handle.reach, grants)
    match handle.kind:
        case "key-create":
            response = rig.request("POST", "/key/generate", {"key_alias": handle.label, "object_permission": body})
        case "key-update":
            response = rig.request("POST", "/key/update", {"key": handle.key, "object_permission": body})
        case "key-bulk":
            response = rig.request(
                "POST", "/key/bulk_update", {"keys": [{"key": handle.key, "object_permission": body}]}
            )
            failed = response.json().get("failed_updates") if response.status_code == 200 else None
            if failed:
                return Attempt(400, str(failed))
        case "team-create":
            response = rig.request("POST", "/team/new", {"team_alias": handle.label, "object_permission": body})
        case "team-update":
            response = rig.request("POST", "/team/update", {"team_id": handle.team_id, "object_permission": body})
        case "agent-create":
            response = rig.request("POST", "/v1/agents", _agent_body(handle.label, handle.reach, grants))
        case "agent-put":
            response = rig.request(
                "PUT", f"/v1/agents/{handle.agent_id}", _agent_body(handle.label, handle.reach, grants)
            )
        case _:
            response = rig.request("PATCH", f"/v1/agents/{handle.agent_id}", {"object_permission": body})
    return Attempt(response.status_code, response.text)


def write(rig: ProfileRig, kind: WriterKind, label: str, reach: Sequence[str], grants: Mapping[str, str]) -> Attempt:
    return submit(rig, prepare(rig, kind, label, reach), grants)


def stored_grants(rig: ProfileRig, kind: WriterKind, label: str) -> Mapping[str, str] | None:
    """The grants the owner holds in Postgres, or None when no such owner exists."""
    rows: Final = rig.rows(_STORED[owner_family(kind)], (label,))
    if not rows:
        return None
    grants: Final = rows[0]["mcp_auth_profiles"]
    assert grants is None or isinstance(grants, dict)
    return {name: str(value) for name, value in (grants or {}).items()}
