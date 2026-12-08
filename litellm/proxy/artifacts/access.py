"""Who may see or change an artifact. Every read, list and write goes through these checks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Final, Protocol


class ArtifactVisibility(str, Enum):
    PRIVATE = "private"
    TEAM = "team"
    ORG = "org"
    PUBLIC = "public"


class ArtifactAccessRow(Protocol):
    @property
    def user_id(self) -> str: ...
    @property
    def team_id(self) -> str | None: ...
    @property
    def visibility(self) -> str: ...
    @property
    def shared_with_user_ids(self) -> Sequence[str]: ...
    @property
    def shared_by_admin(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class Viewer:
    """The caller as the gateway resolved it. ``user_id`` is None for a browser with no session.

    A browser session stands for its user everywhere: it owns the user's artifacts in every team, follows invites
    and sees every team the user is in. An API key (``key_bound``) stands for its user only inside the team it is
    bound to, ``publish_team_id``, because that team's admins can issue and rotate it. It owns what was published
    with that team's keys and sees that team's artifacts. Only a key bound to no team follows invites, which are
    made out to the user and not to a team. ``read_only`` marks a view-only role, which opens what it could
    already open and changes nothing."""

    user_id: str | None = None
    team_ids: frozenset[str] = frozenset()
    is_admin: bool = False
    publish_team_id: str | None = None
    read_only: bool = False
    key_bound: bool = False


@dataclass(frozen=True, slots=True)
class Audience:
    """How far the gateway's settings let sharing reach beyond the owner, invites and the team. ``everyone`` is
    off on a gateway that keeps its organizations separate, where a page shared with every signed-in user would
    cross them. There such a page opens only when a proxy admin was the one who shared it, which the row records
    as ``shared_by_admin``."""

    public_links: bool = False
    everyone: bool = True


ANONYMOUS: Final = Viewer()


def _owns(artifact: ArtifactAccessRow, viewer: Viewer) -> bool:
    return artifact.user_id == viewer.user_id and (not viewer.key_bound or artifact.team_id == viewer.publish_team_id)


def _owns_or_administers(artifact: ArtifactAccessRow, viewer: Viewer) -> bool:
    return viewer.user_id is not None and (viewer.is_admin or _owns(artifact, viewer))


def _follows_invites(viewer: Viewer) -> bool:
    return not viewer.key_bound or viewer.publish_team_id is None


def _open_to_everyone(artifact: ArtifactAccessRow, audience: Audience) -> bool:
    return artifact.visibility == ArtifactVisibility.ORG and (audience.everyone or artifact.shared_by_admin)


def can_edit(artifact: ArtifactAccessRow, viewer: Viewer) -> bool:
    return not viewer.read_only and _owns_or_administers(artifact, viewer)


def can_view(artifact: ArtifactAccessRow, viewer: Viewer, audience: Audience) -> bool:
    if audience.public_links and artifact.visibility == ArtifactVisibility.PUBLIC:
        return True
    if viewer.user_id is None:
        return False
    if _owns_or_administers(artifact, viewer):
        return True
    if _follows_invites(viewer) and viewer.user_id in artifact.shared_with_user_ids:
        return True
    if _open_to_everyone(artifact, audience):
        return True
    return (
        artifact.visibility == ArtifactVisibility.TEAM
        and artifact.team_id is not None
        and artifact.team_id in viewer.team_ids
    )


def owned_filter(viewer: Viewer) -> Mapping[str, object]:
    """Prisma ``where`` for the rows the viewer owns."""
    return {"user_id": viewer.user_id, **({"team_id": viewer.publish_team_id} if viewer.key_bound else {})}


def listing_filter(viewer: Viewer, audience: Audience) -> Mapping[str, object] | None:
    """Prisma ``where`` for the rows a signed-in viewer can open, or None when an admin sees every row. Public
    artifacts are link-only, so they are listed only for the viewers the other rules already admit."""
    if viewer.user_id is None:
        return {"artifact_id": "__no_match__"}
    if viewer.is_admin:
        return None
    return {
        "OR": [
            owned_filter(viewer),
            {"visibility": ArtifactVisibility.ORG.value, **({} if audience.everyone else {"shared_by_admin": True})},
            *([{"shared_with_user_ids": {"has": viewer.user_id}}] if _follows_invites(viewer) else []),
            *(
                # bounded-ok: the teams on one user row, or the one team of the key in use
                [{"visibility": ArtifactVisibility.TEAM.value, "team_id": {"in": sorted(viewer.team_ids)}}]
                if viewer.team_ids
                else []
            ),
        ]
    }
