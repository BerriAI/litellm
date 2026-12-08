"""Who may see or change an artifact. Every read, list and write goes through these checks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol


class ArtifactVisibility(StrEnum):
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
    def shared_with(self) -> Sequence[str]: ...


@dataclass(frozen=True, slots=True)
class Viewer:
    """The caller as the gateway resolved it. ``user_id`` is None for a browser with no session."""

    user_id: str | None = None
    email: str | None = None
    team_ids: frozenset[str] = frozenset()
    is_admin: bool = False


ANONYMOUS: Final = Viewer()


def normalize_email(email: str) -> str:
    return email.strip().lower()


def can_edit(artifact: ArtifactAccessRow, viewer: Viewer) -> bool:
    if viewer.user_id is None:
        return False
    return viewer.is_admin or artifact.user_id == viewer.user_id


def can_view(artifact: ArtifactAccessRow, viewer: Viewer, *, allow_public_links: bool) -> bool:
    if allow_public_links and artifact.visibility == ArtifactVisibility.PUBLIC:
        return True
    if viewer.user_id is None:
        return False
    if can_edit(artifact, viewer):
        return True
    if viewer.email is not None and viewer.email in artifact.shared_with:
        return True
    if artifact.visibility == ArtifactVisibility.ORG:
        return True
    return (
        artifact.visibility == ArtifactVisibility.TEAM
        and artifact.team_id is not None
        and artifact.team_id in viewer.team_ids
    )


def listing_filter(viewer: Viewer) -> Mapping[str, object] | None:
    """Prisma ``where`` for the rows a signed-in viewer can open, or None when an admin sees every row. Public
    artifacts are link-only, so they are listed only for the viewers the other rules already admit."""
    if viewer.user_id is None:
        return {"artifact_id": "__no_match__"}
    if viewer.is_admin:
        return None
    return {
        "OR": [
            {"user_id": viewer.user_id},
            {"visibility": ArtifactVisibility.ORG.value},
            *([{"shared_with": {"has": viewer.email}}] if viewer.email is not None else []),
            *(
                # bounded-ok: the teams on one user row plus the team of the key in use
                [{"visibility": ArtifactVisibility.TEAM.value, "team_id": {"in": sorted(viewer.team_ids)}}]
                if viewer.team_ids
                else []
            ),
        ]
    }
