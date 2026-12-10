from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class ConflictingProfileGrant:
    profile_ids: tuple[str, ...]


ProfileGrant: TypeAlias = str | ConflictingProfileGrant
ProfileGrants: TypeAlias = Mapping[str, ProfileGrant]


@dataclass(frozen=True, slots=True)
class UnreadableGrants:
    pass
