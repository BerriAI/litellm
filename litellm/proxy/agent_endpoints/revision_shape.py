import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import Annotated, Final, TypeAlias

from pydantic import (
    AwareDatetime,
    ConfigDict,
    Field,
    Strict,
    StrictInt,
    StrictStr,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    with_config,
)

from litellm.proxy.agent_endpoints.agent_revision import Refused

BASELINE_CAPTURE_ACTOR: Final = "system:legacy-capture"
REVISION_STATUSES: Final = frozenset({"proposed", "deployed", "rejected", "withdrawn"})
PROPOSAL_KINDS: Final = frozenset({"proposal_create", "proposal_edit"})
REVISION_KINDS: Final = PROPOSAL_KINDS | {"baseline", "admin_create", "admin_edit", "delete", "rollback"}

_Text: TypeAlias = Annotated[StrictStr, StringConstraints(pattern=re.compile(r"^[^\x00]*$"))]
_Version: TypeAlias = Annotated[StrictInt, Field(ge=0, le=2_147_483_647)]
_Instant: TypeAlias = Annotated[datetime, Strict(), AwareDatetime]


@with_config(ConfigDict(extra="forbid", revalidate_instances="always"))
@dataclass(frozen=True, slots=True, kw_only=True)
class RevisionRow:
    id: _Text
    resource_type: _Text
    resource_id: _Text
    team_id: _Text | None
    team_generation: Annotated[StrictInt, Field(gt=0, le=9_223_372_036_854_775_807)] | None
    kind: _Text
    made_from: _Version | None
    version: _Version | None
    restored_from: _Version | None
    status: _Text
    created_by: _Text
    created_at: _Instant
    decided_by: _Text | None
    decided_at: _Instant | None
    note: Annotated[_Text, Field(max_length=2_000)] | None = field(repr=False)
    config: _Text | None = field(repr=False)


_ROW: Final = TypeAdapter(RevisionRow)
_COLUMNS: Final = frozenset(column.name for column in fields(RevisionRow))
_WIRE_TIME: Final[TypeAdapter[datetime]] = TypeAdapter(AwareDatetime)


def _invalid(column: str) -> Refused:
    return Refused(400, "invalid_revision_row", f"Invalid {column} for this revision.", field=column)


def _lineage(row: RevisionRow) -> Refused | None:
    if (row.version is not None) != (row.status == "deployed"):
        return _invalid("version")
    initial: Final = row.kind in {"baseline", "admin_create", "proposal_create"}
    if (row.made_from is None) != initial:
        return _invalid("made_from")
    first_version: Final = 0 if row.kind == "baseline" else 1
    expected: Final = first_version if row.made_from is None else row.made_from + 1
    if row.version is not None and row.version != expected:
        return _invalid("version")
    if row.kind == "rollback":
        if row.restored_from is None or row.made_from is None or row.restored_from >= row.made_from:
            return _invalid("restored_from")
    elif row.restored_from is not None:
        return _invalid("restored_from")
    return None


def _decision(row: RevisionRow) -> Refused | None:
    proposed: Final = row.status == "proposed"
    if (row.decided_by is None) != proposed or (row.decided_by is not None and not row.decided_by.strip()):
        return _invalid("decided_by")
    if (row.decided_at is None) != proposed:
        return _invalid("decided_at")
    try:
        created_at: Final = row.created_at.astimezone(timezone.utc)
    except OverflowError:
        return _invalid("created_at")
    try:
        if row.decided_at is not None and row.decided_at.astimezone(timezone.utc) < created_at:
            return _invalid("decided_at")
    except OverflowError:
        return _invalid("decided_at")
    return None


def _attribution(row: RevisionRow) -> Refused | None:
    if row.kind not in PROPOSAL_KINDS:
        if row.status != "deployed":
            return _invalid("status")
        if row.team_id is not None:
            return _invalid("team_id")
        if row.team_generation is not None:
            return _invalid("team_generation")
        if row.note is not None:
            return _invalid("note")
        actor: Final = BASELINE_CAPTURE_ACTOR if row.kind == "baseline" else row.created_by
        return None if row.decided_by == actor else _invalid("decided_by")

    if row.team_id is None or not row.team_id.strip():
        return _invalid("team_id")
    if row.team_generation is None:
        return _invalid("team_generation")
    if row.status != "proposed" and (row.status == "withdrawn") != (row.decided_by == row.created_by):
        return _invalid("decided_by")
    if row.status == "rejected" and (row.note is None or not row.note.strip()):
        return _invalid("note")
    if row.status in {"proposed", "withdrawn"} and row.note is not None:
        return _invalid("note")
    return None


def _checked(raw: RevisionRow | Mapping[str, object]) -> RevisionRow | Refused:
    try:
        row: Final = _ROW.validate_python(raw)
    except ValidationError as error:
        path: Final = error.errors(include_context=False, include_input=False)[0]["loc"]
        column: Final = path[0] if path else "row"
        return _invalid(column if isinstance(column, str) and column in _COLUMNS else "row")

    if row.resource_type != "agent":
        return _invalid("resource_type")
    if not row.id.strip():
        return _invalid("id")
    if not row.resource_id.strip():
        return _invalid("resource_id")
    if not row.created_by.strip():
        return _invalid("created_by")
    if row.kind not in REVISION_KINDS:
        return _invalid("kind")
    if row.status not in REVISION_STATUSES:
        return _invalid("status")
    if (row.config is None) != (row.kind == "delete") or (row.config is not None and not row.config.strip()):
        return _invalid("config")
    return _lineage(row) or _decision(row) or _attribution(row) or row


def validate_revision_row(row: RevisionRow) -> Refused | None:
    checked: Final = _checked(row)
    return checked if isinstance(checked, Refused) else None


def load_revision_row(raw: Mapping[str, object]) -> RevisionRow | Refused:
    """Validate a complete stored revision, including Prisma's ISO timestamps."""

    def timestamp(value: object) -> object:
        if isinstance(value, str) and "T" in value:
            try:
                return _WIRE_TIME.validate_python(value)
            except ValidationError:
                return value
        return value

    return _checked(
        {key: timestamp(value) if key in {"created_at", "decided_at"} else value for key, value in raw.items()}
    )
