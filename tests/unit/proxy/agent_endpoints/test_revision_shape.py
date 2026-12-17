from dataclasses import asdict, fields, replace
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final
from zoneinfo import ZoneInfo

import pytest

from litellm.proxy.agent_endpoints.agent_revision import Refused
from litellm.proxy.agent_endpoints.revision_shape import RevisionRow, load_revision_row, validate_revision_row

_CREATED: Final = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)
_DECIDED: Final = _CREATED + timedelta(milliseconds=1)
_PROPOSAL: Final = RevisionRow(
    id="proposal",
    resource_type="agent",
    resource_id="agent-1",
    kind="proposal_create",
    status="proposed",
    created_by="author",
    created_at=_CREATED,
    team_id="team",
    team_generation=1,
    made_from=None,
    version=None,
    restored_from=None,
    decided_by=None,
    decided_at=None,
    config="encrypted snapshot",
    note=None,
)
_APPROVAL: Final = replace(_PROPOSAL, status="deployed", decided_by="reviewer", decided_at=_DECIDED, version=1)
_REJECTION: Final = replace(_APPROVAL, status="rejected", version=None, note="Update the URL")
_WITHDRAWAL: Final = replace(_PROPOSAL, status="withdrawn", decided_by="author", decided_at=_DECIDED)
_CREATE: Final = replace(_APPROVAL, kind="admin_create", team_id=None, team_generation=None, decided_by="author")
_BASELINE: Final = replace(_CREATE, kind="baseline", version=0, decided_by="system:legacy-capture")
_EDIT: Final = replace(_CREATE, kind="admin_edit", made_from=0)
_DELETE: Final = replace(_EDIT, kind="delete", config=None)
_ROLLBACK: Final = replace(_EDIT, kind="rollback", made_from=2, version=3, restored_from=0)


@pytest.mark.parametrize(
    "row",
    [
        _PROPOSAL,
        _APPROVAL,
        _REJECTION,
        _WITHDRAWAL,
        replace(_PROPOSAL, kind="proposal_edit", made_from=0),
        replace(_APPROVAL, kind="proposal_edit", made_from=2, version=3, note=""),
        replace(_REJECTION, kind="proposal_edit", made_from=1),
        replace(_WITHDRAWAL, kind="proposal_edit", made_from=2),
        _BASELINE,
        replace(_BASELINE, created_by="system:legacy-capture"),
        _CREATE,
        _EDIT,
        _DELETE,
        _ROLLBACK,
        replace(_ROLLBACK, restored_from=1),
        replace(_REJECTION, note="\U00010348" * 2_000),
        replace(_APPROVAL, decided_by=" author ", note=" \t"),
        replace(_PROPOSAL, id=" id ", resource_id=" agent ", team_id=" team ", config=" padded config "),
        replace(_PROPOSAL, team_generation=2**63 - 1),
        replace(_EDIT, made_from=2**31 - 2, version=2**31 - 1, decided_at=_CREATED),
        replace(_EDIT, config="a" * 300_000),
    ],
)
def test_complete_stored_rows_round_trip_without_normalizing_ids_or_config(row: RevisionRow) -> None:
    assert validate_revision_row(row) is None
    assert load_revision_row(asdict(row)) == row


@pytest.mark.parametrize(
    ("row", "column"),
    [
        (replace(_PROPOSAL, id=" \t"), "id"),
        (replace(_PROPOSAL, resource_type="other"), "resource_type"),
        (replace(_PROPOSAL, resource_id="\u00a0"), "resource_id"),
        (replace(_PROPOSAL, created_by=""), "created_by"),
        (replace(_PROPOSAL, created_by="\u00a0"), "created_by"),
        (replace(_PROPOSAL, status="unknown"), "status"),
        (replace(_PROPOSAL, kind="other"), "kind"),
        (replace(_BASELINE, kind="legacy_baseline"), "kind"),
        (replace(_DELETE, kind="admin_delete"), "kind"),
        (replace(_PROPOSAL, config=None), "config"),
        (replace(_EDIT, config=""), "config"),
        (replace(_ROLLBACK, config="\n"), "config"),
        (replace(_DELETE, config="payload"), "config"),
        (replace(_PROPOSAL, team_id=None), "team_id"),
        (replace(_APPROVAL, team_id="\u2007"), "team_id"),
        (replace(_WITHDRAWAL, team_generation=None), "team_generation"),
        (replace(_REJECTION, team_generation=0), "team_generation"),
        (replace(_PROPOSAL, team_generation=-1), "team_generation"),
        (replace(_PROPOSAL, team_generation=2**63), "team_generation"),
        (replace(_CREATE, team_id="team"), "team_id"),
        (replace(_EDIT, team_generation=1), "team_generation"),
        (replace(_PROPOSAL, version=0), "version"),
        (replace(_WITHDRAWAL, version=1), "version"),
        (replace(_APPROVAL, version=None), "version"),
        (replace(_APPROVAL, version=2), "version"),
        (replace(_BASELINE, version=1), "version"),
        (replace(_CREATE, version=0), "version"),
        (replace(_EDIT, version=2), "version"),
        (replace(_DELETE, version=-1), "version"),
        (replace(_EDIT, made_from=2**31 - 1, version=2**31), "version"),
        (replace(_APPROVAL, kind="proposal_edit", made_from=1), "version"),
        (replace(_PROPOSAL, made_from=0), "made_from"),
        (replace(_CREATE, made_from=0), "made_from"),
        (replace(_BASELINE, made_from=0), "made_from"),
        (replace(_PROPOSAL, kind="proposal_edit"), "made_from"),
        (replace(_PROPOSAL, kind="proposal_edit", made_from=-1), "made_from"),
        (replace(_PROPOSAL, kind="proposal_edit", made_from=2**31), "made_from"),
        (replace(_DELETE, made_from=None), "made_from"),
        (replace(_EDIT, made_from=None), "made_from"),
        (replace(_ROLLBACK, restored_from=None), "restored_from"),
        (replace(_ROLLBACK, restored_from=-1), "restored_from"),
        (replace(_ROLLBACK, restored_from=2), "restored_from"),
        (replace(_ROLLBACK, restored_from=3), "restored_from"),
        (replace(_PROPOSAL, restored_from=0), "restored_from"),
        (replace(_EDIT, made_from=1, version=2, restored_from=0), "restored_from"),
        (replace(_CREATE, status="proposed", version=None, decided_by=None, decided_at=None), "status"),
        (replace(_PROPOSAL, decided_by="author"), "decided_by"),
        (replace(_PROPOSAL, decided_at=_CREATED), "decided_at"),
        (replace(_APPROVAL, decided_by="author"), "decided_by"),
        (replace(_REJECTION, decided_by="author"), "decided_by"),
        (replace(_WITHDRAWAL, decided_by="reviewer"), "decided_by"),
        (replace(_REJECTION, decided_by=None), "decided_by"),
        (replace(_REJECTION, decided_at=None), "decided_at"),
        (replace(_REJECTION, decided_by=" \n"), "decided_by"),
        (replace(_BASELINE, decided_by="author"), "decided_by"),
        (replace(_CREATE, decided_by=None), "decided_by"),
        (replace(_EDIT, decided_by="admin"), "decided_by"),
        (replace(_DELETE, decided_at=None), "decided_at"),
        (replace(_ROLLBACK, decided_at=_CREATED - timedelta(milliseconds=1)), "decided_at"),
        (replace(_PROPOSAL, created_at=_CREATED.replace(tzinfo=None)), "created_at"),
        (replace(_EDIT, decided_at=_DECIDED.replace(tzinfo=None)), "decided_at"),
        (replace(_PROPOSAL, created_at=datetime.min.replace(tzinfo=timezone(timedelta(hours=1)))), "created_at"),
        (replace(_EDIT, decided_at=datetime.max.replace(tzinfo=timezone(timedelta(hours=-1)))), "decided_at"),
        (replace(_WITHDRAWAL, note=""), "note"),
        (replace(_PROPOSAL, note=""), "note"),
        (replace(_BASELINE, note="reason"), "note"),
        (replace(_EDIT, note=""), "note"),
        (replace(_REJECTION, note=None), "note"),
        (replace(_REJECTION, note=""), "note"),
        (replace(_REJECTION, note="\u001c\u0085\u00a0\u2007\u202f"), "note"),
        (replace(_APPROVAL, note="\U00010348" * 2_001), "note"),
    ],
)
def test_writes_and_reads_refuse_the_same_invalid_field(row: RevisionRow, column: str) -> None:
    refusal: Final = validate_revision_row(row)
    assert isinstance(refusal, Refused)
    assert (refusal.http_status, refusal.code, refusal.field) == (400, "invalid_revision_row", column)
    assert load_revision_row(asdict(row)) == refusal


@pytest.mark.parametrize(
    ("row", "column"),
    [
        (_APPROVAL, "version"),
        (_BASELINE, "version"),
        (replace(_PROPOSAL, kind="proposal_edit", made_from=1), "made_from"),
        (_ROLLBACK, "restored_from"),
        (_PROPOSAL, "team_generation"),
    ],
)
@pytest.mark.parametrize("value", [True, False, 1.0, 0.5, "1"])
def test_numeric_columns_reject_coercion_on_both_paths(row: RevisionRow, column: str, value: object) -> None:
    changed: Final = replace(row, **{column: value})
    refusal: Final = validate_revision_row(changed)
    assert isinstance(refusal, Refused)
    assert refusal.field == column
    assert load_revision_row(asdict(changed)) == refusal


@pytest.mark.parametrize("column", [column.name for column in fields(RevisionRow)])
def test_even_nullable_columns_must_be_selected(column: str) -> None:
    stored: Final = MappingProxyType[str, object](asdict(_PROPOSAL))
    result: Final = load_revision_row({key: value for key, value in stored.items() if key != column})
    assert isinstance(result, Refused)
    assert result.field == column


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("created_at", None),
        ("created_at", 0),
        ("created_at", "2026-01-15T12:00:00"),
        ("created_at", "1700000000"),
        ("created_at", "2026-13-01T00:00:00Z"),
        ("decided_at", "2026-01-15T12:30:00+01:00"),
        ("decided_by", b"reviewer"),
        ("id", "a\x00b"),
        ("resource_id", "\ud800"),
        ("kind", []),
        ("status", {}),
        ("config", False),
        pytest.param("config", "a" * 300_000 + "\x00", id="large-config-trailing-nul"),
        ("config", "\udfff"),
        ("note", 1),
        pytest.param("note", "a" * 2_000 + " ", id="note-overflow-trailing-space"),
    ],
)
def test_loader_rejects_invalid_database_values(column: str, value: object) -> None:
    result: Final = load_revision_row({**asdict(_APPROVAL), column: value})
    assert isinstance(result, Refused)
    assert result.field == column


def test_prisma_timestamp_strings_are_compared_as_instants() -> None:
    raw: Final = {
        **asdict(_APPROVAL),
        "created_at": "2026-01-15T13:00:00+01:00",
        "decided_at": "2026-01-15T12:00:00.001Z",
    }
    assert load_revision_row(raw) == _APPROVAL


def test_repeated_wall_clock_hour_cannot_hide_an_earlier_decision() -> None:
    first: Final = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/New_York"))
    second: Final = first.replace(fold=1)
    assert validate_revision_row(replace(_EDIT, created_at=first, decided_at=second)) is None
    refusal: Final = validate_revision_row(replace(_EDIT, created_at=second, decided_at=first))
    assert isinstance(refusal, Refused)
    assert refusal.field == "decided_at"


def test_invalid_rows_do_not_disclose_config_note_or_unrecognized_field_names() -> None:
    sensitive: Final = "synthetic private value"
    row: Final = replace(_APPROVAL, note=sensitive, config=sensitive)
    assert sensitive not in repr(row)
    result: Final = load_revision_row({**asdict(row), sensitive: True})
    assert isinstance(result, Refused)
    assert result.field == "row"
    assert sensitive not in repr(result)
