from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.proxy.management_endpoints.key_management_endpoints import _build_key_filter_conditions
from litellm.proxy.management_endpoints.team_endpoints import _build_team_list_where_conditions

Row = Mapping[str, object]

TEAMS: Final[Mapping[str, Row]] = MappingProxyType(
    {
        "named": {"organization_id": "org-1", "models": ["prod-models"]},
        "named-with-others": {"organization_id": "org-1", "models": ["gpt", "prod-models"]},
        "similar-name": {"organization_id": "org-1", "models": ["prod-models-eu"]},
        "all-models": {"organization_id": "org-1", "models": ["all-proxy-models"]},
        "other-org": {"organization_id": "org-2", "models": ["prod-models"]},
    }
)
KEYS: Final[Mapping[str, Row]] = MappingProxyType(
    {
        "own": {"user_id": "alice", "team_id": None, "models": ["prod-models"]},
        "own-other-model": {"user_id": "alice", "team_id": None, "models": ["gpt"]},
        "admin-team": {"user_id": "bob", "team_id": "team-a", "models": ["gpt", "prod-models"]},
        "admin-team-inherits": {"user_id": "bob", "team_id": "team-a", "models": ["all-team-models"]},
        "stranger": {"user_id": "bob", "team_id": "team-b", "models": ["prod-models"]},
    }
)


def _field_matches(value: object, condition: object) -> bool:
    match condition:
        case {"has": wanted}:
            return isinstance(value, Sequence) and wanted in value
        case {"in": Sequence() as allowed}:
            return value in allowed
        case {"not": excluded}:
            return value is not None and value != excluded
        case Mapping():
            raise AssertionError(f"filter {condition} is not modelled")
        case _:
            return value == condition


def _matches(row: Row, where: Mapping[str, object]) -> bool:
    return all(
        any(_matches(row, clause) for clause in condition)
        if field == "OR"
        else all(_matches(row, clause) for clause in condition)
        if field == "AND"
        else _field_matches(row[field], condition)
        for field, condition in where.items()
    )


def _listed(rows: Mapping[str, Row], where: Mapping[str, object]) -> frozenset[str]:
    return frozenset(name for name, row in rows.items() if _matches(row, where))


@pytest.mark.parametrize(
    ("access_group", "expected"),
    (
        ("prod-models", {"named", "named-with-others"}),
        ("missing", set()),
        (None, {"named", "named-with-others", "similar-name", "all-models"}),
    ),
)
@pytest.mark.parametrize("use_deleted_table", (False, True))
@pytest.mark.asyncio
async def test_org_admin_lists_only_their_teams_that_name_the_access_group(
    access_group: str | None, expected: set[str], use_deleted_table: bool
) -> None:
    where: Final = await _build_team_list_where_conditions(
        prisma_client=MagicMock(),
        team_id=None,
        team_alias=None,
        organization_id=None,
        user_id=None,
        use_deleted_table=use_deleted_table,
        org_admin_org_ids=["org-1"],
        access_group=access_group,
    )
    assert where is not None
    assert _listed(TEAMS, where) == expected


@pytest.mark.parametrize(
    ("access_group", "expected"),
    (
        ("prod-models", {"own", "admin-team"}),
        ("missing", set()),
        (None, {"own", "own-other-model", "admin-team", "admin-team-inherits"}),
    ),
)
def test_team_admin_lists_only_visible_keys_that_name_the_access_group(
    access_group: str | None, expected: set[str]
) -> None:
    where: Final = _build_key_filter_conditions(
        user_id="alice",
        team_id=None,
        organization_id=None,
        key_alias=None,
        key_hash=None,
        exclude_team_id=None,
        admin_team_ids=["team-a"],
        access_group=access_group,
    )
    assert _listed(KEYS, where) == expected
