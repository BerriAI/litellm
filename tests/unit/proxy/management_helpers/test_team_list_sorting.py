import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import JsonValue

from litellm.proxy.management_helpers.team_list_sorting import UnsupportedTeamFilter, sorted_team_ids

pytestmark = pytest.mark.usefixtures("row_stores")


@pytest.mark.parametrize("where", ({"unknown": "x"}, {"team_id": {"not": "x"}}, {"AND": [False]}))
@pytest.mark.asyncio
async def test_unsupported_filter_fails_without_reading_unscoped_teams(where: dict[str, JsonValue]) -> None:
    prisma: Final = MagicMock()
    prisma.db.query_raw = AsyncMock()
    result: Final = await sorted_team_ids(prisma, where=where, sort_by="keys_count", descending=False, skip=0, take=25)
    assert isinstance(result, UnsupportedTeamFilter)
    prisma.db.query_raw.assert_not_awaited()


@pytest.mark.parametrize("sort_by", ("keys_count", "members", "models", "organization_alias"))
@pytest.mark.parametrize("descending", (False, True))
@pytest.mark.asyncio
async def test_sorted_ids_bind_search_and_pagination_without_interpolating_input(
    sort_by: str, descending: bool
) -> None:
    prisma: Final = MagicMock()
    prisma.db.query_raw = AsyncMock(return_value=[])
    search: Final = "x' OR TRUE --"
    result: Final = await sorted_team_ids(
        prisma, where={"team_id": search}, sort_by=sort_by, descending=descending, skip=25, take=25
    )
    assert result == ()
    _, encoded, order, take, skip = prisma.db.query_raw.await_args.args
    assert json.loads(encoded) == [[["team_id.eq", search]]]
    assert order == (f"-{sort_by}" if descending else sort_by)
    assert (take, skip) == (25, 25)
