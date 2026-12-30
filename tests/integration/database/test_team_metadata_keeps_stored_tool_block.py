import json
import uuid
from collections.abc import AsyncIterator, Mapping
from typing import Final

import pytest
import pytest_asyncio
from prisma.errors import PrismaError

from litellm.proxy.management_endpoints.team_endpoints import _MaxBudgetGuard, _write_team_update
from litellm.proxy.utils import PrismaClient
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma


@pytest_asyncio.fixture(loop_scope="function")
async def team() -> AsyncIterator[tuple[PrismaClient, str]]:
    team_id: Final = f"integration-tool-block-{uuid.uuid4().hex}"
    try:
        write_rows(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias, metadata) VALUES (%s, %s, %s::jsonb)',
            (team_id, "before", json.dumps({"region": "us", "blocked_ai_tools": ["copilot"]})),
        )
        async with connected_proxy_prisma() as client:
            yield client, team_id
    finally:
        write_rows('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_since_read", "sent", "kept"),
    [
        (
            {"region": "us", "blocked_ai_tools": ["cursor"]},
            {"region": "eu", "blocked_ai_tools": ["copilot"]},
            {"region": "eu", "blocked_ai_tools": ["cursor"]},
        ),
        (
            {"region": "us", "blocked_ai_tools": ["cursor"]},
            {"region": "eu"},
            {"region": "eu", "blocked_ai_tools": ["cursor"]},
        ),
        ({"region": "us"}, {"region": "eu", "blocked_ai_tools": ["copilot"]}, {"region": "eu"}),
        (
            {"region": "us", "blocked_ai_tools": [1, "cursor", None, {"tool": "codex"}, "copilot"]},
            {"region": "eu"},
            {"region": "eu", "blocked_ai_tools": ["cursor", "copilot"]},
        ),
        ({"region": "us", "blocked_ai_tools": "copilot"}, {"region": "eu"}, {"region": "eu"}),
        ({"region": "us", "blocked_ai_tools": [1, None]}, {"region": "eu"}, {"region": "eu"}),
    ],
    ids=[
        "admin-replaced-the-block",
        "admin-added-the-block",
        "admin-cleared-the-block",
        "only-text-entries-kept",
        "not-a-list-dropped",
        "no-text-entries-dropped",
    ],
)
async def test_team_metadata_write_keeps_the_block_stored_when_the_write_runs(
    team: tuple[PrismaClient, str],
    stored_since_read: Mapping[str, object],
    sent: Mapping[str, object],
    kept: Mapping[str, object],
) -> None:
    client, team_id = team
    write_rows(
        'UPDATE "LiteLLM_TeamTable" SET metadata = %s::jsonb WHERE team_id = %s',
        (json.dumps(stored_since_read), team_id),
    )

    row: Final = await _write_team_update(
        client,
        team_id,
        {"team_id": team_id, "team_alias": "after", "metadata": json.dumps(sent)},
        None,
        None,
        keeps_stored_block=True,
    )

    assert row is not None
    assert (row.team_alias, row.metadata) == ("after", kept)
    assert read_rows('SELECT team_alias, metadata FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)) == [
        {"team_alias": "after", "metadata": kept}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "metadata", "max_budget_guard"),
    [
        ({"region": "us", "blocked_ai_tools": ["copilot"]}, json.dumps({"owner": "a\u0000b"}), None),
        ({"region": "us"}, None, None),
        (
            {"region": "us", "blocked_ai_tools": ["copilot"]},
            json.dumps({"owner": "a\u0000b"}),
            _MaxBudgetGuard(max_budget=None, organization_id=None),
        ),
    ],
    ids=["nul-character-in-metadata", "null-metadata-on-an-unblocked-team", "with-a-max-budget-guard"],
)
async def test_team_write_whose_metadata_statement_fails_saves_none_of_its_other_fields(
    team: tuple[PrismaClient, str],
    stored: Mapping[str, object],
    metadata: str | None,
    max_budget_guard: _MaxBudgetGuard | None,
) -> None:
    client, team_id = team
    write_rows('UPDATE "LiteLLM_TeamTable" SET metadata = %s::jsonb WHERE team_id = %s', (json.dumps(stored), team_id))

    with pytest.raises(PrismaError):
        await _write_team_update(
            client,
            team_id,
            {"team_id": team_id, "team_alias": "after", "tpm_limit": 77, "metadata": metadata},
            max_budget_guard,
            None,
            keeps_stored_block=True,
        )

    assert read_rows(
        'SELECT team_alias, tpm_limit, metadata FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)
    ) == [{"team_alias": "before", "tpm_limit": None, "metadata": stored}]
