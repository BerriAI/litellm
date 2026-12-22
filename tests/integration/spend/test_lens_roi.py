import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import Final

import psycopg
import pytest

from litellm.proxy.spend_tracking.lens_roi import load_report, merged_by_person
from tests.integration._support.prisma_clients import connected_proxy_prisma

_START: Final = date(2031, 3, 1)
_END: Final = date(2031, 4, 30)


@dataclass(frozen=True, slots=True)
class _Seeded:
    org: str
    eng: str
    data: str
    support: str
    alice: str


@pytest.fixture
def seeded() -> Iterator[_Seeded]:
    run: Final = uuid.uuid4().hex
    ids: Final = _Seeded(*(f"{name}-{run}" for name in ("org", "eng", "data", "support", "alice")))
    pull_requests: Final = (
        (1, ids.eng, ids.alice, "2031-02-10", "2031-03-01 00:00:00"),
        (2, ids.eng, ids.alice, "2031-03-31", "2031-04-30 23:59:59.999"),
        (3, ids.eng, None, "2031-03-05", "2031-04-02 12:00:00"),
        (4, ids.eng, ids.alice, "2031-04-30", "2031-05-01 00:00:00"),
        (5, ids.eng, ids.alice, "2031-02-01", "2031-02-28 23:59:59.999"),
        (6, ids.data, None, "2031-03-06", "2031-03-07 12:00:00"),
        (7, ids.support, None, "2031-03-08", None),
        (8, None, None, "2031-03-09", "2031-03-10 12:00:00"),
    )
    team_spend: Final = (
        (ids.eng, "2031-03-01", 40.0),
        (ids.eng, "2031-04-30", 20.0),
        (ids.eng, "2031-02-28", 1000.0),
        (ids.eng, "2031-05-01", 1000.0),
        (ids.data, "2031-03-20", 30.0),
        (ids.support, "2031-03-20", 500.0),
    )
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection, connection.cursor() as cursor:
        cursor.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id, updated_at) VALUES (%s, NULL, now())', (ids.eng,)
        )
        cursor.execute(
            """INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by, updated_at)
               VALUES (%s, 'test', 'test', now())""",
            (run,),
        )
        cursor.execute(
            """INSERT INTO "LiteLLM_OrganizationTable"
                 (organization_id, organization_alias, budget_id, models, created_by, updated_by, updated_at)
               VALUES (%s, %s, %s, '{}', 'test', 'test', now())""",
            (ids.org, ids.org, run),
        )
        cursor.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id, updated_at) VALUES (%s, %s, now())',
            (ids.data, ids.org),
        )
        cursor.executemany(
            """INSERT INTO "LiteLLM_LensPullRequest"
                 (id, provider, repo, pr_number, team_id, user_id, opened_at, merged_at)
               VALUES (gen_random_uuid()::text, 'github', %s, %s, %s, %s, %s, %s)""",
            tuple((f"acme/{run}", *row) for row in pull_requests),
        )
        cursor.executemany(
            """INSERT INTO "LiteLLM_DailyTeamSpend" (id, team_id, date, api_key, spend, updated_at)
               VALUES (gen_random_uuid()::text, %s, %s, 'key', %s, now())""",
            team_spend,
        )
        try:
            yield ids
        finally:
            teams: Final = [ids.eng, ids.data, ids.support]
            cursor.execute('DELETE FROM "LiteLLM_LensPullRequest" WHERE repo = %s', (f"acme/{run}",))
            cursor.execute('DELETE FROM "LiteLLM_DailyTeamSpend" WHERE team_id = ANY(%s)', (teams,))
            cursor.execute('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = ANY(%s)', (teams,))
            cursor.execute('DELETE FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s', (ids.org,))
            cursor.execute('DELETE FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', (run,))


async def test_cost_uses_merge_dates_and_only_the_spend_of_teams_that_merged(seeded: _Seeded) -> None:
    async with connected_proxy_prisma() as client:
        report: Final = await load_report(client, _START, _END, None, github_connected=True)

    assert report.roi.model_dump() == {
        "github_connected": True,
        "prs_opened": 6,
        "merged_prs": 5,
        "matched_prs": 4,
        "included_spend": pytest.approx(90.0),
        "included_team_ids": tuple(sorted((seeded.data, seeded.eng))),
        "cost_per_merged_pr": pytest.approx(22.5),
    }
    assert dict(report.by_team) == {seeded.eng: 3, seeded.data: 1}
    assert dict(report.by_month) == {"2031-03": 3, "2031-04": 2}


async def test_an_organization_sees_only_its_own_teams_prs_and_spend(seeded: _Seeded) -> None:
    async with connected_proxy_prisma() as client:
        report: Final = await load_report(client, _START, _END, seeded.org, github_connected=True)

    assert (report.roi.prs_opened, report.roi.merged_prs, report.roi.included_team_ids) == (1, 1, (seeded.data,))
    assert report.roi.cost_per_merged_pr == pytest.approx(30.0)


async def test_without_github_opened_prs_count_and_merged_ones_are_unknown(seeded: _Seeded) -> None:
    async with connected_proxy_prisma() as client:
        report: Final = await load_report(client, _START, _END, None, github_connected=False)
        people: Final = await merged_by_person(client, _START, _END, seeded.eng, github_connected=False)

    assert (report.roi.prs_opened, report.roi.merged_prs, report.roi.cost_per_merged_pr, people) == (
        6,
        None,
        None,
        None,
    )


async def test_a_person_is_credited_only_for_their_own_merged_prs(seeded: _Seeded) -> None:
    async with connected_proxy_prisma() as client:
        people: Final = await merged_by_person(client, _START, _END, seeded.eng, github_connected=True)

    assert people == {seeded.alice: 2}
