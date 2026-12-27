import uuid
from datetime import datetime, timedelta, timezone
from typing import Final

import psycopg
import pytest
from psycopg import sql

from litellm.integrations.cloudzero.database import LiteLLMDatabase
from litellm.integrations.focus.database import FocusLiteLLMDatabase
from litellm.proxy import proxy_server
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_database


def _seed(url: str, instant: datetime) -> None:
    budget, team, key_org, team_org = (uuid.uuid4().hex for _ in range(4))
    with psycopg.connect(url) as connection:
        connection.execute(
            sql.SQL("ALTER DATABASE {} SET timezone TO 'Asia/Seoul'").format(sql.Identifier(connection.info.dbname))
        )
        connection.execute(
            """INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, 'creator', 'editor')""",
            (budget,),
        )
        for identifier, alias in ((key_org, "key organization"), (team_org, "team organization")):
            connection.execute(
                """INSERT INTO "LiteLLM_OrganizationTable"
                (organization_id, organization_alias, budget_id, created_by, updated_by, models)
                VALUES (%s, %s, %s, 'creator', 'editor', ARRAY[]::text[])""",
                (identifier, alias, budget),
            )
        connection.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id) VALUES (%s, %s)', (team, team_org)
        )
        for offset, name in enumerate(("before", "first", "last", "after"), start=-1):
            token: Final = uuid.uuid4().hex
            stamp: Final = (instant + timedelta(milliseconds=offset)).replace(tzinfo=None)
            connection.execute(
                'INSERT INTO "LiteLLM_VerificationToken" (token, key_alias, team_id, organization_id) VALUES (%s,%s,%s,%s)',
                (token, name, team, key_org if name == "first" else None),
            )
            connection.execute(
                """INSERT INTO "LiteLLM_DailyUserSpend" (id, date, api_key, model, created_at, updated_at, spend)
                VALUES (%s, %s, %s, %s, %s, %s, 1)""",
                (uuid.uuid4().hex, stamp.date().isoformat(), token, name, stamp, stamp),
            )


@pytest.mark.asyncio
async def test_export_windows_include_both_utc_endpoints_and_limit_the_filtered_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start: Final = datetime(2026, 3, 4, 23, 59, 59, 999000, tzinfo=timezone.utc)
    end: Final = start + timedelta(milliseconds=1)
    with migrated_database() as url:
        _seed(url, start)
        async with connected_proxy_database(url) as client:
            monkeypatch.setattr(proxy_server, "prisma_client", client)
            for source in (LiteLLMDatabase(), FocusLiteLLMDatabase()):
                rows: Final = await source.get_usage_data(start_time_utc=start, end_time_utc=end)
                assert rows["api_key_alias"].to_list() == ["last", "first"]
                assert rows["spend"].to_list() == [1.0, 1.0]
                if isinstance(source, FocusLiteLLMDatabase):
                    assert rows["organization_alias"].to_list() == ["team organization", "key organization"]
                limited: Final = await source.get_usage_data(
                    start_time_utc=start.astimezone(timezone(timedelta(hours=-7))).isoformat(),
                    end_time_utc=end.isoformat(),
                    limit=1,
                )
                assert limited["api_key_alias"].to_list() == ["last"]
                after_start: Final = await source.get_usage_data(
                    start_time_utc=start + timedelta(microseconds=1), end_time_utc=end
                )
                assert after_start["api_key_alias"].to_list() == ["last"]
                assert (await source.get_usage_data()).height == 4
                assert (await source.get_usage_data(limit=0)).is_empty()
