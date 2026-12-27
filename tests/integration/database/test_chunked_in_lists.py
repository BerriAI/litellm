from collections.abc import Iterator
from typing import Final

import pytest
from prisma.errors import DataError

from litellm.proxy.spend_tracking.key_metadata_recovery import KeyMetadataDict, attach_user_details
from litellm.repositories import rows, transactions
from litellm.repositories.chunked_in import fetch_in_chunks, write_in_chunks
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_prisma, connected_proxy_database

ROWS: Final = 40_000
OUTSIDE: Final = 25


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


def _listed() -> list[str]:
    return [f"listed-{n}" for n in range(ROWS)]


def _seed_budgets(writer: str) -> None:
    write_rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by)
           SELECT 'listed-' || n, 'creator', 'creator' FROM generate_series(0, %s::int) n
           UNION ALL SELECT 'outside-' || n, 'creator', 'creator' FROM generate_series(0, %s::int) n
           ON CONFLICT (budget_id) DO UPDATE SET budget_duration = NULL""",
        (str(ROWS - 1), str(OUTSIDE - 1)),
        database_url=writer,
    )


@pytest.mark.covers("other.database.chunked_in.raw_in_list_over_bind_cap_fails")
async def test_a_raw_in_filter_over_the_bind_parameter_cap_is_rejected_by_prisma(writer: str) -> None:
    _seed_budgets(writer)
    async with connected_prisma(writer) as database:
        where: Final = {"budget_id": {"in": _listed()}}
        with pytest.raises(DataError, match="too many bind variables"):
            await database.litellm_budgettable.count(where=where)
        with pytest.raises(DataError, match="too many bind variables"):
            await database.litellm_budgettable.update_many(where=where, data={"budget_duration": "1d"})
        with pytest.raises(DataError, match="too many bind variables"):
            await database.litellm_budgettable.delete_many(where=where)
        assert read_rows(
            'SELECT count(*) AS unmodified FROM "LiteLLM_BudgetTable" WHERE budget_duration IS NULL',
            (),
            database_url=writer,
        ) == [{"unmodified": ROWS + OUTSIDE}]


@pytest.mark.covers(
    "other.database.chunked_in.find_many_in_returns_every_row",
    "other.database.chunked_in.count_in_counts_every_row",
)
async def test_array_reads_and_counts_include_every_requested_row_past_the_bind_parameter_cap(writer: str) -> None:
    _seed_budgets(writer)
    async with connected_proxy_database(writer) as client:
        values: Final = [*_listed(), *_listed()[:100], "missing"]
        budgets: Final = rows.BudgetRowsRepository(client)
        records: Final = await fetch_in_chunks(values, budgets.records_by_budget_id_in)
        assert sorted(row.budget_id for row in records) == sorted(_listed())
        assert await budgets.count_unused_budgets(values) == ROWS


@pytest.mark.covers("other.database.chunked_in.update_many_in_updates_every_row_in_a_transaction")
async def test_window_changes_across_chunks_share_one_transaction(writer: str) -> None:
    _seed_budgets(writer)
    async with connected_proxy_database(writer, writer_connections=1) as client:
        async with transactions.transaction(client, timeout_ms=30_000) as tx:
            budgets: Final = rows.BudgetRowsRepository(tx)
            updated: Final = await write_in_chunks(
                [*_listed(), *_listed()[:100], "missing"],
                lambda chunk: budgets.set_member_windows(chunk, {"budget_duration": "1d"}),
                atomicity="caller_transaction",
            )
            assert updated == ROWS
            assert not read_rows(
                """SELECT 1 FROM "LiteLLM_BudgetTable" WHERE budget_duration = '1d'""", (), database_url=writer
            )
        assert read_rows(
            """SELECT count(*) FILTER (WHERE budget_duration='1d' AND budget_id LIKE 'listed-%%') AS changed,
                      count(*) FILTER (WHERE budget_duration IS NULL AND budget_id LIKE 'outside-%%') AS untouched
               FROM "LiteLLM_BudgetTable" """,
            (),
            database_url=writer,
        ) == [{"changed": ROWS, "untouched": OUTSIDE}]


@pytest.mark.covers("other.database.chunked_in.delete_many_in_deletes_every_row")
async def test_deletes_across_chunks_keep_all_unlisted_rows(writer: str) -> None:
    _seed_budgets(writer)
    async with connected_proxy_database(writer) as client:
        budgets: Final = rows.BudgetRowsRepository(client)
        deleted: Final = await write_in_chunks(_listed(), budgets.delete_unused_budgets, atomicity="per_chunk_ok")
        assert deleted == ROWS
        assert read_rows('SELECT budget_id FROM "LiteLLM_BudgetTable" ORDER BY budget_id', (), database_url=writer) == [
            {"budget_id": name} for name in sorted(f"outside-{n}" for n in range(OUTSIDE))
        ]


@pytest.mark.covers("other.database.chunked_in.update_many_in_updates_every_row_in_a_transaction")
async def test_late_failure_rolls_back_earlier_budget_chunks(writer: str) -> None:
    _seed_budgets(writer)
    async with connected_proxy_database(writer, writer_connections=1) as client:

        async def change_windows() -> None:
            async with transactions.transaction(client, timeout_ms=30_000) as tx:
                budgets: Final = rows.BudgetRowsRepository(tx)

                async def change_chunk(ids: list[str]) -> int:
                    if f"listed-{ROWS - 1}" in ids:
                        assert (await budgets.records_by_budget_id_in(["listed-0"]))[0].budget_duration == "1d"
                        raise RuntimeError("last budget window rejected")
                    return await budgets.set_member_windows(ids, {"budget_duration": "1d"})

                await write_in_chunks(_listed(), change_chunk, atomicity="caller_transaction")

        with pytest.raises(RuntimeError, match="last budget window rejected"):
            await change_windows()
        assert read_rows(
            'SELECT count(*) AS untouched FROM "LiteLLM_BudgetTable" WHERE budget_duration IS NULL',
            (),
            database_url=writer,
        ) == [{"untouched": ROWS + OUTSIDE}]


@pytest.mark.covers("other.database.chunked_in.key_metadata_recovery_attaches_details_past_the_bind_parameter_cap")
async def test_key_metadata_recovery_attaches_user_details_for_more_users_than_the_bind_parameter_cap(
    writer: str,
) -> None:
    write_rows(
        """INSERT INTO "LiteLLM_UserTable" (user_id, user_email)
           SELECT 'user-' || n, 'user-' || n || '@example.invalid' FROM generate_series(0, %s::int) n""",
        (str(ROWS - 1),),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        recovered: Final = {
            f"key-{n}": KeyMetadataDict(key_alias=f"alias-{n}", user_id=f"user-{n}") for n in range(ROWS)
        }
        attached: Final = await attach_user_details(client, recovered)
        assert all(attached[f"key-{n}"].get("user_email") == f"user-{n}@example.invalid" for n in range(ROWS))
