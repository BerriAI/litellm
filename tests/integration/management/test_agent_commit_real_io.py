from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Final

import psycopg
import pytest
from fastapi import HTTPException

from litellm.proxy import proxy_server
from litellm.proxy.agent_endpoints import agent_commit, agent_history
from litellm.proxy.agent_endpoints.agent_commit import Reviewed, Saved, is_outage, transaction
from litellm.proxy.agent_endpoints.agent_history import Revision
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, unseal
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.db.master_key_migration import reencrypt_stored_values
from litellm.types.agents import AgentConfig, AgentResponse, PatchAgentRequest
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.client import eventually
from tests.integration._support.prisma_clients import connected_proxy_prisma

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

_HISTORY: Final = 'SELECT version, kind FROM "LiteLLM_AgentRevision" WHERE resource_id=%s ORDER BY version'
_BLOCKED_BY: Final = "SELECT 1 FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))"


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def agent_database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    return _migrated_database


@pytest.mark.asyncio
async def test_a_returned_refusal_after_mutation_rolls_back_on_the_primary(agent_database: str) -> None:
    refusal: Final = Refused("team_changed", "Team grant changed.")

    async def refuse(tx: PrismaTransaction) -> Refused:
        inserted: Final = await tx.execute_raw(
            'INSERT INTO "LiteLLM_RetiredAgent" (original_agent_id) VALUES ($1)', "refused"
        )
        assert inserted == 1
        return refusal

    async with connected_proxy_prisma(agent_database) as client:
        assert await transaction(client, refuse) == refusal
    with psycopg.connect(agent_database) as observer:
        assert (
            observer.execute(
                'SELECT original_agent_id FROM "LiteLLM_RetiredAgent" WHERE original_agent_id=%s', ("refused",)
            ).fetchall()
            == []
        )


@pytest.mark.asyncio
async def test_a_save_that_fails_its_check_of_the_current_agent_writes_nothing(agent_database: str) -> None:
    registry: Final = AgentRegistry()

    def refuse(current: AgentResponse) -> None:
        raise HTTPException(422, f"{current.agent_name} is managed")

    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db(
            {"agent_name": "checked", "agent_card_params": {}, "rpm_limit": 1}, client, "admin"
        )
        replacement: Final = AgentConfig(agent_name="renamed", agent_card_params={})
        with pytest.raises(HTTPException) as patched:
            await registry.patch_agent_in_db(saved.agent_id, {"rpm_limit": 2}, client, "admin", refuse)
        with pytest.raises(HTTPException) as replaced:
            await registry.update_agent_in_db(saved.agent_id, replacement, client, "admin", refuse)
    assert (patched.value.detail, replaced.value.detail) == ("checked is managed", "checked is managed")
    with psycopg.connect(agent_database) as observer:
        live: Final = 'SELECT agent_name, rpm_limit FROM "LiteLLM_AgentsTable" WHERE agent_id=%s'
        assert observer.execute(live, (saved.agent_id,)).fetchall() == [("checked", 1)]


@pytest.mark.asyncio
async def test_every_admin_save_records_the_persisted_configuration_but_not_spend(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db(
            {"agent_name": "initial", "litellm_params": {"api_key": "private-marker"}}, client, "alice"
        )
        with psycopg.connect(agent_database) as observer:
            observer.execute('UPDATE "LiteLLM_AgentsTable" SET spend=42 WHERE agent_id=%s', (saved.agent_id,))
        patched: Final = await registry.patch_agent_in_db(saved.agent_id, {"rpm_limit": 0}, client, "bob")
        assert patched.spend == 42
        replaced: Final = await registry.update_agent_in_db(
            saved.agent_id, {"agent_name": "renamed", "agent_card_params": {"description": "new"}}, client, "bob"
        )
        assert (replaced.agent_name, replaced.litellm_params) == ("renamed", {"api_key": "private-marker"})
        await registry.patch_agent_in_db(saved.agent_id, {}, client, "bob")
        await registry.delete_agent_from_db(saved.agent_id, client, "alice")
        with pytest.raises(HTTPException) as conflict:
            await registry.add_agent_to_db({"agent_name": "reused"}, client, "alice", saved.agent_id)
        assert conflict.value.status_code == 409
    with psycopg.connect(agent_database) as observer:
        rows: Final = observer.execute(
            'SELECT version, kind, created_by, config FROM "LiteLLM_AgentRevision" WHERE resource_id=%s ORDER BY version',
            (saved.agent_id,),
        ).fetchall()
        assert [row[:3] for row in rows] == [
            (1, "admin_create", "alice"),
            (2, "admin_edit", "bob"),
            (3, "admin_edit", "bob"),
            (4, "admin_edit", "bob"),
            (5, "delete", "alice"),
        ]
        assert rows[-1][3] is None
        assert all("private-marker" not in row[3] for row in rows[:-1])
        configs: Final = tuple(unseal(row[3]) for row in rows[:-1])
        assert configs[0].rpm_limit is None and configs[1].rpm_limit == 0
        assert configs[2].agent_name == "renamed" and configs[2] == configs[3]
        assert all(config.litellm_params == {"api_key": "private-marker"} for config in configs)
        assert (
            observer.execute('SELECT * FROM "LiteLLM_AgentsTable" WHERE agent_id=%s', (saved.agent_id,)).fetchone()
            is None
        )


@pytest.mark.asyncio
async def test_group_detachment_commits_only_with_the_delete_tombstone(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "group-member"}, client, "alice")
        with psycopg.connect(agent_database, autocommit=True) as db:
            db.execute(
                'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_agent_ids) '
                "VALUES ('operations', 'operations', %s)",
                (["other", saved.agent_id],),
            )
            members: Final = 'SELECT access_agent_ids FROM "LiteLLM_AccessGroupTable" WHERE access_group_id=%s'
            revisions: Final = 'SELECT version, kind FROM "LiteLLM_AgentRevision" WHERE resource_id=%s ORDER BY version'
            db.execute(
                "CREATE FUNCTION refuse_tombstone() RETURNS trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'injected storage failure'; END $$"
            )
            db.execute(
                'CREATE TRIGGER refuse_tombstone BEFORE INSERT ON "LiteLLM_AgentRevision" '
                "FOR EACH ROW WHEN (NEW.kind = 'delete') EXECUTE FUNCTION refuse_tombstone()"
            )
            try:
                with pytest.raises(HTTPException) as failure:
                    await registry.delete_agent_from_db(saved.agent_id, client)
                assert failure.value.status_code == 503
                assert db.execute(members, ("operations",)).fetchall() == [(["other", saved.agent_id],)]
                assert db.execute(revisions, (saved.agent_id,)).fetchall() == [(1, "admin_create")]
            finally:
                db.execute('DROP TRIGGER refuse_tombstone ON "LiteLLM_AgentRevision"')
            await registry.delete_agent_from_db(saved.agent_id, client)
            assert db.execute(members, ("operations",)).fetchall() == [(["other"],)]
            assert db.execute(revisions, (saved.agent_id,)).fetchall() == [(1, "admin_create"), (2, "delete")]


@pytest.mark.asyncio
async def test_put_without_a_card_keeps_the_card_and_only_writes_the_supplied_settings(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db(
            {"agent_name": "keep-card", "agent_card_params": {"description": "original"}}, client, "alice"
        )
        changed: Final = await registry.update_agent_in_db(
            saved.agent_id, {"agent_name": "keep-card", "rpm_limit": 15}, client, "bob"
        )
        assert changed.agent_card_params == saved.agent_card_params == {"description": "original"}
        assert changed.rpm_limit == 15
    with psycopg.connect(agent_database) as observer:
        row: Final = observer.execute(
            'SELECT config FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND version=2', (saved.agent_id,)
        ).fetchone()
        assert row is not None
        assert unseal(row[0]).agent_card_params == saved.agent_card_params


@pytest.mark.asyncio
async def test_first_legacy_save_captures_the_preimage_only_on_success(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry: Final = AgentRegistry()
    with psycopg.connect(agent_database, autocommit=True) as observer:
        observer.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by) '
            "VALUES ('legacy', 'old', '{}', 'author', 'author')"
        )
        select: Final = 'SELECT version, agent_name FROM "LiteLLM_AgentsTable" WHERE agent_id=%s'
        history: Final = 'SELECT version, kind, created_by, config FROM "LiteLLM_AgentRevision" WHERE resource_id=%s ORDER BY version'
        async with connected_proxy_prisma(agent_database) as client:
            monkeypatch.setenv("LITELLM_SALT_KEY", "")
            monkeypatch.setitem(proxy_server.general_settings, "enable_change_requests", True)
            with pytest.raises(HTTPException) as failure:
                await registry.patch_agent_in_db("legacy", {"agent_name": "proposed"}, client, "admin")
            assert failure.value.status_code == 500
            assert observer.execute(select, ("legacy",)).fetchall() == [(0, "old")]
            assert observer.execute(history, ("legacy",)).fetchall() == []
            monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
            await registry.patch_agent_in_db("legacy", {"agent_name": "new"}, client, "admin")
        assert observer.execute(select, ("legacy",)).fetchall() == [(1, "new")]
        baseline, edit = observer.execute(history, ("legacy",)).fetchall()
        assert baseline[:3] == (0, "baseline", "author")
        assert unseal(baseline[3]).agent_name == "old"
        assert edit[:3] == (1, "admin_edit", "admin")
        assert unseal(edit[3]).agent_name == "new"


@pytest.mark.asyncio
async def test_history_stays_readable_after_the_encryption_key_is_rotated(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "rotated"}, client, "alice")
        await registry.patch_agent_in_db(saved.agent_id, {"rpm_limit": 7}, client, "alice")
        await registry.delete_agent_from_db(saved.agent_id, client, "alice")
        moved: Final = await reencrypt_stored_values(client.db, from_key="test-only", to_key="rotated-only")
        assert moved is not None and moved >= 2
    with psycopg.connect(agent_database) as observer:
        rows: Final = observer.execute(
            'SELECT config FROM "LiteLLM_AgentRevision" WHERE resource_id=%s ORDER BY version', (saved.agent_id,)
        ).fetchall()
    created, patched, deleted = (row[0] for row in rows)
    assert deleted is None
    assert [unseal(config, signing_key="rotated-only").rpm_limit for config in (created, patched)] == [None, 7]


Save = Callable[[AgentRegistry, "PrismaClient", str], Awaitable[AgentResponse | Mapping[str, object]]]
_SAVES: Final[Mapping[str, Save]] = {
    "admin_edit": lambda registry, client, agent: registry.update_agent_in_db(
        agent, {"agent_name": f"put-{agent}", "agent_card_params": {}}, client, "bob"
    ),
    "delete": lambda registry, client, agent: registry.delete_agent_from_db(agent, client, "bob"),
}


async def _race(
    database: str, registry: AgentRegistry, client: PrismaClient, agent: str, save: Save, first: str
) -> None:
    """Start ``save`` and let ``first`` commit after it has read the agent but before it can write."""
    with psycopg.connect(database) as winner, psycopg.connect(database, autocommit=True) as observer:
        winner.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s FOR UPDATE', (agent,))
        pending: Final = asyncio.create_task(asyncio.wait_for(save(registry, client, agent), timeout=20))
        held_by: Final = (winner.info.backend_pid,)
        await asyncio.to_thread(
            eventually,
            lambda: observer.execute(_BLOCKED_BY, held_by).fetchall(),
            lambda rows: len(rows) == 1,
            seconds=2.5,
        )
        winner.execute(first, (agent,))
        winner.commit()
        await pending


@pytest.mark.asyncio
async def test_admins_who_lose_the_same_race_keep_every_independent_edit(agent_database: str) -> None:
    registry: Final = AgentRegistry()
    edits: Final[tuple[PatchAgentRequest, ...]] = (
        {"rpm_limit": 11},
        {"tpm_limit": 22},
        {"session_rpm_limit": 33},
        {"session_tpm_limit": 44},
    )
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "simultaneous-edits"}, client, "alice")
        agent: Final = (saved.agent_id,)
        with psycopg.connect(agent_database) as winner, psycopg.connect(agent_database, autocommit=True) as observer:
            winner.execute('UPDATE "LiteLLM_AgentsTable" SET version = version + 1 WHERE agent_id=%s', agent)
            pending: Final = asyncio.gather(
                *(registry.patch_agent_in_db(saved.agent_id, edit, client, "bob") for edit in edits),
                return_exceptions=True,
            )
            waiting: Final = (
                "SELECT pid FROM pg_stat_activity WHERE datname = current_database() "
                "AND wait_event_type = 'Lock' AND query LIKE 'UPDATE \"LiteLLM_AgentsTable\"%'"
            )
            try:
                await asyncio.to_thread(
                    eventually, lambda: observer.execute(waiting).fetchall(), lambda rows: len(rows) == len(edits), 2.5
                )
            finally:
                winner.commit()
                results = await pending
            assert all(isinstance(result, AgentResponse) for result in results), results
            live: Final = (
                "SELECT version, rpm_limit, tpm_limit, session_rpm_limit, session_tpm_limit "
                'FROM "LiteLLM_AgentsTable" WHERE agent_id=%s'
            )
            assert observer.execute(live, agent).fetchall() == [(2 + len(edits), 11, 22, 33, 44)]


@pytest.mark.parametrize("kind", tuple(_SAVES))
@pytest.mark.asyncio
async def test_an_admin_save_that_loses_one_race_still_succeeds(
    agent_database: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": f"raced-{kind}"}, client, "alice")
        bump: Final = 'UPDATE "LiteLLM_AgentsTable" SET version = version + 1 WHERE agent_id=%s'
        await _race(agent_database, registry, client, saved.agent_id, _SAVES[kind], bump)
    with psycopg.connect(agent_database) as observer:
        history: Final = observer.execute(_HISTORY, (saved.agent_id,)).fetchall()
    # The winner here wrote no history, so the next save has to record what it left behind.
    assert history == [(1, "admin_create"), (2, "admin_edit"), (3, kind)]


@pytest.mark.parametrize("kind", tuple(_SAVES))
@pytest.mark.asyncio
async def test_a_save_that_loses_to_a_deletion_finds_no_agent(
    agent_database: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": f"deleted-under-{kind}"}, client, "alice")
        with pytest.raises(HTTPException) as failure:
            await _race(
                agent_database,
                registry,
                client,
                saved.agent_id,
                _SAVES[kind],
                'DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id=%s',
            )
    assert failure.value.status_code == 404


@pytest.mark.asyncio
async def test_a_value_the_column_cannot_hold_is_not_reported_as_an_outage(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prisma.errors import DataError

    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "limits"}, client, "alice")
        with pytest.raises(DataError, match="3000000000"):
            await registry.patch_agent_in_db(saved.agent_id, {"tpm_limit": 3_000_000_000}, client, "alice")
    with psycopg.connect(agent_database) as observer:
        assert observer.execute(_HISTORY, (saved.agent_id,)).fetchall() == [(1, "admin_create")]


@pytest.mark.asyncio
async def test_a_proxy_without_a_key_saves_agents_and_history_starts_once_it_has_one(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "keyless"}, client, "alice")
        patched: Final = await registry.patch_agent_in_db(saved.agent_id, {"rpm_limit": 5}, client, "bob")
        assert patched.rpm_limit == 5
        with psycopg.connect(agent_database) as observer:
            edited_at: Final = observer.execute(
                """SELECT updated_at AT TIME ZONE 'UTC' FROM "LiteLLM_AgentsTable" WHERE agent_id=%s""",
                (saved.agent_id,),
            ).fetchone()
        monkeypatch.setenv("LITELLM_SALT_KEY", "  ")
        created: Final = await registry.add_agent_to_db({"agent_name": "new-keyless"}, client, "alice")
        gone: Final = await registry.add_agent_to_db({"agent_name": "keyless-gone"}, client, "alice")
        await registry.delete_agent_from_db(gone.agent_id, client, "alice")
        monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
        await registry.patch_agent_in_db(saved.agent_id, {"rpm_limit": 6}, client, "carol")
        await registry.patch_agent_in_db(created.agent_id, {"rpm_limit": 3}, client, "carol")
    with psycopg.connect(agent_database) as observer:
        assert observer.execute(_HISTORY, (gone.agent_id,)).fetchall() == []
        assert (
            observer.execute(
                'SELECT created_at FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND version=2',
                (saved.agent_id,),
            ).fetchone()
            == edited_at
        )
        assert observer.execute(
            'SELECT kind, made_from, created_by FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND version=1',
            (created.agent_id,),
        ).fetchone() == ("baseline", None, "alice")
        rows: Final = observer.execute(
            'SELECT version, kind, created_by, config FROM "LiteLLM_AgentRevision" WHERE resource_id=%s '
            "ORDER BY version",
            (saved.agent_id,),
        ).fetchall()
    assert [(*row[:3], unseal(row[3]).rpm_limit) for row in rows] == [
        (2, "admin_edit", "bob", 5),
        (3, "admin_edit", "carol", 6),
    ]


@pytest.mark.asyncio
async def test_an_agent_with_an_unreadable_configuration_can_still_be_deleted(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    with psycopg.connect(agent_database, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by) '
            "VALUES ('broken', 'broken', '[1]', 'author', 'author')"
        )
        async with connected_proxy_prisma(agent_database) as client:
            await AgentRegistry().delete_agent_from_db("broken", client, "alice")
        assert db.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s', ("broken",)).fetchall() == []
        assert db.execute(_HISTORY, ("broken",)).fetchall() == [(1, "delete")]


@pytest.mark.asyncio
async def test_a_successful_change_is_kept_and_returned(agent_database: str) -> None:
    async def retire(tx: PrismaTransaction) -> int:
        return await tx.execute_raw('INSERT INTO "LiteLLM_RetiredAgent" (original_agent_id) VALUES ($1)', "kept")

    async with connected_proxy_prisma(agent_database) as client:
        assert await transaction(client, retire) == 1
    with psycopg.connect(agent_database) as db:
        kept: Final = 'SELECT original_agent_id FROM "LiteLLM_RetiredAgent" WHERE original_agent_id=%s'
        assert db.execute(kept, ("kept",)).fetchall() == [("kept",)]


@pytest.mark.asyncio
async def test_a_full_connection_pool_is_an_outage_and_not_a_bug(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    one_connection: Final = f"{agent_database}{'&' if '?' in agent_database else '?'}connection_limit=1&pool_timeout=1"
    monkeypatch.setenv("DATABASE_URL", one_connection)

    async with connected_proxy_prisma(one_connection) as client:

        async def nothing(tx: PrismaTransaction) -> None:
            return None

        async def while_the_only_connection_is_taken(tx: PrismaTransaction) -> tuple[object, ...]:
            read: Final = client.writer_db.query_raw("SELECT 1")
            return await transaction(client, nothing), *await asyncio.gather(read, return_exceptions=True)

        answer: Final = await transaction(client, while_the_only_connection_is_taken)
    assert isinstance(answer, tuple)
    write, read_error = answer
    assert write == Refused("store_unavailable", "The database is unavailable. Try again.")
    assert isinstance(read_error, Exception)
    assert "connection pool" in str(read_error)
    assert is_outage(read_error)


@pytest.mark.asyncio
async def test_a_worker_serves_what_it_saved_even_when_it_cannot_read_it_back(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "served", "rpm_limit": 1}, client, "alice")
    # Leaving the block disconnected the client, so every read through it now fails.
    await registry.apply_committed_agent(client, saved.agent_id, saved.model_copy(update={"rpm_limit": 2}))
    assert [(agent.agent_id, agent.rpm_limit) for agent in registry.get_agent_list()] == [(saved.agent_id, 2)]
    await registry.apply_committed_agent(client, saved.agent_id, None)
    assert registry.get_agent_list() == ()


@pytest.mark.asyncio
async def test_a_reviewed_configuration_is_saved_exactly_or_not_at_all(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    undecided: Final = Refused("already_decided", "Someone else decided.")
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "reviewed", "rpm_limit": 9}, client, "alice")
        approved: Final = AgentSnapshot(
            "reviewed", agent_card_params={"description": "new"}, litellm_params={"api_key": "marker"}, rpm_limit=9
        )

        async def deploy(
            made_from: int, snapshot: AgentSnapshot, refusing: bool = False
        ) -> tuple[Saved, Revision] | Refused:
            async def record(tx: PrismaTransaction, version: int) -> Revision | Refused:
                if refusing:
                    return undecided
                return await agent_history.record(
                    tx,
                    agent_id=saved.agent_id,
                    kind="admin_edit",
                    version=version,
                    actor="reviewer",
                    snapshot=snapshot,
                )

            reviewed: Final = Reviewed(saved.agent_id, made_from, snapshot)
            return await transaction(client, lambda tx: agent_commit.deploy(tx, registry, reviewed, "reviewer", record))

        assert await deploy(1, approved, refusing=True) == undecided
        outdated: Final = await deploy(0, approved)
        assert isinstance(outdated, Refused) and (outdated.code, outdated.current_version) == ("stale_version", 1)
        # The database keeps the limits an administrator set, so this would not save what was reviewed.
        differing: Final = await deploy(1, replace(approved, rpm_limit=10))
        assert isinstance(differing, Refused) and differing.code == "review_required"
        deployed: Final = await deploy(1, approved)
        assert not isinstance(deployed, Refused)
        assert (deployed[0].version, deployed[1].version, deployed[1].snapshot()) == (2, 2, approved)
    with psycopg.connect(agent_database) as observer:
        assert observer.execute(
            """SELECT version, agent_card_params, litellm_params, rpm_limit, updated_by
               FROM "LiteLLM_AgentsTable" WHERE agent_id=%s""",
            (saved.agent_id,),
        ).fetchall() == [(2, {"description": "new"}, {"api_key": "marker"}, 9, "reviewer")]
        assert observer.execute(_HISTORY, (saved.agent_id,)).fetchall() == [(1, "admin_create"), (2, "admin_edit")]
