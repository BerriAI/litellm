"""Admin writes to an agent version it and record its history, against an in-memory Prisma that rolls back a failed
transaction the way Postgres does."""

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.agent_versions import HISTORY_DETAIL, RACED_DETAIL, STALE_DETAIL
from tests.unit.proxy.agent_endpoints.test_agent_registry import _sample_agent_card_params, _stored_agent_row


class _Database:
    """The agents and history tables, with a hook that lets another admin write right after this request reads."""

    def __init__(self) -> None:
        self.agents: dict[str, object] = {}
        self.history: list[Mapping[str, object]] = []
        self.after_read: list[Callable[[], Awaitable[None]]] = []
        self.failing_history = False
        self._racing = False
        self.litellm_agentstable = self
        self.litellm_resourceversion = _History(self)

    async def find_unique(self, where: Mapping[str, str], include: object = None) -> object:
        row: Final = self.agents.get(where["agent_id"])
        if self.after_read and not self._racing:
            self._racing = True
            try:
                await self.after_read.pop(0)()
            finally:
                self._racing = False
        return row

    async def create(self, data: Mapping[str, object], include: object = None) -> object:
        row: Final = _stored_agent_row({key: value for key, value in data.items() if key != "object_permission"})
        self.agents[row.agent_id] = row
        return row

    async def update(self, where: Mapping[str, str], data: Mapping[str, object], include: object = None) -> object:
        current: Final = self.agents.get(where["agent_id"])
        if current is None:
            return None
        bumped: Final = {"version": current.version + 1} if "version" in data else {}
        row: Final = _stored_agent_row({**current.model_dump(), **_columns(data), **bumped})
        self.agents[row.agent_id] = row
        return row

    async def delete(self, where: Mapping[str, str], include: object = None) -> object:
        return self.agents.pop(where["agent_id"], None)

    async def flush_spend(self, agent_id: str, spend: float) -> None:
        current: Final = self.agents[agent_id]
        self.agents[agent_id] = current.model_copy(update={"spend": current.spend + spend})

    def versions(self, agent_id: str) -> list[int]:
        return [row["version"] for row in self.history if row["resource_id"] == agent_id]


class _History:
    def __init__(self, database: _Database) -> None:
        self._database = database

    async def create_many(self, data: list[Mapping[str, object]]) -> int:
        taken: Final = {(row["resource_id"], row["version"]) for row in self._database.history}
        if self._database.failing_history or any((row["resource_id"], row["version"]) in taken for row in data):
            raise RuntimeError("history insert refused")
        self._database.history.extend(data)
        return len(data)


class _Client:
    """No read replica: reads, the writer, and the write transaction share one database."""

    def __init__(self, database: _Database) -> None:
        self.db = database
        self.writer_db = database

    @asynccontextmanager
    async def tx(self, **_: object) -> AsyncIterator[_Database]:
        agents: Final = dict(self.db.agents)
        history: Final = list(self.db.history)
        try:
            yield self.db
        except BaseException:
            self.db.agents, self.db.history = agents, history
            raise


def _columns(data: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in data.items() if key not in ("version", "object_permission")}


@pytest.fixture
def database() -> _Database:
    database: Final = _Database()
    database.agents["agent-1"] = _stored_agent_row(
        {
            "agent_id": "agent-1",
            "agent_name": "support",
            "agent_card_params": _sample_agent_card_params(),
            "litellm_params": {"model": "a2a/support", "api_key": "stored-upstream-credential"},
            "static_headers": {"X-Upstream-Token": "stored-header-value"},
        }
    )
    return database


async def _patch(database: _Database, body: Mapping[str, object], by: str = "admin") -> object:
    return await AgentRegistry().patch_agent_in_db("agent-1", body, _Client(database), updated_by=by)


@pytest.mark.asyncio
async def test_each_admin_write_raises_the_version_by_one_and_records_a_redacted_snapshot(database: _Database) -> None:
    registry: Final = AgentRegistry()
    client: Final = _Client(database)

    created: Final = await registry.add_agent_to_db(
        {"agent_name": "billing", "agent_card_params": _sample_agent_card_params()},
        client,
        created_by="admin",
        agent_id="agent-2",
    )
    patched: Final = await _patch(database, {"tpm_limit": 10})
    put: Final = await registry.update_agent_in_db(
        "agent-1",
        {"agent_name": "support", "agent_card_params": _sample_agent_card_params(), "litellm_params": {}},
        client,
        updated_by="admin",
    )
    await registry.delete_agent_from_db("agent-1", client, deleted_by="admin")

    assert (created.version, patched.version, put.version) == (1, 1, 2)
    assert (database.versions("agent-2"), database.versions("agent-1")) == ([1], [0, 1, 2, 3])
    stored: Final = [
        json.loads(row["config"])
        for row in database.history
        if row["kind"] == "deployed" and row["resource_id"] == "agent-1"
    ]
    assert {snapshot["litellm_params"]["api_key"] for snapshot in stored[:2]} == {REDACTED_BY_LITELM_STRING}
    assert {snapshot["static_headers"]["X-Upstream-Token"] for snapshot in stored[:2]} == {REDACTED_BY_LITELM_STRING}
    assert stored[1]["tpm_limit"] == 10
    assert (database.history[-1]["kind"], database.history[-1].get("config")) == ("tombstone", None)


@pytest.mark.asyncio
async def test_a_patch_racing_another_admin_keeps_both_changes(database: _Database) -> None:
    async def another_admin() -> None:
        await _patch(database, {"agent_card_params": {**_sample_agent_card_params(), "description": "theirs"}})

    database.after_read.append(another_admin)

    await _patch(database, {"tpm_limit": 10})

    stored: Final = database.agents["agent-1"]
    assert (stored.tpm_limit, stored.agent_card_params["description"], stored.version) == (10, "theirs", 2)
    assert database.versions("agent-1") == [0, 1, 2]


@pytest.mark.asyncio
async def test_a_second_concurrent_write_refuses_the_patch_without_writing_it(database: _Database) -> None:
    async def another_admin() -> None:
        await _patch(database, {"rpm_limit": 5})

    database.after_read.extend((another_admin, another_admin))

    with pytest.raises(HTTPException) as refused:
        await _patch(database, {"tpm_limit": 10})

    assert (refused.value.status_code, refused.value.detail) == (409, RACED_DETAIL)
    assert (database.agents["agent-1"].tpm_limit, database.agents["agent-1"].version) == (None, 2)


@pytest.mark.asyncio
async def test_a_client_holding_an_older_version_is_refused_without_a_retry(database: _Database) -> None:
    await _patch(database, {"rpm_limit": 5})

    with pytest.raises(HTTPException) as refused:
        await _patch(database, {"tpm_limit": 10, "version": 0})

    assert (refused.value.status_code, refused.value.detail) == (409, STALE_DETAIL)
    assert (database.agents["agent-1"].tpm_limit, database.agents["agent-1"].version) == (None, 1)


@pytest.mark.asyncio
async def test_a_failed_history_insert_leaves_the_agent_unwritten(database: _Database) -> None:
    database.failing_history = True

    with pytest.raises(Exception, match=HISTORY_DETAIL):
        await _patch(database, {"tpm_limit": 10})

    assert (database.agents["agent-1"].tpm_limit, database.agents["agent-1"].version) == (None, 0)
    assert database.history == []


@pytest.mark.asyncio
async def test_a_spend_flush_between_admin_writes_moves_neither_version_nor_history(database: _Database) -> None:
    await _patch(database, {"tpm_limit": 10})
    await database.flush_spend("agent-1", 0.25)
    await _patch(database, {"rpm_limit": 5})

    first, second = (json.loads(row["config"]) for row in database.history[1:])
    assert database.agents["agent-1"].version == 2
    assert database.versions("agent-1") == [0, 1, 2]
    assert {key: value for key, value in second.items() if key != "rpm_limit"} == {
        key: value for key, value in first.items() if key != "rpm_limit"
    }
