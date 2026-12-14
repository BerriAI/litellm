import asyncio
import os

import pytest

from litellm.proxy.agent_discovery.contracts import Agent, Page, Source
from litellm.proxy.agent_discovery.inventory import Inventory
from litellm.proxy.agent_discovery.service import install_worker
from litellm.proxy.agent_discovery.worker import Batch, scheduler
from litellm.proxy.db.scheduled_job_runs import ScheduledJobRunner

pytestmark = pytest.mark.skipif(
    os.environ.get("DISCOVERY_TEST_DB") != "disposable", reason="requires the isolated database in check_db.sh"
)


def test_concurrent_ticks_share_one_budget() -> None:
    if (
        os.environ["DISCOVERY_DATABASE_URL"]
        != f"postgresql://discovery_demo@localhost:56347/discovery_test?host={os.environ['PGHOST']}"
    ):
        raise RuntimeError("Requires the isolated discovery database")
    db = Inventory.from_env()
    with db.connection() as conn:
        assert conn.execute("SELECT current_database()").fetchone()["current_database"] == "discovery_test"
    install_worker(db)
    install_worker(db)
    db.put("blue", Source(provider="vertex_ai", project="demo-cloud", region="us-east1"))
    calls = []

    def fetch(source: Source, cursor: str | None) -> Page:
        calls.append(cursor)
        key = str(len(calls))
        return Page(agents=(Agent(external_id=key, name=key),), cursor=key)

    async def race() -> None:
        batch = Batch(db, fetch)
        async with scheduler() as client:
            runners = [ScheduledJobRunner(batch.job()) for _ in range(4)]
            await asyncio.gather(*(runner.tick(client) for runner in runners))
        assert calls == [None] + [str(index) for index in range(1, 10)]
        assert db.resources() == []
        assert db.runs("blue")[0]["pages"] == 10

    try:
        asyncio.run(race())
    finally:
        with db.connection() as conn:
            conn.execute("TRUNCATE discovery.installation, discovery.source CASCADE")
            conn.execute("""DELETE FROM "LiteLLM_ScheduledJobRun" WHERE job_name = 'agent_discovery'""")
