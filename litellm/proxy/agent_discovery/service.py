import asyncio
import os
import signal
from importlib.resources import files
from typing import Final
from uuid import UUID

import uvicorn
from pydantic import TypeAdapter

from .api import create_app
from .contracts import Name, Source
from .inventory import Inventory
from .worker import Batch, Fetch


def install_worker(db: Inventory) -> None:
    db.install()
    with db.connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(56290311)")
        row: Final = conn.execute("""SELECT to_regclass('"LiteLLM_ScheduledJobRun"') AS jobs""").fetchone()
        if row is None or row["jobs"] is None:
            migration: Final = files("litellm_proxy_extras").joinpath(
                "migrations", "20261105000000_scheduled_job_runs", "migration.sql"
            )
            conn.execute(migration.read_bytes())


async def serve(fetch: Fetch, host: str = "127.0.0.1") -> None:
    db: Final = Inventory.from_env()
    app: Final = create_app(db, os.environ["DISCOVERY_ADMIN_TOKEN"], os.getenv("DISCOVERY_VIEW_TOKEN"))
    raw: Final = os.environ.get("LITELLM_DISCOVERY_SOURCES")
    desired: Final = TypeAdapter(dict[Name, Source]).validate_json(raw) if raw is not None else None
    install_worker(db)
    if desired is not None:
        db.reconcile(desired, UUID(os.environ["DISCOVERY_INSTALLATION"]), int(os.environ["DISCOVERY_REVISION"]))
    server: Final = uvicorn.Server(uvicorn.Config(app, host=host, port=4874, access_log=False, limit_concurrency=64))
    # Uvicorn restores the previous handler and re-raises SIGTERM before returning.
    previous: Final = signal.signal(signal.SIGTERM, server.handle_exit)
    worker: Final = asyncio.create_task(Batch(db, fetch).serve())
    http: Final = asyncio.create_task(server.serve())
    try:
        done, _ = await asyncio.wait((worker, http), return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        worker.cancel()
        http.cancel()
        await asyncio.gather(worker, http, return_exceptions=True)
        signal.signal(signal.SIGTERM, previous)
        db.close()
