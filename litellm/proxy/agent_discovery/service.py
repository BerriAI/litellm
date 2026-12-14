import asyncio
import os
from typing import Final
from uuid import UUID

import uvicorn
from pydantic import TypeAdapter

from .api import create_app
from .contracts import Name, Source
from .inventory import Inventory
from .worker import Batch, Fetch


async def serve(fetch: Fetch, host: str = "127.0.0.1") -> None:
    db: Final = Inventory.from_env()
    app: Final = create_app(db, os.environ["DISCOVERY_ADMIN_TOKEN"], os.getenv("DISCOVERY_VIEW_TOKEN"))
    raw: Final = os.environ.get("LITELLM_DISCOVERY_SOURCES")
    desired: Final = TypeAdapter(dict[Name, Source]).validate_json(raw) if raw is not None else None
    db.install()
    if desired is not None:
        db.reconcile(desired, UUID(os.environ["DISCOVERY_INSTALLATION"]), int(os.environ["DISCOVERY_REVISION"]))
    server: Final = uvicorn.Server(uvicorn.Config(app, host=host, port=4874, access_log=False, limit_concurrency=64))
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
        db.close()
