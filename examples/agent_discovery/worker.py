"""Single worker using the actual discovery adapter, store, batch and viewer API."""

import asyncio
import os
import time
import uuid

import uvicorn

from litellm.proxy.agent_discovery.api import create_app
from litellm.proxy.agent_discovery.contracts import Source
from litellm.proxy.agent_discovery.deadline import fetch
from litellm.proxy.agent_discovery.inventory import Inventory
from litellm.proxy.agent_discovery.worker import Batch


async def main():
    store = Inventory.from_env()
    store.install()
    source = Source(provider="aws_agentcore", region="us-east-1", interval_seconds=90)
    store.reconcile({"shrey-demo-aws": source}, uuid.UUID(os.environ["DISCOVERY_INSTALLATION"]), 1)
    app = create_app(store, os.environ["DISCOVERY_ADMIN_TOKEN"], os.environ["DISCOVERY_VIEW_TOKEN"])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=4874, access_log=False))
    batch = Batch(store, fetch)

    async def schedule():
        while time.time() < int(os.environ["EXPIRES"]) and not server.should_exit:
            await asyncio.to_thread(batch.run)
            await asyncio.sleep(7)
        server.should_exit = True

    try:
        await asyncio.gather(server.serve(), schedule())
    finally:
        store.close()


if __name__ == "__main__":
    asyncio.run(main())
