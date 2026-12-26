"""Mounts the discovery API on a started proxy, which does not serve it yet."""

import asyncio
import os
from typing import Final
from urllib.parse import urlsplit

from litellm.proxy.agent_discovery.api import router
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.startup import credential_lookup


def mount_discovery() -> None:
    from litellm.proxy.proxy_server import app

    # The proxy adds Prisma's pool settings to the URL, which psycopg does not take.
    url: Final = urlsplit(os.environ["DATABASE_URL"])._replace(query="").geturl()
    app.include_router(router)
    app.state.discovery = Store(lambda: (url, None), asyncio.Semaphore(2), credential_lookup(lambda: None))
