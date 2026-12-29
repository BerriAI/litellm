import asyncio
import os
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from importlib import import_module
from typing import Final
from urllib.parse import parse_qsl, urlsplit

from fastapi import FastAPI
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.models.credentials import CredentialItem
from litellm.proxy.common_utils.credential_hydration import decrypted_credential, resolved_credential
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient, writer_wrapper
from litellm.proxy.utils import PrismaClient
from litellm.repositories.credentials_repository import CredentialsRepository

from .credentials import Lookup
from .database import Store
from .records import Unavailable
from .scheduler import schedule, shut_down


def _connection() -> tuple[str, str | None]:
    url: Final = os.getenv("DATABASE_URL")
    if not url:
        raise Unavailable
    # Use the migration runner's libpq translation, including its TLS settings.
    extras: Final = import_module("litellm_proxy_extras.utils")
    manager: Final[object] = getattr(extras, "ProxyExtrasDBManager", None)
    strip: Final = TypeAdapter[Callable[[str], str]](Callable[[str], str]).validate_python(
        getattr(manager, "_strip_prisma_query_params", None)
    )
    schema: Final = TypeAdapter[Callable[[str], str | None]](Callable[[str], str | None]).validate_python(
        getattr(manager, "_prisma_schema_param", None)
    )
    dsn: Final = strip(url)
    prisma, libpq = (dict(parse_qsl(urlsplit(value).query)) for value in (url, dsn))
    unchecked: Final = prisma.get("sslmode") == "disable" or prisma.get("sslaccept") in (None, "accept_invalid_certs")
    checked: Final = "sslrootcert" in libpq and libpq.get("sslmode") == "verify-full"
    if "sslidentity" in prisma or not (unchecked or checked):
        # The translation dropped a client certificate or the server check. Refuse a weaker connection than Prisma's.
        raise Unavailable
    return dsn, schema(url) or "public"


def credential_lookup(prisma: Callable[[], PrismaClient | None]) -> Lookup:
    async def credential(name: str) -> CredentialItem | None:
        client: Final = prisma()
        if client is not None:
            # The writer's row before this replica's copy, so a rotation or delete made elsewhere counts at once.
            writer: Final = WriterPinnedClient(writer_wrapper(client.db))
            stored: Final = await CredentialsRepository(writer).find_by_name(name)
            if stored is not None:
                return await asyncio.to_thread(resolved_credential, decrypted_credential(stored))
        local: Final = CredentialAccessor.find_credential(name)
        # With a database, a saved credential without a row was deleted. One from config.yaml never has a row.
        return local if client is None or local is None or local.source == "config" else None

    return credential


@asynccontextmanager
async def lifespan(
    app: FastAPI, prisma: Callable[[], PrismaClient | None]
) -> AsyncGenerator[asyncio.Task[None] | None, None]:
    """Run discovery. Cancel the yielded task to start its cleanup before the app exits."""
    if fips_mode_active():
        # The scan child runs without litellm, so it has neither its SigV4 signer nor its TLS settings.
        verbose_proxy_logger.warning("Discovery is off: the FIPS build of LiteLLM does not support it yet")
        yield None
        return
    try:
        if not _connection()[0]:
            raise ValueError("Missing discovery configuration")
    except (Unavailable, ValueError, ImportError, AttributeError) as error:
        verbose_proxy_logger.warning(
            "Discovery is off. Check DATABASE_URL (%s)",
            type(error).__name__,
        )
        yield None
        return

    store: Final = Store(_connection, asyncio.Semaphore(2), credential_lookup(prisma))
    state: Final = app.state
    state.discovery = store
    task: Final = asyncio.create_task(schedule(store))
    try:
        yield task
    finally:
        state.discovery = None
        await shut_down(task)
