import asyncio
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final
from urllib.parse import quote, urlencode, urlunsplit

import psycopg
from psycopg import pq
from psycopg.conninfo import conninfo_to_dict
from pydantic import ValidationError

from litellm.repositories.rows.discovery import DiscoveryRowsRepository, discovery_transaction
from litellm.repositories.transactions import QueryFailure
from litellm.rust_bridge.database import NativeClientIdentity

from .credentials import Lookup
from .records import DiscoverySwitch, Record, Transaction, Unavailable, Unconfigured

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout


def _identity(settings: Mapping[str, str]) -> NativeClientIdentity:
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, load_pem_private_key

    password: Final = settings.get("sslpassword")
    key: Final = load_pem_private_key(
        Path(settings["sslkey"]).read_bytes(),
        password=password.encode() if password else None,
    )
    return NativeClientIdentity(
        cert_pem=Path(settings["sslcert"]).read_text(encoding="ascii"),
        key_pem=key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode(),
    )


async def _endpoint(dsn: str, schema: str | None) -> tuple[str, NativeClientIdentity | None]:
    defaults: Final = {opt.keyword.decode(): opt.val.decode() for opt in pq.Conninfo.get_defaults() if opt.val}
    settings: Final = {
        **defaults,
        **{key: str(value) for key, value in conninfo_to_dict(dsn).items() if value is not None},
    }
    user: Final = settings.get("user")
    host: Final = settings.get("host")
    if not user or not host or "," in host or "service" in settings:
        raise Unavailable
    if settings.get("gssencmode") == "require" or settings.get("channel_binding") == "require":
        raise Unavailable
    if settings.get("target_session_attrs", "any") != "any":
        raise Unavailable
    socket: Final = host.startswith("/")
    if not socket and any(character in host for character in "/?#@[]\\"):
        raise Unavailable
    address: Final = "localhost" if socket else f"[{host}]" if ":" in host else host
    port: Final = int(settings.get("port") or 5432)
    password: Final = settings.get("password")
    auth: Final = quote(user, safe="") + (":" + quote(password, safe="") if password else "")
    database: Final = quote(settings.get("dbname") or user, safe="")
    query: Final = {
        **{k: settings[k] for k in ("sslmode", "sslrootcert", "application_name", "options") if k in settings},
        **({"host": host} if socket else {}),
        **({"schema": schema} if schema else {}),
        "connect_timeout": "2",
    }
    url: Final = urlunsplit(
        ("postgresql", f"{auth}@{address}:{port}", "/" + database, urlencode(query, quote_via=quote), "")
    )
    if settings.get("sslmode") == "disable" or not ({"sslkey", "sslcert"} & settings.keys()):
        return url, None
    if "sslcert" not in settings or "sslkey" not in settings:
        raise Unavailable
    try:
        return url, await asyncio.to_thread(_identity, settings)
    except (OSError, ValueError, TypeError):
        raise Unavailable from None


def _storage_error(error: QueryFailure) -> psycopg.Error:
    if error.sqlstate:
        try:
            return psycopg.errors.lookup(error.sqlstate)("Discovery query failed")
        except KeyError:
            return psycopg.DatabaseError("Discovery query failed")
    return psycopg.OperationalError("Discovery transaction unavailable")


@dataclass(frozen=True, slots=True)
class Store:
    connection: Callable[[], tuple[str, str | None]]
    slots: asyncio.Semaphore
    credential: Lookup

    key: ClassVar[str] = "resource_discovery"

    @asynccontextmanager
    async def transaction(
        self,
        *,
        read: bool = False,
        setup: bool = False,
        limit: float = 15.0,
        prepare: Callable[[DiscoveryRowsRepository], Awaitable[None]] | None = None,
    ) -> AsyncGenerator[Transaction, None]:
        async with timeout(2):
            await self.slots.acquire()
        try:
            url, identity = await _endpoint(*self.connection())
            async with discovery_transaction(url, identity, read=read, limit=limit) as db:
                if prepare:
                    await prepare(db)
                result: Final = await self._load(db, read=read, setup=setup)
                if isinstance(result, Unavailable):
                    raise result
                yield result
        except QueryFailure as error:
            raise _storage_error(error) from None
        finally:
            self.slots.release()

    async def _load(self, db: DiscoveryRowsRepository, *, read: bool, setup: bool) -> Transaction | Unavailable:
        setting, initialized, sources, now = await db.load(self.key, read=read, setup=setup)
        if setting is None:
            if initialized:
                return Unavailable()
            if not read:
                return Unconfigured()
        try:
            switch: Final = (
                DiscoverySwitch.model_validate_json(setting) if setting is not None else DiscoverySwitch(stopped=False)
            )
            records: Final = tuple(Record.from_row(r) for r in sources)
        except (ValidationError, KeyError):
            return Unavailable()
        if any((r.scan_id is None) != (r.expires is None) for r in records):
            return Unavailable()
        if any(r.source.scope != raw["scope"] for r, raw in zip(records, sources)):
            return Unavailable()
        return Transaction(db, switch, now, records)
