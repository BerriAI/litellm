import asyncio
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from tests.integration._support.async_server import LoopbackServer, close_writer
from tests.integration._support.ports import allocate_port

OUTAGE_SECONDS: Final = 10.0


class DatabaseRelay:
    def __init__(
        self,
        upstream_host: str,
        upstream_port: int,
        trigger: bytes | tuple[bytes, ...],
        *,
        outage_seconds: float | None = OUTAGE_SECONDS,
    ) -> None:
        self.port: Final = allocate_port()
        self._upstream_host: Final = upstream_host
        self._upstream_port: Final = upstream_port
        self._trigger: Final = trigger
        self._outage_seconds: Final = outage_seconds
        self._server: Final = LoopbackServer(self.port, self._serve)
        self._loop: Final = self._server.loop
        self._armed: Final = threading.Event()
        self.tripped: Final = threading.Event()
        self.refused = 0
        self.reconnected: Final = threading.Event()
        self._tripped_at = 0.0
        self._writers: tuple[asyncio.StreamWriter, ...] = ()

    def arm(self) -> None:
        self._armed.set()

    def start(self) -> None:
        self._server.start()

    def stop(self) -> None:
        self._server.stop()

    def _drop_all(self) -> None:
        for writer in self._writers:
            writer.close()
        self._writers = ()

    async def _serve(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        tripped_before_connect: Final = self.tripped.is_set()
        if tripped_before_connect and (
            self._outage_seconds is None or time.monotonic() - self._tripped_at < self._outage_seconds
        ):
            self.refused += 1
            client_writer.close()
            return
        server_reader, server_writer = await asyncio.open_connection(self._upstream_host, self._upstream_port)
        if tripped_before_connect:
            self.reconnected.set()
        elif self.tripped.is_set():
            await close_writer(server_writer)
            return
        self._writers = (*self._writers, client_writer, server_writer)
        matches: Final = (
            TriggerScanner(self._trigger).feed
            if isinstance(self._trigger, bytes)
            else StatementMarkerScanner(self._trigger).executed
        )

        async def forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, inspect: bool) -> None:
            try:
                while chunk := await reader.read(65536):
                    if inspect and matches(chunk) and self._armed.is_set() and not self.tripped.is_set():
                        self._tripped_at = time.monotonic()
                        self.tripped.set()
                        self._drop_all()
                        return
                    writer.write(chunk)
                    await writer.drain()
            except (ConnectionError, asyncio.IncompleteReadError):
                return
            finally:
                await close_writer(writer)

        await asyncio.gather(
            forward(client_reader, server_writer, True),
            forward(server_reader, client_writer, False),
        )


class HeldStatementRelay:
    """Holds the first client statement carrying ``trigger`` until ``release``. With ``after``, only a
    trigger statement that follows a statement carrying ``after`` is held, so a test can pin the hold to
    one point of a longer sequence. Starts armed unless ``armed`` is false, then ``arm`` starts it."""

    def __init__(
        self,
        upstream_host: str,
        upstream_port: int,
        trigger: bytes,
        *,
        after: bytes | None = None,
        armed: bool = True,
    ) -> None:
        self.port: Final = allocate_port()
        self._upstream_host: Final = upstream_host
        self._upstream_port: Final = upstream_port
        self._trigger: Final = trigger
        self._after: Final = after
        self._server: Final = LoopbackServer(self.port, self._serve)
        self._loop: Final = self._server.loop
        self._released: Final = asyncio.Event()
        self._armed: Final = threading.Event()
        if armed:
            self._armed.set()
        self._after_seen: Final = threading.Event()
        self.held: Final = threading.Event()

    def arm(self) -> None:
        self._armed.set()

    def release(self) -> None:
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._released.set)

    def start(self) -> None:
        self._server.start()

    def stop(self) -> None:
        self.release()
        self._server.stop()

    def _holds(self, markers: frozenset[bytes]) -> bool:
        if not self._armed.is_set() or self.held.is_set():
            return False
        if self._after is not None and not self._after_seen.is_set():
            if self._after in markers:
                self._after_seen.set()
            return False
        return self._trigger in markers

    async def _serve(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        server_reader, server_writer = await asyncio.open_connection(self._upstream_host, self._upstream_port)

        async def forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, inspect: bool) -> None:
            scanner: Final = StatementMarkerScanner((self._trigger,) + ((self._after,) if self._after else ()))
            try:
                while chunk := await reader.read(65536):
                    if inspect and any(self._holds(markers) for markers in scanner.feed(chunk)):
                        self.held.set()
                        await self._released.wait()
                    writer.write(chunk)
                    await writer.drain()
            except (ConnectionError, asyncio.IncompleteReadError):
                return
            finally:
                await close_writer(writer)

        await asyncio.gather(
            forward(client_reader, server_writer, True),
            forward(server_reader, client_writer, False),
        )


class StatementMarkerScanner:
    def __init__(self, markers: tuple[bytes, ...], *, include_parameters: bool = False) -> None:
        self._markers: Final = markers
        self._include_parameters: Final = include_parameters
        self._statements: Final[dict[bytes, frozenset[bytes]]] = {}
        self._buffer = b""
        self._startup = True
        self.executions = 0

    def executed(self, chunk: bytes) -> bool:
        before: Final = self.executions
        tuple(self.feed(chunk))
        return self.executions > before

    def feed(self, chunk: bytes) -> Generator[frozenset[bytes]]:
        self._buffer += chunk
        while len(self._buffer) >= (4 if self._startup else 5):
            offset: Final = 0 if self._startup else 1
            length: Final = int.from_bytes(self._buffer[offset : offset + 4], "big")
            if length < 4:
                raise ValueError("Invalid PostgreSQL message length")
            if len(self._buffer) < length + offset:
                return
            message: Final = self._buffer[: length + offset]
            self._buffer = self._buffer[length + offset :]
            if self._startup:
                self._startup = message[4:8] == b"\x04\xd2\x16/"
                continue
            payload: Final = message[5:]
            if message[:1] == b"P":
                name, _, query = payload.partition(b"\x00")
                matches: Final = self._matches(query.split(b"\x00", 1)[0])
                self._statements[name] = matches
                yield matches
            elif message[:1] == b"B":
                fields: Final = payload.split(b"\x00", 2)
                prepared: Final = self._statements.get(fields[1], frozenset()) if len(fields) > 1 else frozenset()
                parameters: Final = self._matches(fields[2]) if len(fields) == 3 else frozenset[bytes]()
                self.executions += bool(prepared or (self._include_parameters and parameters))
                yield prepared | parameters
            elif message[:1] == b"Q":
                self._statements.pop(b"", None)
                simple: Final = self._matches(payload)
                self.executions += bool(simple)
                yield simple
            elif message[:1] == b"C" and payload[:1] == b"S":
                self._statements.pop(payload[1:].split(b"\x00", 1)[0], None)

    def _matches(self, query: bytes) -> frozenset[bytes]:
        return frozenset(marker for marker in self._markers if marker in query)


class ExecutionCountingRelay:
    """Count matching executions, including repeated binds of a prepared statement."""

    def __init__(
        self, upstream_host: str, upstream_port: int, markers: tuple[bytes, ...], *, include_parameters: bool = False
    ) -> None:
        self.port: Final = allocate_port()
        self._upstream_host: Final = upstream_host
        self._upstream_port: Final = upstream_port
        self._markers: Final = markers
        self._include_parameters: Final = include_parameters
        self._server: Final = LoopbackServer(self.port, self._serve)
        self._scanners: tuple[StatementMarkerScanner, ...] = ()

    @property
    def executions(self) -> int:
        return sum(scanner.executions for scanner in self._scanners)

    def start(self) -> None:
        self._server.start()

    def stop(self) -> None:
        self._server.stop()

    async def _serve(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        server_reader, server_writer = await asyncio.open_connection(self._upstream_host, self._upstream_port)
        scanner: Final = StatementMarkerScanner(self._markers, include_parameters=self._include_parameters)
        self._scanners = (*self._scanners, scanner)

        async def forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, inspect: bool) -> None:
            try:
                while chunk := await reader.read(65536):
                    if inspect:
                        tuple(scanner.feed(chunk))
                    writer.write(chunk)
                    await writer.drain()
            except (ConnectionError, asyncio.IncompleteReadError):
                return
            finally:
                await close_writer(writer)

        await asyncio.gather(
            forward(client_reader, server_writer, True),
            forward(server_reader, client_writer, False),
        )


class TriggerScanner:
    def __init__(self, trigger: bytes) -> None:
        self._trigger: Final = trigger
        self._tail: bytes = b""

    def feed(self, chunk: bytes) -> bool:
        window: Final = self._tail + chunk
        self._tail = window[1 - len(self._trigger) :] if len(self._trigger) > 1 else b""
        return self._trigger in window


class ChunkScanner(Protocol):
    def feed(self, chunk: bytes) -> bool: ...


class DroppedConnectionRelay:
    def __init__(self, upstream_host: str, upstream_port: int, trigger: bytes, *, on_reply: bool = False) -> None:
        self.port: Final = allocate_port()
        self._upstream_host: Final = upstream_host
        self._upstream_port: Final = upstream_port
        self._trigger: Final = trigger
        self._from_client: Final = not on_reply
        self._server: Final = LoopbackServer(self.port, self._serve)
        self._loop: Final = self._server.loop
        self._armed: Final = threading.Event()
        self._once: Final = threading.Event()
        self.dropped: Final = threading.Event()

    def arm(self) -> None:
        self._once.clear()
        self._armed.set()

    def arm_once(self) -> None:
        self._once.set()
        self._armed.set()

    def disarm(self) -> None:
        self._armed.clear()

    def start(self) -> None:
        self._server.start()

    def stop(self) -> None:
        self._server.stop()

    def _scanner(self, from_client: bool) -> ChunkScanner:
        return TriggerScanner(self._trigger)

    async def _serve(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        server_reader, server_writer = await asyncio.open_connection(self._upstream_host, self._upstream_port)

        async def forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, from_client: bool) -> None:
            scanner: Final = self._scanner(from_client)
            try:
                while chunk := await reader.read(65536):
                    matched: Final = scanner.feed(chunk)
                    if from_client == self._from_client and self._armed.is_set() and matched:
                        if self._once.is_set():
                            self._armed.clear()
                        self.dropped.set()
                        client_writer.close()
                        return
                    writer.write(chunk)
                    await writer.drain()
            except (ConnectionError, asyncio.IncompleteReadError):
                return
            finally:
                await close_writer(writer)

        await asyncio.gather(
            forward(client_reader, server_writer, True),
            forward(server_reader, client_writer, False),
        )


SSL_REQUEST_CODE: Final = 80877103
GSSENC_REQUEST_CODE: Final = 80877104


class FrontendStatementScanner:
    """Count simple queries and either executions or synchronization boundaries on one connection."""

    def __init__(self, *, executions: bool = False) -> None:
        self._extended: Final = b"E" if executions else b"S"
        self._buffer = b""
        self._started = False

    def feed(self, chunk: bytes) -> int:
        self._buffer += chunk  # rebind-ok: a message can span two reads
        statements = 0  # rebind-ok: summed over the messages this chunk completes
        while (frame := self._next_frame()) is not None:
            length, is_statement = frame
            statements += int(is_statement)
            self._buffer = self._buffer[length:]  # rebind-ok: drops the parsed message
        return statements

    def _next_frame(self) -> tuple[int, bool] | None:
        if not self._started:
            if len(self._buffer) < 8:
                return None
            startup_length: Final = int.from_bytes(self._buffer[:4], "big")
            if len(self._buffer) < startup_length:
                return None
            request_code: Final = int.from_bytes(self._buffer[4:8], "big")
            self._started = request_code not in (SSL_REQUEST_CODE, GSSENC_REQUEST_CODE)
            return startup_length, False
        if len(self._buffer) < 5:
            return None
        frame_length: Final = 1 + int.from_bytes(self._buffer[1:5], "big")
        if len(self._buffer) < frame_length:
            return None
        return frame_length, self._buffer[:1] in (self._extended, b"Q")


class StatementCountingRelay:
    def __init__(self, upstream_host: str, upstream_port: int) -> None:
        self.port: Final = allocate_port()
        self._upstream_host: Final = upstream_host
        self._upstream_port: Final = upstream_port
        self._loop: Final = asyncio.new_event_loop()
        self.statements = 0
        self._ready: Final = threading.Event()
        self._thread: Final = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        assert self._ready.wait(10), "Database relay did not start"

    def stop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(10)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(asyncio.start_server(self._serve, "127.0.0.1", self.port))
        self._ready.set()
        self._loop.run_forever()

    async def _serve(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        server_reader, server_writer = await asyncio.open_connection(self._upstream_host, self._upstream_port)

        async def forward(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter, scanner: FrontendStatementScanner | None
        ) -> None:
            try:
                while chunk := await reader.read(65536):
                    if scanner is not None:
                        self.statements += scanner.feed(chunk)
                    writer.write(chunk)
                    await writer.drain()
            except (ConnectionError, asyncio.IncompleteReadError):
                return
            finally:
                writer.close()

        await asyncio.gather(
            forward(client_reader, server_writer, FrontendStatementScanner()),
            forward(server_reader, client_writer, None),
        )


@dataclass(frozen=True, slots=True)
class StatementFault:
    """Waits for statements carrying each of ``steps`` in order, on any connection, and acts on the last one."""

    steps: tuple[bytes, ...]
    hold: bool = False


class StatementFaultRelay:
    """Holds one chosen statement, or makes Postgres reject it, while every other statement passes unchanged.
    Prisma must reparse each statement for its text to be visible here, so the relayed URL turns its cache off."""

    def __init__(self, upstream_host: str, upstream_port: int) -> None:
        self.port: Final = allocate_port()
        self._upstream_host: Final = upstream_host
        self._upstream_port: Final = upstream_port
        self._server: Final = LoopbackServer(self.port, self._serve)
        self._lock: Final = threading.Lock()
        self._faults: tuple[StatementFault, ...] = ()
        self._seen = 0
        self._gate: asyncio.Event | None = None
        self.fired = threading.Semaphore(0)

    def start(self) -> None:
        self._server.start()

    def stop(self) -> None:
        self.release()
        self._server.stop()

    def arm(self, *faults: StatementFault) -> None:
        with self._lock:
            self._faults = faults
            self._seen = 0
            self.fired = threading.Semaphore(0)

    def wait(self, seconds: float = 10) -> None:
        assert self.fired.acquire(timeout=seconds), "The proxy never sent the awaited statement"

    def release(self) -> None:
        gate: Final = self._gate
        if gate is not None and not self._server.loop.is_closed():
            self._gate = None
            self._server.loop.call_soon_threadsafe(gate.set)

    async def _apply(self, message: bytes) -> bytes:
        if message[:1] == b"P":
            start: Final = message.index(b"\x00", 5) + 1
        elif message[:1] == b"Q":
            start = 5
        else:
            return message
        query: Final = message[start : message.index(b"\x00", start)]
        with self._lock:
            if not self._faults or self._faults[0].steps[self._seen] not in query:
                return message
            fault: Final = self._faults[0]
            self._seen += 1
            if self._seen < len(fault.steps):
                return message
            self._faults = self._faults[1:]
            self._seen = 0
            if not fault.hold:
                self.fired.release()
                return message[:start] + b"~" + message[start + 1 :]
            gate: Final = asyncio.Event()
            self._gate = gate
            self.fired.release()
        await gate.wait()
        return message

    async def _serve(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        server_reader, server_writer = await asyncio.open_connection(self._upstream_host, self._upstream_port)

        async def requests() -> None:
            try:
                startup: Final = await client_reader.readexactly(4)
                server_writer.write(startup + await client_reader.readexactly(int.from_bytes(startup, "big") - 4))
                while True:
                    await server_writer.drain()
                    head = await client_reader.readexactly(5)
                    body = await client_reader.readexactly(int.from_bytes(head[1:], "big") - 4)
                    server_writer.write(await self._apply(head + body))
            except (ConnectionError, asyncio.IncompleteReadError):
                return
            finally:
                await close_writer(server_writer)

        async def replies() -> None:
            try:
                while chunk := await server_reader.read(65536):
                    client_writer.write(chunk)
                    await client_writer.drain()
            except ConnectionError:
                return
            finally:
                await close_writer(client_writer)

        await asyncio.gather(requests(), replies())


def plaintext_database_url(database_url: str) -> str:
    parts: Final = urlsplit(database_url)
    parameters: Final = tuple(
        (name, value) for name, value in parse_qsl(parts.query, keep_blank_values=True) if name != "sslmode"
    ) + (("sslmode", "disable"),)
    return urlunsplit(parts._replace(query=urlencode(parameters)))


def _relayed_url(database_url: str, port: int) -> str:
    parts: Final = urlsplit(database_url)
    credentials: Final = f"{parts.username}:{parts.password}@" if parts.username else ""
    return urlunsplit(parts._replace(netloc=f"{credentials}127.0.0.1:{port}"))


@contextmanager
def database_relay(
    database_url: str, trigger: bytes | tuple[bytes, ...], *, outage_seconds: float | None = OUTAGE_SECONDS
) -> Generator[tuple[DatabaseRelay, str]]:
    """Drop connections on raw bytes or on a query matching any SQL marker in a tuple."""
    parts: Final = urlsplit(database_url)
    assert parts.hostname is not None and parts.port is not None, database_url
    relay: Final = DatabaseRelay(parts.hostname, parts.port, trigger, outage_seconds=outage_seconds)
    try:
        relay.start()
        yield relay, _relayed_url(database_url, relay.port)
    finally:
        relay.stop()


@contextmanager
def held_statement_relay(
    database_url: str, trigger: bytes, *, after: bytes | None = None, armed: bool = True
) -> Generator[tuple[HeldStatementRelay, str]]:
    parts: Final = urlsplit(database_url)
    assert parts.hostname is not None and parts.port is not None, database_url
    relay: Final = HeldStatementRelay(parts.hostname, parts.port, trigger, after=after, armed=armed)
    try:
        relay.start()
        yield relay, _relayed_url(database_url, relay.port)
    finally:
        relay.stop()


@contextmanager
def execution_counting_relay(
    database_url: str, markers: tuple[bytes, ...], *, include_parameters: bool = False
) -> Generator[tuple[ExecutionCountingRelay, str]]:
    parts: Final = urlsplit(database_url)
    assert parts.hostname is not None and parts.port is not None, database_url
    relay: Final = ExecutionCountingRelay(parts.hostname, parts.port, markers, include_parameters=include_parameters)
    try:
        relay.start()
        yield relay, plaintext_database_url(_relayed_url(database_url, relay.port))
    finally:
        relay.stop()


@contextmanager
def dropped_connection_relay(
    database_url: str, trigger: bytes, *, on_reply: bool = False
) -> Generator[tuple[DroppedConnectionRelay, str]]:
    parts: Final = urlsplit(database_url)
    assert parts.hostname is not None and parts.port is not None, database_url
    relay: Final = DroppedConnectionRelay(parts.hostname, parts.port, trigger, on_reply=on_reply)
    try:
        relay.start()
        yield relay, _relayed_url(database_url, relay.port)
    finally:
        relay.stop()


@contextmanager
def statement_fault_relay(database_url: str) -> Generator[tuple[StatementFaultRelay, str]]:
    parts: Final = urlsplit(database_url)
    assert parts.hostname is not None and parts.port is not None, database_url
    relay: Final = StatementFaultRelay(parts.hostname, parts.port)
    relay.start()
    try:
        relayed: Final = plaintext_database_url(_relayed_url(database_url, relay.port))
        yield relay, f"{relayed}&statement_cache_size=0"
    finally:
        relay.stop()


@contextmanager
def statement_counting_relay(database_url: str) -> Generator[tuple[StatementCountingRelay, str]]:
    parts: Final = urlsplit(database_url)
    assert parts.hostname is not None and parts.port is not None, database_url
    relay: Final = StatementCountingRelay(parts.hostname, parts.port)
    relay.start()
    try:
        yield relay, plaintext_database_url(_relayed_url(database_url, relay.port))
    finally:
        relay.stop()


class NthStatementDropRelay(DroppedConnectionRelay):
    """Drops the connection in place of forwarding the Nth statement a client sends after ``arm_at``."""

    def __init__(self, upstream_host: str, upstream_port: int) -> None:
        super().__init__(upstream_host, upstream_port, b"")
        self._left = 0

    def arm_at(self, statement: int) -> None:
        self._left = statement  # rebind-ok: the countdown restarts at every arming
        self.dropped.clear()
        self.arm_once()

    def _scanner(self, from_client: bool) -> ChunkScanner:
        return _Countdown(self) if from_client else _NEVER

    def count(self, statements: int) -> bool:
        if not self._armed.is_set() or not statements:
            return False
        self._left -= statements  # rebind-ok: statements still to let through
        return self._left <= 0


class _Countdown:
    def __init__(self, relay: NthStatementDropRelay) -> None:
        self._relay: Final = relay
        self._statements: Final = FrontendStatementScanner(executions=True)

    def feed(self, chunk: bytes) -> bool:
        return self._relay.count(self._statements.feed(chunk))


class _Never:
    def feed(self, chunk: bytes) -> bool:
        return False


_NEVER: Final = _Never()
