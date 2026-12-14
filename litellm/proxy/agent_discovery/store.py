import os
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, LifoQueue
from threading import Lock
from typing import Final, TypeAlias
from uuid import UUID

import psycopg
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb
from pydantic import TypeAdapter
from typing_extensions import Self

from .contracts import Name, Source

Connection: TypeAlias = psycopg.Connection[DictRow]
_SOURCE_NAME: Final = TypeAdapter[str](Name)


class DiscoveryConflictError(ValueError):
    """The requested operation conflicts with the current inventory state."""


class Store:
    def __init__(self, url: str) -> None:
        self._url = url
        owner: Final = os.getenv("DISCOVERY_INSTALLATION")
        self._installation = UUID(owner) if owner else None
        self.worker_group = f"agent_discovery_{self._installation}" if self._installation else "agent_discovery"
        self.last_tick: float | None = None
        self._slots: LifoQueue[Connection | None] = LifoQueue(2)
        self._slots.put(None)
        self._slots.put(None)
        self._closed = False
        self._shutdown = Lock()

    @classmethod
    def from_env(cls) -> Self:
        return cls(os.environ["DISCOVERY_DATABASE_URL"])

    @contextmanager
    def connection(self) -> Generator[Connection, None, None]:
        if self._closed:
            raise psycopg.OperationalError("discovery database closed")
        try:
            slot: Final = self._slots.get(timeout=2)
        except Empty as exc:
            raise psycopg.OperationalError("discovery database busy") from exc
        try:
            if self._closed:
                if slot is not None:
                    slot.close()
                raise psycopg.OperationalError("discovery database closed")
            conn: Final = (
                slot
                if slot is not None and not slot.closed
                else Connection.connect(
                    self._url,
                    row_factory=dict_row,
                    connect_timeout=3,
                    application_name="litellm-discovery",
                    options="-c statement_timeout=2500 -c lock_timeout=300 -c idle_in_transaction_session_timeout=5000",
                )
            )
        except BaseException:
            self._slots.put(slot)
            self._slots.task_done()
            raise
        try:
            with conn.transaction():
                yield conn
        except psycopg.OperationalError:
            conn.close()
            raise
        finally:
            with self._shutdown:
                if self._closed:
                    conn.close()
                self._slots.put(None if conn.closed else conn)
            self._slots.task_done()

    def close(self) -> None:
        with self._shutdown:
            self._closed = True
        while True:
            try:
                conn = self._slots.get_nowait()
            except Empty:
                return
            if conn is not None:
                conn.close()
            self._slots.task_done()

    def install(self) -> None:
        with self.connection() as conn:
            conn.execute(Path(__file__).with_name("schema.sql").read_bytes())

    def sources(self, name: str | None = None, *, limit: int = 100, offset: int = 0) -> Sequence[DictRow]:
        with self.connection() as conn:
            return self._sources(conn, name, limit, offset)

    @staticmethod
    def _sources(conn: Connection, name: str | None, limit: int, offset: int) -> Sequence[DictRow]:
        return conn.execute(
            """SELECT name, definition, managed, revision, retired, active_scan, due, published_at, pages, last_error, failures
               FROM discovery.source WHERE %s::text IS NULL OR name = %s ORDER BY name LIMIT %s OFFSET %s""",
            (name, name, limit, offset),
        ).fetchall()

    def resources(self, limit: int = 100, offset: int = 0) -> Sequence[DictRow]:
        return self.resource_page(limit, offset, None)[1]

    def source_page(self, limit: int, offset: int, expected: UUID | None) -> tuple[UUID, Sequence[DictRow]]:
        with self.connection() as conn:
            generation: Final = self._generation(conn, expected)
            return generation, self._sources(conn, None, limit, offset)

    @staticmethod
    def _generation(conn: Connection, expected: UUID | None, resources: bool = False) -> UUID:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        publication: Final = conn.execute(
            "SELECT CASE WHEN %s THEN resources ELSE generation END AS generation FROM discovery.publication",
            (resources,),
        ).fetchone()
        generation: Final = publication["generation"] if publication else None
        if not isinstance(generation, UUID):
            raise psycopg.OperationalError("missing discovery publication")
        if expected is not None and expected != generation:
            raise DiscoveryConflictError("inventory changed")
        return generation

    def resource_page(self, limit: int, offset: int, expected: UUID | None) -> tuple[UUID, Sequence[DictRow]]:
        with self.connection() as conn:
            generation: Final = self._generation(conn, expected, resources=True)
            rows: Final = conn.execute(
                """SELECT s.name AS source, s.definition->>'provider' AS provider,
                       s.definition->>'account' AS account, a.scan,
                          (s.needs_refresh OR s.retired OR s.definition->>'enabled' <> 'true'
                           OR COALESCE(s.lease_until <= statement_timestamp(), false)
                           OR s.published_at + make_interval(secs => (s.definition->>'interval_seconds')::int)
                              <= statement_timestamp()) AS stale,
                          a.external_id, a.name, a.version
                   FROM discovery.source s JOIN discovery.agent a ON a.scan = s.active_scan
                   ORDER BY s.name, a.external_id LIMIT %s OFFSET %s""",
                (limit, offset),
            ).fetchall()

            return generation, rows

    def snapshot(self, name: str, offset: int) -> DictRow | None:
        with self.connection() as conn:
            return conn.execute(
                """
                SELECT s.name AS source, s.definition->>'provider' AS provider,
                       s.definition->>'region' AS region, s.definition->>'project' AS project,
                       s.definition->>'account' AS account,
                       (s.definition->>'enabled')::boolean AS enabled, s.retired,
                       (s.active_scan IS NOT NULL AND (
                           s.needs_refresh OR s.retired OR s.definition->>'enabled' <> 'true'
                           OR COALESCE(s.lease_until <= statement_timestamp(), false)
                           OR s.published_at + make_interval(secs => (s.definition->>'interval_seconds')::int)
                              <= statement_timestamp()
                       )) AS stale,
                       s.published_at, s.active_scan, s.last_error, s.scan IS NOT NULL AS scanning, s.failures,
                       (SELECT count(*) FROM discovery.agent WHERE scan = s.active_scan) AS total,
                       ARRAY(SELECT json_build_object('id', a.external_id, 'name', a.name, 'version', a.version)
                             FROM discovery.agent a WHERE a.scan = s.active_scan
                             ORDER BY a.external_id LIMIT 25 OFFSET %s) AS agents
                  FROM discovery.source s WHERE s.name = %s
                """,
                (offset, name),
            ).fetchone()

    def runs(self, name: str) -> Sequence[DictRow]:
        with self.connection() as conn:
            return conn.execute(
                "SELECT * FROM discovery.run WHERE source = %s ORDER BY started_at DESC LIMIT 20",
                (name,),
            ).fetchall()

    def put(
        self, name: str, source: Source, expected_revision: int | None = None, *, create_only: bool = False
    ) -> DictRow:
        with self.connection() as conn:
            if (
                expected_revision is not None
                and not conn.execute(
                    "SELECT name FROM discovery.source WHERE name = %s AND revision = %s AND NOT managed FOR UPDATE",
                    (name, expected_revision),
                ).fetchone()
            ):
                raise DiscoveryConflictError("manual source revision conflict")
            self._put(conn, name, source, False, self._installation, create_only=create_only)
            # Keep the row lock until the response has captured this writer's version.
            return self._sources(conn, name, 1, 0)[0]

    @staticmethod
    def _put(
        conn: Connection,
        name: str,
        source: Source,
        managed: bool,
        installation: UUID | None = None,
        revision: int = 0,
        *,
        create_only: bool = False,
    ) -> None:
        _SOURCE_NAME.validate_python(name)
        definition: Final = Jsonb(source.model_dump())
        conn.execute(
            """INSERT INTO discovery.source(name, definition, managed, installation, revision, config_revision)
               VALUES (%s,%s,%s,%s,CASE WHEN %s THEN %s ELSE nextval('discovery.manual_revision') END,%s)
               ON CONFLICT(name) DO NOTHING""",
            (name, definition, managed, installation, managed, revision, revision),
        )
        row: Final = conn.execute("SELECT * FROM discovery.source WHERE name = %s FOR UPDATE", (name,)).fetchone()
        if not row or row["managed"] != managed or row["installation"] != installation:
            raise DiscoveryConflictError("source belongs to another configuration owner")
        config_revision: Final = int(row["config_revision"] if row["config_revision"] is not None else row["revision"])
        if managed and revision < config_revision:
            return
        previous: Final = Source.model_validate(row["definition"])
        if previous.scope() != source.scope():
            raise DiscoveryConflictError("use a new name for a different cloud scope")
        if managed:
            if revision == config_revision and previous != source:
                raise DiscoveryConflictError("conflicting source revision")
            if revision > config_revision:
                conn.execute(
                    """UPDATE discovery.source SET config_revision = %s,
                           revision = CASE WHEN retired AND definition = %s THEN revision
                               ELSE greatest(revision + 1, %s) END WHERE name = %s""",
                    (revision, definition, revision, name),
                )
        if previous == source:
            return
        if create_only:
            raise DiscoveryConflictError("expected_revision required to replace this source")
        if row["scan"]:
            conn.execute(
                "UPDATE discovery.run SET status = 'cancelled', finished_at = now() WHERE id = %s",
                (row["scan"],),
            )
        conn.execute(
            """UPDATE discovery.source SET definition = %s, epoch = epoch + 1, needs_refresh = true,
                   revision = CASE WHEN managed THEN revision ELSE nextval('discovery.manual_revision') END,
                   due = CASE WHEN failures > 0 THEN greatest(now(), coalesce(retry_until, due)) ELSE now() END,
                   scan = NULL, continuation = NULL, lease_until = NULL, pages = 0,
                   seen = '{}', failures = CASE WHEN coalesce(retry_until, due) > now() THEN failures ELSE 0 END,
                   last_error = CASE WHEN failures > 0 AND coalesce(retry_until, due) > now() THEN last_error END WHERE name = %s""",
            (definition, name),
        )

    def reconcile(self, desired: Mapping[str, Source], installation: UUID, revision: int) -> None:
        # Preserve exact Helm values and leave room for lifecycle events in bigint.
        if not 1 <= revision <= 2**53 - 1:
            raise ValueError("invalid installation or revision")
        with self.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(56290311)")
            accepted: Final = conn.execute(
                """INSERT INTO discovery.installation(id, revision) VALUES (%s, %s)
                   ON CONFLICT(id) DO UPDATE SET revision = excluded.revision
                   WHERE discovery.installation.revision <= excluded.revision RETURNING id""",
                (installation, revision),
            ).fetchone()
            if not accepted:
                return
            for name, source in sorted(desired.items()):
                self._put(conn, name, source, True, installation, revision)

    def set_retired(self, name: str, installation: UUID, expected_revision: int, retired: bool) -> None:
        with self.connection() as conn:
            row: Final = conn.execute(
                """UPDATE discovery.source SET retired = %s, epoch = epoch + 1, needs_refresh = true,
                       config_revision = coalesce(config_revision, revision),
                       revision = revision + 1, lease_until = NULL
                   WHERE name = %s AND managed AND installation = %s AND revision = %s AND retired <> %s
                     AND revision < 9223372036854775807
                   RETURNING scan, revision""",
                (retired, name, installation, expected_revision, retired),
            ).fetchone()
            if not row:
                raise DiscoveryConflictError("source ownership, state or revision conflict")
            if row["scan"]:
                conn.execute(
                    "UPDATE discovery.run SET status = 'cancelled', finished_at = now() WHERE id = %s",
                    (row["scan"],),
                )
                conn.execute(
                    """UPDATE discovery.source SET scan = NULL, continuation = NULL, pages = 0, seen = '{}'
                       WHERE name = %s""",
                    (name,),
                )
            conn.execute(
                """INSERT INTO discovery.lifecycle(source, installation, revision, retired)
                   VALUES (%s, %s, %s, %s)""",
                (name, installation, row["revision"], retired),
            )

    @staticmethod
    def _remove(conn: Connection, name: str) -> None:
        # Hold the source lock until commit but keep each cleanup statement small.
        while True:
            runs = conn.execute("SELECT id FROM discovery.run WHERE source = %s LIMIT 100", (name,)).fetchall()
            if not runs:
                break
            run_ids = [row["id"] for row in runs]
            while True:
                deleted = conn.execute(
                    """DELETE FROM discovery.agent WHERE (scan, external_id) IN (
                           SELECT scan, external_id FROM discovery.agent
                           WHERE scan = ANY(%s::uuid[]) LIMIT 1000)""",
                    (run_ids,),
                )
                if deleted.rowcount < 1000:
                    break
            conn.execute("DELETE FROM discovery.run WHERE id = ANY(%s::uuid[])", (run_ids,))
        conn.execute("DELETE FROM discovery.source WHERE name = %s", (name,))

    def delete(self, name: str, expected_revision: int | None = None) -> None:
        with self.connection() as conn:
            row: Final = conn.execute(
                "SELECT revision FROM discovery.source WHERE name = %s AND NOT managed AND installation IS NOT DISTINCT FROM %s FOR UPDATE",
                (name, self._installation),
            ).fetchone()
            if row is None:
                raise DiscoveryConflictError("source missing or managed by Helm")
            if expected_revision is not None and row["revision"] != expected_revision:
                raise DiscoveryConflictError("manual source revision conflict")
            self._remove(conn, name)

    def sync(self, name: str) -> None:
        with self.connection() as conn:
            if not conn.execute(
                """UPDATE discovery.source SET due = now() WHERE name = %s AND installation IS NOT DISTINCT FROM %s AND definition->>'enabled' = 'true'
                   AND NOT retired AND scan IS NULL AND (failures = 0 OR coalesce(retry_until, due) <= now())
                   AND NOT EXISTS (SELECT 1 FROM discovery.cooldown
                                   WHERE scope = discovery.scope_key(definition) AND deadline > now())""",
                (name, self._installation),
            ).rowcount:
                raise DiscoveryConflictError("source missing, disabled, busy or cooling down")
