import hashlib
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Final
from uuid import UUID, uuid4

from psycopg.errors import UniqueViolation
from psycopg.rows import DictRow

from .contracts import Page, Source
from .store import Connection, Store

MAX_PAGES: Final = 1000


@dataclass(frozen=True)
class Claim:
    name: str
    source: Source
    scan: UUID
    epoch: int
    cursor: str | None
    failures: int


@dataclass(frozen=True)
class _Retry:
    observed: datetime
    deadline: datetime

    @classmethod
    def from_row(cls, row: DictRow) -> "_Retry":
        if not isinstance(row["observed"], datetime) or not isinstance(row["deadline"], datetime):
            raise TypeError("unexpected database timestamp")
        return cls(row["observed"], row["deadline"])


class _ClaimExpired(Exception):
    """Abort the entire transaction, including staged rows and the generation pointer."""


class Inventory(Store):
    def claim(self) -> Claim | None:
        return self._claim_excluding((), 10)

    def _claim_excluding(self, skipped: tuple[str, ...], remaining: int) -> Claim | None:
        if remaining == 0:
            return None
        result: Final = self._claim_one(skipped)
        if isinstance(result, tuple):
            return self._claim_excluding(skipped + result, remaining - 1)
        return result

    def _claim_one(self, skipped: Sequence[str]) -> Claim | None | tuple[str, ...]:
        """Return a claim, the scopes to exclude on retry, or None if idle."""
        with self.connection() as conn:
            # The scope recheck needs a new snapshot even if the database defaults to repeatable read.
            conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            row: Final = conn.execute(
                """SELECT *, discovery.scope_key(definition)::text AS scope
                   FROM discovery.source WHERE discovery.scope_key(definition)::text <> ALL(%s)
                   AND NOT retired AND definition->>'enabled' = 'true'
                   AND installation IS NOT DISTINCT FROM %s
                   AND due <= now() AND (lease_until IS NULL OR lease_until <= now())
                   AND NOT EXISTS (SELECT 1 FROM discovery.cooldown
                                   WHERE scope = discovery.scope_key(definition) AND deadline > now())
                   ORDER BY due, name LIMIT 1 FOR UPDATE SKIP LOCKED""",
                (list(skipped), self._installation),
            ).fetchone()
            if not row:
                return None
            scope: Final = row["scope"]
            if not isinstance(scope, str):
                raise TypeError("unexpected database scope")
            # A shared lock lets unrelated sources progress during a slow cooldown insert.
            guard: Final = conn.execute(
                "SELECT pg_try_advisory_xact_lock_shared(hashtextextended(%s, 0)) AS ready", (scope,)
            ).fetchone()
            # A writer might have committed since selection. Read a fresh snapshot under the lock.
            if (
                not guard
                or not guard["ready"]
                or conn.execute(
                    "SELECT 1 FROM discovery.cooldown WHERE scope = %s::jsonb AND deadline > clock_timestamp()",
                    (scope,),
                ).fetchone()
            ):
                return (scope,)
            scan: Final = row["scan"] or uuid4()
            if not row["scan"]:
                conn.execute("INSERT INTO discovery.run (id, source) VALUES (%s, %s)", (scan, row["name"]))
            expired: Final = row["lease_until"] is not None
            failures: Final = row["failures"] + int(expired) if row["scan"] else 0
            claim: Final = Claim(
                row["name"],
                Source.model_validate(row["definition"]),
                scan,
                row["epoch"] + 1,
                row["continuation"],
                failures,
            )
            if failures >= 5:
                self._finish(conn, claim, "lease_expired", row["pages"])
                return ()
            if expired:
                # Updating needs_refresh rotates resource cursors, even when the value is unchanged.
                conn.execute(
                    "UPDATE discovery.source SET needs_refresh = true WHERE name = %s AND NOT needs_refresh",
                    (claim.name,),
                )
            conn.execute(
                """UPDATE discovery.source SET epoch = epoch + 1, scan = %s, failures = %s, retry_until = NULL,
                   due = now() + interval '30 seconds', lease_until = now() + interval '30 seconds'
                   WHERE name = %s""",
                (scan, failures, row["name"]),
            )
            return claim

    def _consume(self, conn: Connection, claim: Claim) -> DictRow | None:
        # All three rows can be locked by concurrent transactions. Check expiry after acquiring them.
        state: Final = conn.execute(
            "SELECT pages, seen, lease_until FROM discovery.source WHERE name = %s FOR UPDATE", (claim.name,)
        ).fetchone()
        conn.execute("SELECT id FROM discovery.run WHERE id = %s FOR UPDATE", (claim.scan,))
        conn.execute("SELECT singleton FROM discovery.publication FOR UPDATE")
        consumed: Final = conn.execute(
            """UPDATE discovery.source SET epoch = epoch + 1, lease_until = NULL
               WHERE name = %s AND epoch = %s AND scan = %s AND lease_until > clock_timestamp()
               AND installation IS NOT DISTINCT FROM %s""",
            (claim.name, claim.epoch, claim.scan, self._installation),
        )
        return state if consumed.rowcount == 1 else None

    @staticmethod
    def _finish(
        conn: Connection,
        claim: Claim,
        error: str | None,
        pages: int,
        retry: _Retry | None = None,
    ) -> None:
        # Consumption clears lease_until. Recovery leaves it set, so a delayed poll starts at the lost lease.
        conn.execute(
            """UPDATE discovery.run SET status = %s, error = %s, finished_at = now(), pages = %s WHERE id = %s""",
            ("failed" if error else "complete", error, pages, claim.scan),
        )
        conn.execute(
            """UPDATE discovery.source SET active_scan = COALESCE(%s, active_scan),
               published_at = CASE WHEN %s THEN published_at ELSE now() END, needs_refresh = %s,
               pages = 0, continuation = NULL, seen = '{}', failures = %s, last_error = %s,
               lease_until = NULL, scan = NULL, retry_until = COALESCE(%s, now()),
               due = greatest(%s, COALESCE(%s::timestamptz, lease_until, now()) + make_interval(secs => %s))
               WHERE name = %s""",
            (
                None if error else claim.scan,
                bool(error),
                bool(error),
                5 if retry else 0,
                error,
                retry.deadline if retry else None,
                retry.deadline if retry else None,
                retry.observed if retry else None,
                claim.source.interval_seconds,
                claim.name,
            ),
        )

    @contextmanager
    def _claim_transaction(
        self, claim: Claim, *, recording_failure: bool = False
    ) -> Generator[tuple[Connection, DictRow | None], None, None]:
        with self.connection() as conn:
            if recording_failure:
                conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            state: Final = self._consume(conn, claim)
            yield conn, state
            # Even a rejection can wait for locks. Recheck before committing any claim outcome.
            if state and not conn.execute("SELECT 1 WHERE clock_timestamp() < %s", (state["lease_until"],)).fetchone():
                raise _ClaimExpired

    def defer(self, claim: Claim) -> None:
        try:
            with self._claim_transaction(claim) as (conn, state):
                if state:
                    conn.execute("UPDATE discovery.source SET due = clock_timestamp() WHERE name = %s", (claim.name,))
        except _ClaimExpired:
            return

    def _record_cooldown(self, claim: Claim, seconds: int) -> _Retry | None:
        # A provider deadline belongs to the cloud scope. It must survive a late scan rollback.
        with self.connection() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            source: Final = conn.execute(
                "SELECT discovery.scope_key(definition)::text AS scope FROM discovery.source WHERE name = %s FOR UPDATE",
                (claim.name,),
            ).fetchone()
            if not source:
                return None
            # Admit the provider response under the source lock. Waiting for the scope can outlive
            # the lease, but cannot change the locked owner. Scan progress needs its own live claim.
            admitted: Final = conn.execute(
                """SELECT statement_timestamp() AS observed FROM discovery.source
                   WHERE name = %s AND scan = %s AND epoch = %s
                     AND installation IS NOT DISTINCT FROM %s AND lease_until > clock_timestamp()""",
                (claim.name, claim.scan, claim.epoch, self._installation),
            ).fetchone()
            if not admitted:
                return None
            conn.execute("SET LOCAL lock_timeout = '2s'")
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (source["scope"],))
            saved: Final = conn.execute(
                """INSERT INTO discovery.cooldown AS c (scope, deadline)
                   VALUES (%s::jsonb, %s::timestamptz + make_interval(secs => %s))
                   ON CONFLICT (scope) DO UPDATE SET deadline = greatest(c.deadline, excluded.deadline)
                   RETURNING %s::timestamptz AS observed, deadline""",
                (source["scope"], admitted["observed"], seconds, admitted["observed"]),
            ).fetchone()
            return _Retry.from_row(saved) if saved else None

    @staticmethod
    def _local_deadline(conn: Connection, seconds: int) -> _Retry:
        row: Final = conn.execute(
            "SELECT statement_timestamp() AS observed, statement_timestamp() + make_interval(secs => %s) AS deadline",
            (seconds,),
        ).fetchone()
        if not row:
            raise RuntimeError("missing database clock")
        return _Retry.from_row(row)

    def fail(self, claim: Claim, error: str, retry_seconds: int | None = None, *, shared: bool = True) -> bool:
        provider_retry: Final = self._record_cooldown(claim, retry_seconds) if retry_seconds and shared else None
        if retry_seconds and shared and provider_retry is None:
            return False
        try:
            with self._claim_transaction(claim, recording_failure=True) as (conn, state):
                if not state:
                    return False
                retry: Final = (
                    self._local_deadline(conn, retry_seconds)
                    if retry_seconds is not None and provider_retry is None
                    else provider_retry
                )
                if retry is None or claim.failures >= 4:
                    self._finish(conn, claim, error, state["pages"], retry if retry_seconds else None)
                else:
                    conn.execute(
                        """UPDATE discovery.source SET failures = failures + 1, needs_refresh = true, last_error = %s,
                           retry_until = %s, due = %s WHERE name = %s""",
                        (error, retry.deadline, retry.deadline, claim.name),
                    )
                return True
        except _ClaimExpired:
            return False

    @staticmethod
    def _same_project(conn: Connection, claim: Claim, page: Page) -> bool:
        # The parser has already checked every resource path and project on this page.
        if claim.source.provider != "vertex_ai" or not claim.cursor:
            return True
        if not page.cursor:
            # An older worker may have staged mixed projects. Check the whole scan once.
            checked: Final = conn.execute(
                """SELECT min(project) IS NOT DISTINCT FROM max(project) AS consistent
                   FROM (
                       SELECT split_part(external_id, '/', 2) COLLATE "C" AS project
                       FROM discovery.agent WHERE scan = %s
                       UNION ALL SELECT split_part(%s::text, '/', 2)
                   ) AS projects""",
                (claim.scan, page.agents[0].external_id if page.agents else None),
            ).fetchone()
            return checked is not None and checked["consistent"] is True
        if not page.agents:
            return True
        first: Final = conn.execute(
            """SELECT split_part(external_id, '/', 2) = split_part(%s, '/', 2) AS same_project
               FROM discovery.agent WHERE scan = %s ORDER BY external_id LIMIT 1""",
            (page.agents[0].external_id, claim.scan),
        ).fetchone()
        return first is None or first["same_project"] is True

    def commit(self, claim: Claim, page: Page) -> bool:
        try:
            with self._claim_transaction(claim) as (conn, state):
                if not state:
                    return False
                count: Final = state["pages"] + 1
                digest: Final = hashlib.sha256(page.cursor.encode()).hexdigest() if page.cursor else None
                if digest and (count >= MAX_PAGES or digest in state["seen"]):
                    reason: Final = "invalid_page" if digest in state["seen"] else "page_limit"
                    self._finish(conn, claim, reason, count - 1)
                    return False
                if not self._same_project(conn, claim, page):
                    self._finish(conn, claim, "invalid_page", count - 1)
                    return False
                if page.agents:
                    with conn.cursor() as cur:
                        cur.executemany(
                            "INSERT INTO discovery.agent (scan, external_id, name, version) VALUES (%s,%s,%s,%s)",
                            [(claim.scan, a.external_id, a.name, a.version) for a in page.agents],
                        )
                if not digest:
                    self._finish(conn, claim, None, count)
                else:
                    conn.execute(
                        """UPDATE discovery.source SET continuation = %s, seen = array_append(seen,%s),
                           pages = %s, due = now(), failures = 0, last_error = NULL WHERE name = %s""",
                        (page.cursor, digest, count, claim.name),
                    )
                    conn.execute("UPDATE discovery.run SET pages = %s WHERE id = %s", (count, claim.scan))
                return True
        except _ClaimExpired:
            return False
        except UniqueViolation:
            self.fail(claim, "invalid_page")
            return False

    def collect(self) -> None:
        with self.connection() as conn:
            conn.execute(
                """DELETE FROM discovery.agent WHERE (scan, external_id) IN (
                       SELECT a.scan, a.external_id FROM discovery.run r
                       JOIN discovery.source s ON s.name = r.source
                       JOIN discovery.agent a ON a.scan = r.id
                       WHERE r.finished_at IS NOT NULL AND r.id IS DISTINCT FROM s.active_scan LIMIT 1000)"""
            )
            conn.execute(
                """DELETE FROM discovery.run WHERE id IN (
                       SELECT r.id FROM discovery.run r JOIN discovery.source s ON s.name = r.source
                       WHERE NOT s.retired AND r.finished_at < now() - interval '7 days' AND r.id IS DISTINCT FROM s.active_scan
                       AND NOT EXISTS (SELECT 1 FROM discovery.agent WHERE scan = r.id) LIMIT 100)"""
            )
            conn.execute(
                """DELETE FROM discovery.cooldown WHERE deadline <= now() AND scope IN (
                       SELECT scope FROM discovery.cooldown WHERE deadline <= now() ORDER BY deadline LIMIT 100)"""
            )
            conn.execute(
                """INSERT INTO discovery.worker_progress VALUES (%s, clock_timestamp())
                   ON CONFLICT (worker_group) DO UPDATE SET completed_at = excluded.completed_at""",
                (self.worker_group,),
            )

    def ready(self) -> bool:
        if self.last_tick is not None and time.monotonic() - self.last_tick > 60:
            return False
        with self.connection() as conn:
            return (
                conn.execute(
                    """SELECT 1 FROM discovery.worker_progress WHERE worker_group = %s
                   AND completed_at >= clock_timestamp() - interval '60 seconds'""",
                    (self.worker_group,),
                ).fetchone()
                is not None
            )
