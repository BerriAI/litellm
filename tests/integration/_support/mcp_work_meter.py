from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import psycopg
import yaml
from integration._support.client import Gateway, eventually
from integration._support.database import scratch_database
from integration._support.mcp import McpPeer
from integration._support.process import owned_proxy
from integration._support.redis_process import owned_redis
from redis import Redis

ATTEMPTS: Final = 3
QUIET_SECONDS: Final = 0.3
SESSION_STATEMENTS: Final = (
    r"^\s*(BEGIN|COMMIT|ROLLBACK|SET|SHOW|DEALLOCATE|DISCARD|SELECT (pg_catalog\.)?set_config)\y"
)
CONFIG: Final = {
    "general_settings": {
        "master_key": "os.environ/LITELLM_MASTER_KEY",
        "store_model_in_db": True,
        "proxy_batch_write_at": 3600,
        "proxy_batch_polling_interval": 3600,
    },
    "litellm_settings": {
        "enable_redis_auth_cache": True,
        "cache": True,
        "cache_params": {"type": "redis", "host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"},
    },
}


@dataclass(frozen=True, slots=True)
class Totals:
    postgres: int
    redis: int
    upstream: int


@dataclass(frozen=True, slots=True)
class Work:
    postgres: Counter[str]
    redis: Counter[str]
    upstream: Counter[str]

    def totals(self) -> Totals:
        return Totals(self.postgres.total(), self.redis.total(), self.upstream.total())

    def __str__(self) -> str:
        return "\n".join(
            (*_lines("postgres", self.postgres), *_lines("redis", self.redis), *_lines("upstream", self.upstream))
        )


def _lines(service: str, counted: Counter[str]) -> Iterator[str]:
    return (f"{count:4} {service}: {' '.join(what.split())[:200]}" for what, count in counted.most_common())


def _least(first: Work, second: Work) -> Work:
    return Work(first.postgres & second.postgres, first.redis & second.redis, first.upstream & second.upstream)


@dataclass(frozen=True, slots=True)
class Reading:
    postgres: Counter[str]
    redis: Counter[str]
    dropped: tuple[object, ...] | None


@dataclass(frozen=True, slots=True)
class WorkMeter:
    """Counts what one gateway asks of a database, a Redis and an MCP server that nothing else uses."""

    gateway: Gateway
    peer: McpPeer
    statistics: psycopg.Connection[tuple[object, ...]]
    database: str
    redis: Redis

    def least(self, prepare: Callable[[], Callable[[], object]]) -> Work:
        """What every one of several tries did, because background jobs can only ever add."""
        return reduce(_least, tuple(self._undisturbed(prepare) for _ in range(ATTEMPTS)))

    def _undisturbed(self, prepare: Callable[[], Callable[[], object]]) -> Work:
        work: Final = eventually(lambda: self._measure(prepare()), lambda measured: measured is not None, seconds=60)
        assert work is not None
        return work

    def _measure(self, action: Callable[[], object]) -> Work | None:
        before: Final = self._once_quiet()
        self.peer.drain()
        action()
        after: Final = self._once_quiet()
        requests: Final = self.peer.drain()
        if after.dropped != before.dropped:
            return None
        return Work(
            after.postgres - before.postgres,
            after.redis - before.redis,
            Counter(_rpc_method(request) for request in requests),
        )

    def _once_quiet(self) -> Reading:
        def two_readings() -> tuple[Reading, Reading]:
            first: Final = self._read()
            time.sleep(QUIET_SECONDS)
            return first, self._read()

        return eventually(two_readings, lambda readings: readings[0] == readings[1], seconds=30)[1]

    def _read(self) -> Reading:
        dropped: Final = self.statistics.execute("SELECT dealloc::int FROM pg_stat_statements_info").fetchone()
        statements: Final = self.statistics.execute(
            "SELECT s.query, sum(s.calls)::int FROM pg_stat_statements s JOIN pg_database d ON d.oid = s.dbid "
            "WHERE d.datname = %s AND s.query !~* %s GROUP BY s.query",
            (self.database, SESSION_STATEMENTS),
        ).fetchall()
        commands: Final = self.redis.info("commandstats")
        return Reading(
            Counter({str(query): calls for query, calls in statements if isinstance(calls, int)}),
            Counter(
                {
                    name.removeprefix("cmdstat_"): stats["calls"]
                    for name, stats in commands.items()
                    if name != "cmdstat_info"
                }
            ),
            dropped,
        )


def _rpc_method(request: Mapping[str, object]) -> str:
    body: Final = request["body"]
    assert isinstance(body, dict)
    return str(body["method"])


@contextmanager
def metered_gateway(shared: Gateway, peer: McpPeer, directory: Path) -> Iterator[WorkMeter]:
    config: Final = directory / "metered.yaml"
    config.write_text(yaml.safe_dump(CONFIG))
    with scratch_database("metered") as database, owned_redis(directory) as cache:
        address: Final = urlsplit(database)
        environment: Final = {
            "DATABASE_URL": database,
            "REDIS_HOST": cache.host,
            "REDIS_PORT": str(cache.port),
            "PRISMA_HEALTH_WATCHDOG_ENABLED": "false",
            # Nothing cached may expire between two tries, however slow the machine is.
            "DEFAULT_IN_MEMORY_TTL": "600",
            "DEFAULT_MANAGEMENT_OBJECT_IN_MEMORY_CACHE_TTL": "600",
        }
        with (
            owned_proxy(shared, directory, environment, config=config) as gateway,
            psycopg.connect(urlunsplit(address._replace(path="/postgres")), autocommit=True) as statistics,
            Redis(host=cache.host, port=cache.port) as redis,
        ):
            statistics.execute("CREATE EXTENSION IF NOT EXISTS pg_stat_statements")
            yield WorkMeter(
                replace(gateway, database_url=database), peer, statistics, address.path.removeprefix("/"), redis
            )
