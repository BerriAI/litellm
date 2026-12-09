"""Run each TLS contract row through psql, Prisma's schema engine, and the Rust pool."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Final, TypedDict
from urllib.parse import parse_qsl, urlencode

import yaml

from litellm.rust_bridge import _rust


class Case(TypedDict, total=False):
    name: str
    query: str
    mode: str
    root: str
    offered: bool
    prisma: str
    prisma_mode: str


class Events:
    def record(self, *args: object) -> None:
        pass


async def pool_connects(url: str) -> bool:
    try:
        endpoint: Final = await _rust.DatabaseEndpoint.resolve(url, 1)
        pool: Final = await _rust.RustDatabase.connect(Events(), endpoint)
        try:
            await pool.health_check()
        finally:
            await pool.close()
    except (ValueError, _rust.RustDatabaseFailure):
        return False
    return True


def connects(command: list[str], environment: dict[str, str]) -> bool:
    result: Final = subprocess.run(
        command, input="SELECT 1;", capture_output=True, text=True, timeout=30, env=environment
    )
    if result.returncode < 0:
        raise RuntimeError(f"{command[0]} terminated with signal {-result.returncode}")
    return result.returncode == 0


def expected(case: Case, server: str, client: str) -> bool:
    identity: Final = "client.crt" in case["query"]
    binding: Final = "channel_binding=require" in case["query"]
    if identity:
        return client == "psql" and server in {"right", "mutual"}
    if binding:
        return False
    if server == "mutual":
        return False
    if "offered" in case:
        return server in {"plain", "right"}
    mode: Final = case.get("prisma_mode", case["mode"]) if client == "prisma" else case["mode"]
    if mode in {"disable", "prefer"}:
        return True
    if mode == "require":
        return server != "plain"
    if not case.get("root"):
        return False
    return server == "right" or (mode == "verify-ca" and server == "wrong")


async def main(server: str, port: str, work: Path) -> None:
    fixture: Final = Path(__file__).resolve().parents[4] / "litellm/rust/crates/db-resolve/tests/fixtures/tls.yaml"
    cases: Final[list[Case]] = yaml.safe_load(fixture.read_text())
    for case in cases:
        pairs: Final = [
            (key, str(work / value) if value.endswith((".pem", ".key", ".crt")) else value)
            for key, value in parse_qsl(case["query"])
        ]
        url: Final = f"postgresql://matrix@localhost:{port}/postgres?{urlencode([*pairs, ('connect_timeout', '2'), ('pool_timeout', '2')])}"
        env: Final = {**os.environ, "PGSSLKEY": str(work / "client.key")}
        psql: Final = connects(["psql", "-X", "-v", "ON_ERROR_STOP=1", "-d", _rust.libpq_url(url)], env)
        try:
            prisma_url: Final = _rust.quaint_url(url, lambda path, _host, _port: path)
        except ValueError:
            prisma: bool = False
        else:
            prisma = connects(["prisma", "db", "execute", "--stdin", "--url", prisma_url], env)
        pool: Final = await pool_connects(url)
        for client, actual in (("psql", psql), ("prisma", prisma), ("pool", pool)):
            wanted: Final = expected(case, server, client)
            if actual != wanted:
                raise AssertionError(f"{server} / {case['name']} / {client}: expected connects={wanted}, got {actual}")
        sys.stdout.write(f"{server} / {case['name']} passed\n")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], Path(sys.argv[3])))
