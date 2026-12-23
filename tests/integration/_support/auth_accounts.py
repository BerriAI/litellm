"""A proxy with the account fields switched on, and the holders and servers its MCP account contracts act on."""

import json
import os
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeVar

import psycopg
import pytest
import yaml
from integration._support.auth_profiles import SIGNING_VALUE, bearer_profile, store_profiles
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment, string_value
from integration._support.database import read_rows, write_rows
from integration._support.mcp import McpPeer, call_tool, mcp_peer, register_mcp, tool_calls
from integration._support.process import CONFIGURATION, owned_proxy, private_state
from psycopg import sql
from pydantic import JsonValue, TypeAdapter

from litellm.models.mcp_server import Holder, HolderKind

SWITCH: Final = "LITELLM_ENABLE_MCP_AUTH_PROFILE_ADMIN"
# Pods reload stored servers every two seconds, so a test waits for a fact instead of the default half minute.
SWITCHED_ON: Final = MappingProxyType(
    {
        SWITCH: "true",
        "LITELLM_SALT_KEY": SIGNING_VALUE,
        "LITELLM_ENABLE_MCP_STDIO": "true",
        "PROXY_CONFIG_RELOAD_INTERVAL_SECONDS": "2",
    }
)
DEFAULT_CREDENTIAL: Final = b" ".join((b"Bearer", b"default-bearer"))
LICENSE_REASON: Final = "needs an enterprise license: set LITELLM_LICENSE"
LICENSE: Final = os.environ.get("LITELLM_LICENSE")
LICENSED: Final = pytest.mark.skipif(not LICENSE, reason=LICENSE_REASON)
_DEFAULTS: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_Answer = TypeVar("_Answer")

_HOLDER_TABLE: Final[Mapping[HolderKind, tuple[str, str]]] = MappingProxyType(
    {
        "key": ("LiteLLM_VerificationToken", "token"),
        "team": ("LiteLLM_TeamTable", "team_id"),
        "agent": ("LiteLLM_AgentsTable", "agent_id"),
    }
)


@dataclass(frozen=True, slots=True)
class Cluster:
    """One switched-on proxy with its own database and Redis. ``environment`` boots another pod beside it."""

    pod: Gateway
    database_url: str
    environment: Mapping[str, str]


@contextmanager
def switched_cluster(
    directory: Path,
    overrides: Mapping[str, str] = MappingProxyType({}),
    *,
    sections: Mapping[str, object] = MappingProxyType({}),
    remove_environment: tuple[str, ...] = (),
) -> Iterator[Cluster]:
    """``sections`` are merged over the default config, one level deep."""
    with gateway_from_environment() as shared, private_state(directory, os.environ) as state:
        environment: Final = MappingProxyType({**state.environment, **SWITCHED_ON, **overrides})
        config: Final = _configured(directory, sections) if sections else None
        with owned_proxy(shared, directory, environment, config=config, remove_environment=remove_environment) as pod:
            yield Cluster(replace(pod, database_url=state.database_url), state.database_url, environment)


def _configured(directory: Path, sections: Mapping[str, object]) -> Path:
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
    merged: Final = {
        **settings,
        **{
            name: {**CONFIGURATION.validate_python(settings.get(name) or {}), **value}
            if isinstance(value, dict)
            else value
            for name, value in sections.items()
        },
    }
    config: Final = directory / f"config-{uuid.uuid4().hex}.yaml"
    config.write_text(yaml.safe_dump(merged))
    return config


@contextmanager
def joined_pod(
    cluster: Cluster, directory: Path, overrides: Mapping[str, str] = MappingProxyType({})
) -> Iterator[Gateway]:
    """Another pod on the cluster's database and Redis."""
    with owned_proxy(cluster.pod, directory, {**cluster.environment, **overrides}) as pod:
        yield replace(pod, database_url=cluster.database_url)


def use_cluster_database(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point this process's SQL helpers and encryption at what the cluster's pods use."""
    monkeypatch.setenv("DATABASE_URL", cluster.database_url)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", SIGNING_VALUE)


@dataclass(frozen=True, slots=True)
class Tickets:
    """A registered server whose default credential is a bearer token, and the upstream it calls."""

    server: str
    alias: str
    peer: McpPeer

    def credential(self, pod: Gateway, key: str) -> tuple[int, bytes | None]:
        """The status of one call and the Authorization the upstream got, if it was reached."""
        self.peer.drain()
        response: Final = call_tool(pod, key, self.server, f"{self.alias}-add", {"a": 2, "b": 3})
        calls: Final = tool_calls(self.peer.drain())
        headers: Final = TypeAdapter(dict[bytes, bytes]).validate_python(calls[0]["headers"]) if calls else {}
        return response.status_code, headers.get(b"authorization")

    def settles(self, pods: Sequence[Gateway], key: str, expected: tuple[int, bytes | None]) -> None:
        for pod in pods:
            eventually(partial(self.credential, pod, key), lambda found: found == expected, seconds=45)


def bearer(token: str) -> tuple[int, bytes]:
    return 200, f"Bearer {token}".encode()


@contextmanager
def tickets_server(scenario: Scenario, *accounts: str, **fields: object) -> Iterator[Tickets]:
    """``accounts`` are stored as bearer accounts whose token is ``<name>-token``."""
    with mcp_peer() as peer:
        alias: Final = "tickets" + uuid.uuid4().hex[:8]
        server: Final = register_mcp(
            scenario,
            peer,
            alias,
            **{"auth_type": "bearer_token", "credentials": {"auth_value": "default-bearer"}, **fields},
        )
        if accounts:
            seed_accounts(server, *accounts)
        yield Tickets(server, alias, peer)


def seed_accounts(server_id: str, *names: str) -> None:
    store_profiles(server_id, tuple(bearer_profile(name, f"{name}-token") for name in names), SIGNING_VALUE)


def key_hash(key: str) -> str:
    return sha256(key.encode()).hexdigest()


def key_holder(key: str) -> Holder:
    return Holder("key", key_hash(key))


def permission_of(holder: Holder) -> Mapping[str, JsonValue] | None:
    table, column = _HOLDER_TABLE[holder.kind]
    query: Final = sql.SQL(
        "SELECT p.object_permission_id, p.mcp_servers, p.mcp_auth_profiles FROM {} h "
        'JOIN "LiteLLM_ObjectPermissionTable" p ON p.object_permission_id = h.object_permission_id WHERE h.{} = %s'
    ).format(sql.Identifier(table), sql.Identifier(column))
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        found: Final = connection.execute(query, (holder.id,)).fetchone()
    if found is None:
        return None
    identity, servers, grants = found
    return {"object_permission_id": identity, "mcp_servers": servers, "mcp_auth_profiles": grants}


def permission_id(holder: Holder) -> str:
    permission: Final = permission_of(holder)
    assert permission is not None, f"{holder} links no permission row"
    return string_value(permission["object_permission_id"])


def grants_of(holder: Holder) -> JsonValue:
    permission: Final = permission_of(holder)
    return None if permission is None else permission["mcp_auth_profiles"]


def write_grants(holder: Holder, grants: JsonValue) -> None:
    write_rows(
        'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = %s::jsonb WHERE object_permission_id = %s',
        (json.dumps(grants), permission_id(holder)),
    )


def row_of(holder: Holder) -> Mapping[str, JsonValue]:
    table, column = _HOLDER_TABLE[holder.kind]
    query: Final = sql.SQL("SELECT to_jsonb(h) - 'updated_at' AS row FROM {} h WHERE {} = %s").format(
        sql.Identifier(table), sql.Identifier(column)
    )
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        (row,) = connection.execute(query, (holder.id,)).fetchall()
    return TypeAdapter(dict[str, JsonValue]).validate_python(row[0])


def is_column(table: str, column: str, value: str) -> sql.Composable:
    """A trigger condition on the written row of ``table``."""
    return sql.SQL("NEW.{} = {}").format(sql.Identifier(column), sql.Literal(value))


def writes_accounts_of(server_id: str) -> sql.Composable:
    """A trigger condition on a permission row whose new map names the server."""
    return sql.SQL("jsonb_exists(NEW.mcp_auth_profiles, {})").format(sql.Literal(server_id))


@contextmanager
def refused_writes(table: str, condition: sql.Composable, *, at_commit: bool = False) -> Iterator[None]:
    """Postgres itself refuses every insert or update of ``table`` that matches, at the statement or at commit."""
    name: Final = sql.Identifier(f"refuse_{uuid.uuid4().hex}")
    target: Final = sql.Identifier(table)
    timing: Final = sql.SQL("DEFERRED" if at_commit else "IMMEDIATE")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(
            sql.SQL(
                "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'injected write failure'; END $$"
            ).format(name)
        )
        admin.execute(
            sql.SQL(
                "CREATE CONSTRAINT TRIGGER {} AFTER INSERT OR UPDATE ON {} DEFERRABLE INITIALLY {} "
                "FOR EACH ROW WHEN ({}) EXECUTE FUNCTION {}()"
            ).format(name, target, timing, condition, name)
        )
        try:
            yield
        finally:
            admin.execute(sql.SQL("DROP TRIGGER {} ON {}").format(name, target))
            admin.execute(sql.SQL("DROP FUNCTION {}()").format(name))


def while_row_is_locked(
    table: str, column: str, value: str, request: Callable[[], _Answer], meanwhile: sql.Composable | None = None
) -> _Answer:
    """Hold the row, start ``request``, wait until it is blocked on the row, run ``meanwhile`` and commit."""
    locked: Final = sql.SQL("SELECT 1 FROM {} WHERE {} = %s FOR UPDATE").format(
        sql.Identifier(table), sql.Identifier(column)
    )
    blocked: Final = (
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0"
    )
    with ThreadPoolExecutor(max_workers=1) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        assert holder.execute(locked, (value,)).fetchone() is not None
        sent: Final[Future[_Answer]] = pool.submit(request)

        def waiting() -> bool:
            with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as observer:
                found: Final = observer.execute(blocked).fetchone()
            return found is not None and found[0] > 0

        eventually(lambda: (waiting(), sent.done()), lambda state: any(state), seconds=10)
        assert not sent.done(), f"the request answered without reaching the locked row: {sent.result()!r}"
        if meanwhile is not None:
            holder.execute(meanwhile)
        holder.commit()
        return sent.result(timeout=30)


def delete_row(table: str, column: str, value: str) -> sql.Composable:
    return sql.SQL("DELETE FROM {} WHERE {} = {}").format(
        sql.Identifier(table), sql.Identifier(column), sql.Literal(value)
    )


def created_by_its_owner(key: str, owner: str) -> None:
    """Only the user who created a key may edit it without being an admin."""
    write_rows('UPDATE "LiteLLM_VerificationToken" SET created_by = %s WHERE token = %s', (owner, key_hash(key)))


def shown_grants(permission: object) -> object:
    """The map an answer's object_permission shows."""
    assert isinstance(permission, dict), f"the answer shows no object_permission: {permission!r}"
    return permission.get("mcp_auth_profiles")


def user_key(scenario: Scenario, role: str, **fields: JsonValue) -> str:
    return scenario.key(user_id=scenario.user(user_role=role), **fields)


def rows_of_server(server_id: str) -> Sequence[Mapping[str, JsonValue]]:
    return read_rows(
        "SELECT to_jsonb(s) - 'updated_at' AS row FROM \"LiteLLM_MCPServerTable\" s WHERE server_id = %s", (server_id,)
    )
