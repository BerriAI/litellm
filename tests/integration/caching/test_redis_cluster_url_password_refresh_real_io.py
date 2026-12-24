from __future__ import annotations

import asyncio
import json
import secrets
import shutil
import subprocess
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import eventually
from integration._support.ports import allocate_port
from integration._support.process import stop_child
from redis import Redis
from redis import asyncio as async_redis
from redis.exceptions import AuthenticationError, RedisClusterException, RedisError
from redis.exceptions import ConnectionError as RedisConnectionError

from litellm._redis import get_redis_async_client

HOST: Final = "127.0.0.1"
PONG: Final = "PONG"
AMBIENT_REDIS_SETTINGS: Final = (
    "REDIS_URL",
    "REDIS_HOST",
    "REDIS_PORT",
    "REDIS_USERNAME",
    "REDIS_PASSWORD",
    "REDIS_SSL",
    "REDIS_CLUSTER_NODES",
    "REDIS_SENTINEL_NODES",
    "REDIS_PASSWORD_REFRESH",
)


@dataclass(frozen=True)
class PlaintextClusterNode:
    port: int
    password: str
    admin: Redis


def _owned_node_answers(admin: Redis, pid: int) -> bool:
    try:
        return int(admin.info("server")["process_id"]) == pid
    except RedisConnectionError:
        return False


def _auth_commands_received(node: PlaintextClusterNode) -> int:
    return int(node.admin.info("commandstats").get("cmdstat_auth", {"calls": 0})["calls"])


def _requires_its_password(node: PlaintextClusterNode) -> bool:
    with Redis(host=HOST, port=node.port, socket_timeout=5) as anonymous, pytest.raises(AuthenticationError):
        anonymous.ping()
    with Redis(host=HOST, port=node.port, password=node.password, socket_timeout=5) as authenticated:
        return bool(authenticated.ping())


async def _ping_answer(client: async_redis.Redis | async_redis.RedisCluster) -> str:
    try:
        return PONG if await client.ping() else "no reply"
    except (RedisError, RedisClusterException) as error:
        return str(error)


@pytest.fixture
def plaintext_cluster_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[PlaintextClusterNode]:
    """A one-node Redis Cluster that speaks no TLS and requires a password made for this test."""
    for name in AMBIENT_REDIS_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("REDIS_PASSWORD_REFRESH_SECONDS", "0")
    binary: Final = shutil.which("redis-server")
    assert binary is not None, "redis-server must be on PATH to start the owned cluster node"
    port: Final = allocate_port()
    password: Final = secrets.token_hex(16)
    with (tmp_path / "redis-cluster-node.log").open("w") as log:
        process: Final = subprocess.Popen(
            (
                binary,
                "--bind",
                HOST,
                "--port",
                str(port),
                "--cluster-enabled",
                "yes",
                "--cluster-port",
                str(allocate_port()),
                "--cluster-config-file",
                str(tmp_path / "nodes.conf"),
                "--dir",
                str(tmp_path),
                "--save",
                "",
                "--appendonly",
                "no",
            ),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with Redis(host=HOST, port=port, socket_timeout=5, socket_connect_timeout=1) as admin:
                eventually(lambda: _owned_node_answers(admin, process.pid), bool)
                admin.execute_command("CLUSTER", "ADDSLOTS", *range(16384))
                eventually(lambda: admin.cluster("INFO")["cluster_state"], lambda state: state == "ok")
                admin.config_set("requirepass", password)
                yield PlaintextClusterNode(port, password, admin)
        finally:
            stop_child(process, grace_seconds=5)


@pytest.mark.parametrize(
    "url_template",
    [
        pytest.param("rediss://:{password}@{host}:{port}", id="password-in-userinfo"),
        pytest.param("rediss://{host}:{port}?password={password}", id="password-in-query"),
    ],
)
def test_password_refresh_keeps_a_cluster_rediss_url_password_off_the_plaintext_async_client(
    plaintext_cluster_node: PlaintextClusterNode, monkeypatch: pytest.MonkeyPatch, url_template: str
) -> None:
    node: Final = plaintext_cluster_node
    url_variable: Final = f"CLUSTER_CACHE_URL_{uuid.uuid4().hex.upper()}"
    monkeypatch.setenv(url_variable, url_template.format(password=node.password, host=HOST, port=node.port))
    assert _requires_its_password(node), "the node must refuse commands until it is given this test's password"
    auth_commands_before: Final = _auth_commands_received(node)

    with asyncio.Runner() as loop:
        client: Final = get_redis_async_client(
            url=f"os.environ/{url_variable}",
            startup_nodes=[{"host": HOST, "port": node.port}],
            password_refresh=True,
            health_check_interval=0,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        try:
            answer: Final = loop.run(_ping_answer(client))
        finally:
            loop.run(client.aclose())

    assert "Authentication required" in answer, (
        "a node that speaks no TLS accepted the async cluster client, so the rediss:// url's password crossed a "
        f"connection without TLS; the node answered {answer!r}"
    )
    assert _auth_commands_received(node) == auth_commands_before, (
        "the node received an AUTH command over a connection without TLS"
    )


def test_password_refresh_keeps_an_environment_only_cluster_rediss_url_password_off_the_plaintext_async_client(
    plaintext_cluster_node: PlaintextClusterNode, monkeypatch: pytest.MonkeyPatch
) -> None:
    node: Final = plaintext_cluster_node
    monkeypatch.setenv("REDIS_URL", f"rediss://:{node.password}@{HOST}:{node.port}")
    monkeypatch.setenv("REDIS_CLUSTER_NODES", json.dumps([{"host": HOST, "port": node.port}]))
    monkeypatch.setenv("REDIS_PASSWORD_REFRESH", "true")
    assert _requires_its_password(node), "the node must refuse commands until it is given this test's password"
    auth_commands_before: Final = _auth_commands_received(node)

    with asyncio.Runner() as loop:
        client: Final = get_redis_async_client(health_check_interval=0, socket_timeout=5, socket_connect_timeout=5)
        try:
            answer: Final = loop.run(_ping_answer(client))
        finally:
            loop.run(client.aclose())

    assert "Authentication required" in answer, (
        "a node that speaks no TLS accepted the async cluster client, so the REDIS_URL password crossed a "
        f"connection without TLS; the node answered {answer!r}"
    )
    assert _auth_commands_received(node) == auth_commands_before, (
        "the node received an AUTH command over a connection without TLS"
    )


def test_password_refresh_still_re_reads_a_cluster_password_given_in_the_password_setting(
    plaintext_cluster_node: PlaintextClusterNode, monkeypatch: pytest.MonkeyPatch
) -> None:
    node: Final = plaintext_cluster_node
    password_variable: Final = f"CLUSTER_CACHE_PASSWORD_{uuid.uuid4().hex.upper()}"
    rotated_password: Final = secrets.token_hex(16)
    monkeypatch.setenv(password_variable, node.password)
    assert _requires_its_password(node), "the node must refuse commands until it is given this test's password"

    with asyncio.Runner() as loop:
        client: Final = get_redis_async_client(
            startup_nodes=[{"host": HOST, "port": node.port}],
            password=f"os.environ/{password_variable}",
            password_refresh=True,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        try:
            before_rotation: Final = loop.run(_ping_answer(client))
            monkeypatch.setenv(password_variable, rotated_password)
            node.admin.config_set("requirepass", rotated_password)
            dropped_connections: Final = node.admin.client_kill_filter(user="default", skipme=True)
            after_rotation: Final = eventually(
                lambda: loop.run(_ping_answer(client)),
                lambda reply: reply == PONG,
                seconds=30,
                return_last_on_timeout=True,
            )
        finally:
            loop.run(client.aclose())

    with Redis(host=HOST, port=node.port, password=node.password, socket_timeout=5) as stale:
        with pytest.raises(AuthenticationError):
            stale.ping()
    assert before_rotation == PONG, f"the node answered {before_rotation!r} to the configured password"
    assert dropped_connections > 0, "the client held no connection to drop, so it never had to authenticate again"
    assert after_rotation == PONG, f"the node answered {after_rotation!r} after its password was rotated"


def test_password_refresh_still_re_reads_a_cluster_password_held_in_a_url_without_tls(
    plaintext_cluster_node: PlaintextClusterNode, monkeypatch: pytest.MonkeyPatch
) -> None:
    node: Final = plaintext_cluster_node
    url_variable: Final = f"CLUSTER_CACHE_URL_{uuid.uuid4().hex.upper()}"
    rotated_password: Final = secrets.token_hex(16)
    monkeypatch.setenv(url_variable, f"redis://:{node.password}@{HOST}:{node.port}")
    assert _requires_its_password(node), "the node must refuse commands until it is given this test's password"

    with asyncio.Runner() as loop:
        client: Final = get_redis_async_client(
            url=f"os.environ/{url_variable}",
            startup_nodes=[{"host": HOST, "port": node.port}],
            password_refresh=True,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        try:
            before_rotation: Final = loop.run(_ping_answer(client))
            monkeypatch.setenv(url_variable, f"redis://:{rotated_password}@{HOST}:{node.port}")
            node.admin.config_set("requirepass", rotated_password)
            dropped_connections: Final = node.admin.client_kill_filter(user="default", skipme=True)
            after_rotation: Final = eventually(
                lambda: loop.run(_ping_answer(client)),
                lambda reply: reply == PONG,
                seconds=30,
                return_last_on_timeout=True,
            )
        finally:
            loop.run(client.aclose())

    assert before_rotation == PONG, f"the node answered {before_rotation!r} to the url's password"
    assert dropped_connections > 0, "the client held no connection to drop, so it never had to authenticate again"
    assert after_rotation == PONG, f"the node answered {after_rotation!r} after its password was rotated"
