"""A session's database connection, through the real route and the real tunnel, to a stand-in database."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import replace
from typing import Final

import pytest
from starlette.testclient import TestClient, WebSocketDenialResponse, WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from litellm.proxy.services.tunnel import MAX_OPEN_CONNECTIONS
from tests._master_key import MASTER_KEY
from tests.unit.proxy.agent_sessions.running_proxy import SESSION_ID, TOKEN, Proxy, refusal
from tests.unit.proxy.services.stand_in_api import KEY, Api, grants, send
from tests.unit.proxy.services.stand_in_postgres import GREETING, THREE_ROWS, Postgres, opening, query


@pytest.fixture
def database(api: Api, proxy: Proxy) -> Iterator[Postgres]:
    running: Final = Postgres()
    api.services.append(
        {
            "name": "analytics",
            "type": "postgres",
            "host": f"127.0.0.1:{running.port}",
            "database": "warehouse",
            "tls": "off",
            "auth": {"username_ref": "agent/user", "password_ref": "agent/password"},
        }
    )
    names: Final = ["stripe", "analytics"]
    proxy.grant(services=names)
    grants(proxy, agent=names, team=names)
    yield running
    running.close()


@pytest.fixture
def client(proxy: Proxy) -> Iterator[TestClient]:
    with TestClient(proxy.app) as running:
        yield running


def connect(client: TestClient, name: str = "analytics", token: str = TOKEN) -> WebSocketTestSession:
    return client.websocket_connect(f"/apis/{name}/connect", headers={"authorization": f"Bearer {token}"})


def read(connection: WebSocketTestSession, expected: bytes) -> None:
    received = b""
    while len(received) < len(expected):
        received += connection.receive_bytes()
    assert received == expected


def greeted(connection: WebSocketTestSession) -> None:
    connection.send_bytes(opening("user", "agent"))
    read(connection, GREETING)


def test_a_session_uses_a_database_with_a_login_it_never_sees(client: TestClient, database: Postgres, api: Api) -> None:
    with connect(client) as connection:
        greeted(connection)
        connection.send_bytes(query("select private_thing"))
        read(connection, THREE_ROWS)

    assert database.openings == [opening("user", KEY, "database", "warehouse")]
    assert api.outcomes == [("connect", "done"), ("SELECT", "3 rows")]
    assert [(auth.user_id, call.service) for auth, call in api.logged] == [("alice", "analytics")] * 2


@pytest.mark.parametrize(
    ("name", "code", "status"),
    [("payroll", "service_not_in_session", 403), ("stripe", "request_not_allowed", 403)],
)
@pytest.mark.usefixtures("database")
def test_only_a_database_the_session_was_given_can_be_connected_to(
    client: TestClient, api: Api, name: str, code: str, status: int
) -> None:
    with pytest.raises(WebSocketDenialResponse) as refused, connect(client, name):
        pass
    assert refusal(refused.value) == (status, code)
    assert api.outcomes == [("connect", f"refused, {code}")]


def test_nothing_is_connected_when_the_login_cannot_be_read(client: TestClient, database: Postgres, api: Api) -> None:
    api.secret = None
    with pytest.raises(WebSocketDenialResponse) as refused, connect(client):
        pass
    assert refusal(refused.value) == (503, "credential_unavailable")
    assert database.openings == []


def test_another_kind_of_key_cannot_connect(client: TestClient, database: Postgres) -> None:
    with pytest.raises(WebSocketDenialResponse) as refused, connect(client, token=MASTER_KEY):
        pass
    assert refusal(refused.value) == (403, "route_not_allowed")
    assert database.openings == []


async def test_a_request_to_a_database_is_told_how_to_connect(proxy: Proxy, database: Postgres) -> None:
    answer: Final = await send(proxy, "GET", "/apis/analytics/connect")
    assert refusal(answer) == (403, "request_not_allowed")
    assert "WebSocket" in answer.json()["error"]["message"]
    assert database.openings == []


def _taken_from_the_team(proxy: Proxy, api: Api) -> None:
    grants(proxy, team=["stripe"])


def _session_ends(proxy: Proxy, api: Api) -> None:
    row: Final = proxy.session.rows[SESSION_ID]
    proxy.session.rows[SESSION_ID] = replace(row, ended_at=proxy.session.now)


def _service_moves(proxy: Proxy, api: Api) -> None:
    api.services[-1] = {**api.services[-1], "database": "elsewhere"}


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (_taken_from_the_team, "refused, service_not_in_session"),
        (_session_ends, "the session ended"),
        (_service_moves, "the service was changed"),
    ],
)
@pytest.mark.usefixtures("database")
def test_an_open_connection_ends_when_a_new_one_would_be_refused(
    client: TestClient, proxy: Proxy, api: Api, change: Callable[[Proxy, Api], None], said: str
) -> None:
    with connect(client) as connection:
        greeted(connection)
        change(proxy, api)
        with pytest.raises(WebSocketDisconnect):
            connection.receive_bytes()
    assert api.outcomes == [("connect", "done"), ("disconnect", said)]


@pytest.mark.usefixtures("database")
def test_a_session_has_a_limited_number_of_connections_at_once(client: TestClient) -> None:
    with ExitStack() as opened:
        for _ in range(MAX_OPEN_CONNECTIONS):
            greeted(opened.enter_context(connect(client)))
        with pytest.raises(WebSocketDenialResponse) as refused, connect(client):
            pass
        assert refusal(refused.value) == (429, "too_many_connections")

    with connect(client) as connection:
        greeted(connection)
