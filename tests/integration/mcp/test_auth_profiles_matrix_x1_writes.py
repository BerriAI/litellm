from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

import psycopg
import pytest
from integration._support.mcp import McpPeer, mcp_peer
from integration._support.mcp_profile_matrix import (
    ProfileRig,
    bearer_profile,
    call_credential,
    created_server,
    granted_key,
    mcp_call,
    new_name,
    oauth_profile,
    profile_rig,
    profile_view,
    rest_call,
    team_key,
)
from integration._support.mcp_profile_writers import WRITERS, WriterKind, write
from integration._support.oauth_server import AuthorizationServer, oauth_server
from integration._support.wire import Reply, wire_server
from pydantic import JsonValue


@dataclass(frozen=True, slots=True)
class Upstreams:
    peer: McpPeer
    issuer: AuthorizationServer
    failing_token_url: str


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ProfileRig]:
    with profile_rig(tmp_path_factory.mktemp("matrix-secrecy"), log_level="DEBUG") as value:
        yield value


@pytest.fixture(scope="module")
def upstreams(rig: ProfileRig) -> Iterator[Upstreams]:
    with (
        mcp_peer() as peer,
        oauth_server(mint=lambda grant: rig.ledger.seed("minted-" + grant)) as issuer,
        wire_server(lambda request: Reply(status=500, body=b"issuer unavailable")) as failing,
    ):
        yield Upstreams(peer, issuer, failing.url + "/token")


@contextmanager
def swept(rig: ProfileRig) -> Iterator[None]:
    """Fails when anything the gateway answered or logged inside the block carries a seeded secret."""
    answers_before: Final = len(rig.ledger.answers)
    log_before: Final = rig.process.log.stat().st_size
    yield
    answered: Final = tuple(
        (answer.splitlines()[0], rig.ledger.leaks_in(answer)) for answer in rig.ledger.answers[answers_before:]
    )
    assert [entry for entry in answered if entry[1]] == []
    with rig.process.log.open("rb") as log:
        log.seek(log_before)
        assert rig.ledger.leaks_in(log.read().decode(errors="replace")) == ()


def _profiles(rig: ProfileRig, upstreams: Upstreams) -> list[dict[str, JsonValue]]:
    return [bearer_profile(rig.ledger, "bots"), oauth_profile(rig.ledger, "ops", upstreams.issuer.issuer + "/token")]


def _submission(rig: ProfileRig, upstreams: Upstreams, name: str) -> None:
    response: Final = rig.request(
        "POST",
        "/v1/mcp/server/register",
        {
            "server_id": name,
            "server_name": name,
            "alias": name,
            "transport": "http",
            "url": upstreams.peer.url,
            "additional_auth": _profiles(rig, upstreams),
        },
        key=team_key(rig, new_name("xteam")),
    )
    assert response.status_code == 201, response.text


def _server_put(rig: ProfileRig, upstreams: Upstreams, name: str) -> None:
    created_server(rig, name, upstreams.peer, profiles=_profiles(rig, upstreams)[:1])
    edit: Final = rig.request(
        "PUT", "/v1/mcp/server", {"server_id": name, "additional_auth": _profiles(rig, upstreams)}
    )
    assert edit.status_code == 202, edit.text


def _server_put_omitting_secrets(rig: ProfileRig, upstreams: Upstreams, name: str) -> None:
    profiles: Final = _profiles(rig, upstreams)
    created_server(rig, name, upstreams.peer, profiles=profiles)
    views: Final = [profile_view(profile) for profile in profiles]
    assert rig.request("PUT", "/v1/mcp/server", {"server_id": name, "additional_auth": views}).status_code == 202


def _server_create(rig: ProfileRig, upstreams: Upstreams, name: str) -> None:
    created_server(rig, name, upstreams.peer, profiles=_profiles(rig, upstreams))


def _grant_write(kind: WriterKind) -> Callable[[ProfileRig, Upstreams, str], None]:
    def run(rig: ProfileRig, upstreams: Upstreams, name: str) -> None:
        server: Final = created_server(rig, name, upstreams.peer, profiles=_profiles(rig, upstreams))
        assert write(rig, kind, new_name("own"), (server,), {server: "ops"}).status == 200

    return run


WRITE_PATHS: Final[dict[str, Callable[[ProfileRig, Upstreams, str], None]]] = {
    "server-create": _server_create,
    "server-put": _server_put,
    "server-put-omitting-secrets": _server_put_omitting_secrets,
    "submission-create": _submission,
    **{writer: _grant_write(writer) for writer in WRITERS},
}


@pytest.mark.parametrize("path", WRITE_PATHS)
def test_a_write_answers_and_logs_without_any_seeded_secret(rig: ProfileRig, upstreams: Upstreams, path: str) -> None:
    with swept(rig):
        WRITE_PATHS[path](rig, upstreams, new_name("xs"))


def _refusal(
    profile: Callable[[str], Mapping[str, JsonValue]], **server: JsonValue
) -> Callable[[ProfileRig, str], int]:
    def run(rig: ProfileRig, secret: str) -> int:
        name: Final = new_name("xr")
        body: Final = {
            "server_id": name,
            "server_name": name,
            "alias": name,
            "transport": "http",
            "url": "http://127.0.0.1:9/mcp",
            "additional_auth": [dict(profile(secret))],
            **server,
        }
        return rig.request("POST", "/v1/mcp/server", body).status_code

    return run


REFUSALS: Final[dict[str, Callable[[ProfileRig, str], int]]] = {
    "unknown-auth-type": _refusal(lambda s: {"id": "bots", "auth_type": "nope", "authentication_token": s}),
    "extra-field": _refusal(
        lambda s: {"id": "bots", "auth_type": "bearer_token", "authentication_token": s, "colour": s}
    ),
    "secret-of-the-wrong-type": _refusal(
        lambda s: {"id": "bots", "auth_type": "bearer_token", "authentication_token": {"nested": s}}
    ),
    "reserved-id": _refusal(lambda s: {"id": "default", "auth_type": "bearer_token", "authentication_token": s}),
    "bad-id": _refusal(lambda s: {"id": "bad id " + s, "auth_type": "bearer_token", "authentication_token": s}),
    "oauth-without-token-url-fields": _refusal(
        lambda s: {"id": "ops", "auth_type": "oauth2", "oauth2_flow": "device_code", "client_secret": s}
    ),
    "oauth-missing-client-id": _refusal(
        lambda s: {"id": "ops", "auth_type": "oauth2", "oauth2_flow": "client_credentials", "client_secret": s}
    ),
    "stdio-host": _refusal(
        lambda s: {"id": "bots", "auth_type": "bearer_token", "authentication_token": s},
        transport="stdio",
        command="python3",
        args=["-m", "x"],
    ),
}


@pytest.mark.parametrize("refusal", REFUSALS)
def test_a_refused_profile_answers_and_logs_without_the_secret_it_carried(rig: ProfileRig, refusal: str) -> None:
    secret: Final = rig.ledger.seed("refused-" + refusal)
    with swept(rig):
        status = REFUSALS[refusal](rig, secret)
    assert status in (400, 422)


def _reads(rig: ProfileRig, upstreams: Upstreams) -> dict[str, Callable[[], int]]:
    server: Final = created_server(rig, new_name("xread"), upstreams.peer, profiles=_profiles(rig, upstreams))
    key: Final = granted_key(rig, server, "bots")
    label: Final = new_name("own")
    write(rig, "team-create", label, (server,), {server: "bots"})
    write(rig, "agent-create", label, (server,), {server: "ops"})
    _submission(rig, upstreams, new_name("xsub"))

    def get(path: str, **params: str) -> Callable[[], int]:
        return lambda: rig.request("GET", path, params=params or None).status_code

    return {
        "server": get(f"/v1/mcp/server/{server}"),
        "server-list": get("/v1/mcp/server"),
        "submissions": get("/v1/mcp/server/submissions"),
        "health": get("/v1/mcp/server/health", server_ids=server),
        "key-info": get("/key/info", key=key),
        "key-list": get("/key/list", return_full_object="true", size="50"),
        "team-list": get("/team/list"),
        "agent-list": get("/v1/agents"),
        "toolsets": get("/v1/mcp/toolset"),
    }


@pytest.mark.parametrize(
    "read",
    ("server", "server-list", "submissions", "health", "key-info", "key-list", "team-list", "agent-list", "toolsets"),
)
def test_every_read_that_can_show_a_server_or_a_grant_is_free_of_seeded_secrets(
    rig: ProfileRig, upstreams: Upstreams, read: str
) -> None:
    reads: Final = _reads(rig, upstreams)

    with swept(rig):
        status = reads[read]()

    assert status == 200


@pytest.mark.parametrize("profile", ("default", "bots", "ops"))
@pytest.mark.parametrize("entry", ("rest", "mcp"))
def test_serving_a_call_with_each_credential_leaks_none_of_them_into_answers_or_logs(
    rig: ProfileRig, upstreams: Upstreams, profile: str, entry: str
) -> None:
    server: Final = created_server(rig, new_name("xrun"), upstreams.peer, profiles=_profiles(rig, upstreams))
    key: Final = granted_key(rig, server, profile)

    with swept(rig):
        if entry == "rest":
            assert call_credential(rig, upstreams.peer, key, server) is not None
        else:
            assert mcp_call(rig, key, f"{server}-add").ok


@pytest.mark.parametrize("entry", ("rest", "mcp"))
def test_a_failed_token_fetch_leaks_neither_the_client_secret_nor_the_issuer_answer(
    rig: ProfileRig, upstreams: Upstreams, entry: str
) -> None:
    profiles: Final = [{**oauth_profile(rig.ledger, "ops", upstreams.failing_token_url), "client_id": "x1-client"}]
    server: Final = created_server(rig, new_name("xfail"), upstreams.peer, profiles=profiles)
    key: Final = granted_key(rig, server, "ops")

    with swept(rig):
        if entry == "rest":
            refused = rest_call(rig, key, server)
            assert "issuer unavailable" not in refused.text
        else:
            outcome = mcp_call(rig, key, f"{server}-add")
            assert "issuer unavailable" not in outcome.raw


def test_no_table_in_postgres_holds_a_seeded_secret_in_plaintext(rig: ProfileRig, upstreams: Upstreams) -> None:
    server: Final = created_server(
        rig,
        new_name("xrest"),
        upstreams.peer,
        profiles=_profiles(rig, upstreams),
        default_secret=rig.ledger.seed("default"),
    )
    granted_key(rig, server, "bots")
    write(rig, "team-create", new_name("own"), (server,), {server: "ops"})
    _submission(rig, upstreams, new_name("xsub"))
    database: Final = rig.database_url or rig.gateway.database_url
    assert database is not None

    with psycopg.connect(database) as connection:
        tables: Final = [
            row[0]
            for row in connection.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()
        ]
        patterns: Final = [f"%{secret}%" for secret in rig.ledger.secrets]
        holders: Final = [
            table
            for table in tables
            if connection.execute(
                f'SELECT 1 FROM "{table}" t WHERE t::text LIKE ANY (%s) LIMIT 1', (patterns,)
            ).fetchone()
        ]

    assert holders == []
