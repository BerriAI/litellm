"""A real proxy fleet, its people, and its agents for the change-request contract suite.

``Fleet`` boots proxies that share one migrated Postgres and one Redis and differ only in configuration.
``World`` seeds one team, one versioned agent, and the people around it. ``effect`` names what a request
changed by comparing every stored agent, revision, team, permission, and access group before and after it."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import httpx
import psycopg
import yaml
from psycopg import sql
from pydantic import JsonValue, TypeAdapter
from redis import Redis

from tests.integration._support.client import JSON_OBJECT, Gateway, eventually, object_value, string_value
from tests.integration._support.database_relay import StatementFault, StatementFaultRelay, statement_fault_relay
from tests.integration._support.process import MIGRATE_DEPLOY, owned_proxy, private_state
from tests.integration._support.wire import Reply, Request, Wire, wire_server

ROOT: Final = "/v1/change_requests"
REDACTED: Final = "REDACTED_BY_LITELM"
SALT: Final = "change-request-contract"
CONFIGURED_AGENT: Final = "configuration-only"
Site: TypeAlias = Literal["on", "deny", "strict", "off", "absent", "unreadable", "keyless"]
Row: TypeAlias = Mapping[str, JsonValue]
_ROW: Final = TypeAdapter(dict[str, JsonValue])

TRUSTED_TENANT: Final = "7c0f1ab2-54c7-4bb0-9a52-1b5c1f0a9c11"
_JWT: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        "enable_jwt_auth": True,
        "litellm_jwtauth": {
            "issuers": [{"issuer": f"https://login.microsoftonline.com/{TRUSTED_TENANT}/v2.0", "audience": "contract"}]
        },
    }
)
_FLAGS: Final[Mapping[Site, Mapping[str, JsonValue]]] = MappingProxyType(
    {
        "on": {"enable_change_requests": True},
        "deny": {"enable_change_requests": True, "agent_access_default_deny": True},
        "strict": {"enable_change_requests": True},
        "off": {"enable_change_requests": False},
        "absent": {},
        "unreadable": {"enable_change_requests": "unreadable"},
        "keyless": {"enable_change_requests": True},
    }
)
_SALTS: Final[Mapping[Site, str]] = MappingProxyType({"keyless": ""})
_TABLES: Final = MappingProxyType(
    {
        "agents": ("LiteLLM_AgentsTable", "agent_id", ("spend", "updated_at")),
        "revisions": ("LiteLLM_AgentRevision", "id", ()),
        "teams": ("LiteLLM_TeamTable", "team_id", ("spend", "updated_at")),
        "permissions": ("LiteLLM_ObjectPermissionTable", "object_permission_id", ()),
        "groups": ("LiteLLM_AccessGroupTable", "access_group_id", ()),
    }
)


def _peer(request: Request) -> Reply:
    if request.method == "GET":
        return Reply(body=json.dumps(card("peer", "peer", f"http://{request.headers['host']}/")).encode())
    return Reply(
        body=json.dumps(
            {
                "jsonrpc": "2.0",
                "id": JSON_OBJECT.validate_json(request.body)["id"],
                "result": {
                    "kind": "message",
                    "role": "agent",
                    "messageId": "m",
                    "parts": [{"kind": "text", "text": "pong"}],
                },
            }
        ).encode()
    )


def card(name: str, description: str, url: str = "https://example.org/agent") -> dict[str, JsonValue]:
    return {
        "name": name,
        "description": description,
        "url": url,
        "version": "1.0",
        "protocolVersion": "0.3",
        "capabilities": {},
        "skills": [],
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
    }


@dataclass
class Receiver:
    failing: bool = False

    def respond(self, _: Request) -> Reply:
        return Reply(status=503 if self.failing else 200)


@dataclass
class Fleet:
    shared: Gateway
    directory: Path
    database: str
    cache: Mapping[str, str]
    relay: StatementFaultRelay
    relayed: str
    peer: Wire
    alerts: Wire
    receiver: Receiver
    cleanups: ExitStack
    running: dict[Site, Gateway] = field(default_factory=dict)

    def at(self, site: Site) -> Gateway:
        if site not in self.running:
            self.running[site] = self.cleanups.enter_context(self._boot(site))
        return self.running[site]

    def _boot(self, site: Site):
        directory: Final = self.directory / site
        directory.mkdir()
        source: Final = JSON_OBJECT.validate_python(
            yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        )
        config: Final = directory / "config.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    **source,
                    "agents": [
                        {
                            "agent_name": CONFIGURED_AGENT,
                            "agent_card_params": card(CONFIGURED_AGENT, "file", self.peer.url + "/"),
                        }
                    ],
                    "general_settings": {
                        **object_value(source["general_settings"]),
                        "alerting": ["webhook"],
                        **_JWT,
                        **_FLAGS[site],
                    },
                    "litellm_settings": {
                        **object_value(source["litellm_settings"]),
                        **({} if site == "strict" else {"user_url_allowed_hosts": ["127.0.0.1"]}),
                    },
                }
            )
        )
        return owned_proxy(
            self.shared,
            directory,
            {
                **self.cache,
                "DATABASE_URL": self.relayed if site == "on" else self.database,
                "LITELLM_SALT_KEY": _SALTS.get(site, SALT),
                "WEBHOOK_URL": self.alerts.url,
            },
            config=config,
            remove_environment=("DATABASE_URL_READ_REPLICA", "DIRECT_URL"),
            database_setup=MIGRATE_DEPLOY,
        )


@contextmanager
def fleet(shared: Gateway, directory: Path) -> Iterator[Fleet]:
    receiver: Final = Receiver()
    with (
        private_state(directory, os.environ) as state,
        statement_fault_relay(state.database_url) as (relay, relayed),
        wire_server(_peer) as peer,
        wire_server(receiver.respond) as alerts,
        ExitStack() as cleanups,
    ):
        cache: Final = {name: state.environment[name] for name in ("REDIS_HOST", "REDIS_PORT")}
        booted: Final = Fleet(
            shared, directory, state.database_url, cache, relay, relayed, peer, alerts, receiver, cleanups
        )
        booted.at("on")
        booted.at("strict")  # admin saves go here, also while a test holds a request that will not wait for a boot
        yield booted


@dataclass(frozen=True)
class State:
    tables: Mapping[str, Mapping[str, Row]]

    def __getitem__(self, table: str) -> Mapping[str, Row]:
        return self.tables[table]


@dataclass(frozen=True)
class Delta:
    added: tuple[Row, ...]
    removed: tuple[Row, ...]
    changed: tuple[tuple[Row, Row], ...]

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self.added), len(self.removed), len(self.changed)


def delta(before: State, after: State, table: str) -> Delta:
    old, new = before[table], after[table]
    return Delta(
        tuple(new[key] for key in new.keys() - old.keys()),
        tuple(old[key] for key in old.keys() - new.keys()),
        tuple((old[key], new[key]) for key in old.keys() & new.keys() if old[key] != new[key]),
    )


def differing(old: Row, new: Row) -> frozenset[str]:
    return frozenset(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))


@dataclass(frozen=True)
class Person:
    user_id: str
    key: str = field(repr=False)


@dataclass
class World:
    fleet: Fleet
    scenario_key: str
    marker: str
    team: str
    other_team: str
    agent: str
    name: str
    people: dict[str, Person]
    db: psycopg.Connection[tuple[object, ...]]
    sent: list[httpx.Response] = field(default_factory=list)

    def send(
        self,
        actor: str | None,
        method: str,
        path: str,
        body: Mapping[str, JsonValue] | None = None,
        site: Site = "on",
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        response: Final = self.fleet.at(site).request(
            method, path, body, key=self.people[actor].key if actor else None, params=params, headers=headers
        )
        self.sent.append(response)
        return response

    def raw(self, actor: str, path: str, content: bytes, content_type: str, site: Site = "on") -> httpx.Response:
        response: Final = self.fleet.at(site).client.post(
            path,
            content=content,
            headers={"Authorization": f"Bearer {self.people[actor].key}", "Content-Type": content_type},
        )
        self.sent.append(response)
        return response

    def admin(
        self, method: str, path: str, body: Mapping[str, JsonValue] | None = None, site: Site = "strict"
    ) -> dict[str, JsonValue]:
        response: Final = self.fleet.at(site).request(method, path, body)
        assert response.status_code == 200, f"{method} {path}: {response.status_code} {response.text}"
        return JSON_OBJECT.validate_json(response.content)

    def execute(self, query: str, *args: object) -> int:
        return self.db.execute(query, args).rowcount

    def row(self, query: str, *args: object) -> Row:
        found: Final = self.db.execute(f"SELECT to_jsonb(t) FROM ({query}) AS t", args).fetchall()
        assert len(found) == 1, (query, args, found)
        return _ROW.validate_python(found[0][0])

    def live(self) -> Row:
        return self.row('SELECT * FROM "LiteLLM_AgentsTable" WHERE agent_id=%s', self.agent)

    def state(self) -> State:
        return State(
            {
                name: {
                    str(key): {
                        column: item for column, item in _ROW.validate_python(value).items() if column not in hidden
                    }
                    for key, value in self.db.execute(
                        sql.SQL("SELECT {}, to_jsonb(t) FROM {} AS t").format(
                            sql.Identifier(key_column), sql.Identifier(table)
                        )
                    ).fetchall()
                }
                for name, (table, key_column, hidden) in _TABLES.items()
            }
        )

    def config(self, revision: Row) -> Row:
        from litellm.proxy.agent_endpoints.agent_snapshot import canonical_json_bytes, unseal

        stored: Final = unseal(string_value(revision["config"]), signing_key=SALT)
        return _ROW.validate_json(canonical_json_bytes(stored))

    def propose(
        self,
        author: str,
        change: Mapping[str, JsonValue],
        *,
        made_from: int | None = 3,
        agent: str | None = None,
        site: Site = "on",
    ) -> dict[str, JsonValue]:
        target: Final[dict[str, JsonValue]] = (
            {} if made_from is None else {"resource_id": agent or self.agent, "made_from": made_from}
        )
        response: Final = self.send(
            author,
            "POST",
            ROOT,
            {"resource_type": "agent", "team_id": self.team, "change": dict(change), **target},
            site,
        )
        assert response.status_code == 201, f"{response.status_code} {response.text}"
        return JSON_OBJECT.validate_json(response.content)

    @contextmanager
    def failing_write(self, table: str, operation: str, *, at_commit: bool = False) -> Iterator[None]:
        kind, timing = ("CONSTRAINT TRIGGER", "AFTER") if at_commit else ("TRIGGER", "BEFORE")
        deferred: Final = "DEFERRABLE INITIALLY DEFERRED" if at_commit else ""
        self.db.execute(
            "CREATE OR REPLACE FUNCTION contract_fault() RETURNS trigger LANGUAGE plpgsql AS "
            "$$ BEGIN RAISE EXCEPTION 'injected storage failure'; END $$"
        )
        self.db.execute(
            f'CREATE {kind} contract_fault {timing} {operation} ON "{table}" {deferred} '
            "FOR EACH ROW EXECUTE FUNCTION contract_fault()"
        )
        try:
            yield
        finally:
            self.db.execute(f'DROP TRIGGER contract_fault ON "{table}"')

    @contextmanager
    def rewritten_card(self) -> Iterator[None]:
        self.db.execute(
            "CREATE OR REPLACE FUNCTION contract_rewrite() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
            "IF NEW.agent_card_params <> OLD.agent_card_params THEN NEW.agent_card_params := "
            "jsonb_set(NEW.agent_card_params, '{description}', '\"rewritten\"'); END IF; RETURN NEW; END $$"
        )
        self.db.execute(
            'CREATE TRIGGER contract_rewrite BEFORE UPDATE ON "LiteLLM_AgentsTable" '
            "FOR EACH ROW EXECUTE FUNCTION contract_rewrite()"
        )
        try:
            yield
        finally:
            self.db.execute('DROP TRIGGER contract_rewrite ON "LiteLLM_AgentsTable"')

    @contextmanager
    def failing_statement(self, *steps: bytes) -> Iterator[None]:
        self.fleet.relay.arm(StatementFault(steps))
        try:
            yield
            self.fleet.relay.wait()
        finally:
            self.fleet.relay.arm()

    @contextmanager
    def locked(self, query: str, *args: object) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
        with psycopg.connect(self.fleet.database) as holder:
            holder.execute(query, args)
            yield holder

    @contextmanager
    def failing_cache_deletes(self) -> Iterator[None]:
        with Redis(host=self.fleet.cache["REDIS_HOST"], port=int(self.fleet.cache["REDIS_PORT"])) as cache:
            cache.execute_command("ACL", "SETUSER", "default", "-del", "-unlink")
            try:
                yield
            finally:
                cache.execute_command("ACL", "SETUSER", "default", "+del", "+unlink")

    @contextmanager
    def failing_alerts(self) -> Iterator[None]:
        self.fleet.alerts.drain()
        self.fleet.receiver.failing = True
        try:
            yield
            eventually(lambda: self.fleet.alerts.drain(), bool)
        finally:
            self.fleet.receiver.failing = False

    def in_background(self, pool: ThreadPoolExecutor, *call: object, **options: object) -> Future[httpx.Response]:
        return pool.submit(self.send, *call, **options)  # pyright: ignore[reportArgumentType]  # forwards send's own signature

    def wait_until_blocked(self) -> None:
        eventually(
            lambda: self.db.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() "
                "AND wait_event_type='Lock' AND cardinality(pg_blocking_pids(pid)) > 0"
            ).fetchone(),
            lambda row: row == (1,),
            seconds=3,
        )


def _permission(world_db: psycopg.Connection[tuple[object, ...]], agents: tuple[str, ...]) -> str:
    identity: Final = str(uuid.uuid4())
    world_db.execute(
        'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents) VALUES (%s, %s)',
        (identity, list(agents)),
    )
    return identity


@contextmanager
def world(booted: Fleet, *, owner_is_admin: bool = False) -> Iterator[World]:
    """One team that may use ``agent``, whose history is v1 to v3, and the six people of the contract."""
    gateway: Final = booted.at("on")
    marker: Final = "protected-" + uuid.uuid4().hex[:12]
    name: Final = "agent-" + uuid.uuid4().hex
    with psycopg.connect(booted.database, autocommit=True) as db:
        before: Final = {
            table: frozenset(
                row[0]
                for row in db.execute(
                    sql.SQL("SELECT {} FROM {}").format(sql.Identifier(key), sql.Identifier(table))
                ).fetchall()
            )
            for table, key, _ in _TABLES.values()
        }

        def user(role: str) -> str:
            return string_value(
                gateway.post(
                    "/user/new", {"user_id": f"person-{uuid.uuid4().hex}", "user_role": role, "auto_create_key": False}
                )["user_id"]
            )

        def key(**fields: JsonValue) -> str:
            return string_value(gateway.post("/key/generate", fields)["key"])

        def team(*members: str) -> str:
            identity: Final = string_value(
                gateway.post("/team/new", {"team_alias": "contract-" + uuid.uuid4().hex})["team_id"]
            )
            for member in members:
                gateway.post("/team/member_add", {"team_id": identity, "member": {"role": "user", "user_id": member}})
            return identity

        owner, peer, reviewer = (
            user("proxy_admin" if owner_is_admin else "internal_user"),
            user("internal_user"),
            user("proxy_admin"),
        )
        viewer, outsider = user("proxy_admin_viewer"), user("internal_user")
        home, away = team(owner, peer), team(outsider)
        people: Final = {
            "owner": Person(owner, key(user_id=owner, team_id=home)),
            "peer": Person(peer, key(user_id=peer, team_id=home)),
            "reviewer": Person(reviewer, key(user_id=reviewer)),
            "view_admin": Person(viewer, key(user_id=viewer)),
            "other": Person(outsider, key(user_id=outsider, team_id=away)),
        }
        first: Final = card(name, "first", booted.peer.url + "/")
        agent: Final = string_value(
            gateway.post(
                "/v1/agents",
                {
                    "agent_name": name,
                    "agent_card_params": first,
                    "litellm_params": {
                        "api_key": marker,
                        "cost_per_query": 0.25,
                        "extra_body": {"visible": 1, "password": marker},
                    },
                    "static_headers": {"X-Protected": marker},
                    "extra_headers": ["x-forwarded"],
                    "rpm_limit": 500,
                },
            )["agent_id"]
        )
        for description in ("second", "third"):
            saved = gateway.request(
                "PATCH", f"/v1/agents/{agent}", {"agent_card_params": {**first, "description": description}}
            )
            assert saved.status_code == 200, saved.text
        db.execute(
            'UPDATE "LiteLLM_TeamTable" SET object_permission_id=%s WHERE team_id=%s', (_permission(db, (agent,)), home)
        )
        built: Final = World(
            booted,
            gateway.key,
            marker,
            home,
            away,
            agent,
            name,
            {**people, "owner_admin": people["owner"]},
            db,
        )
        assert (built.live()["version"], object_value(built.live()["agent_card_params"])["description"]) == (3, "third")
        try:
            yield built
        finally:
            booted.relay.arm()
            booted.relay.release()
            for table, key_column, _ in (
                _TABLES[name] for name in ("revisions", "agents", "teams", "permissions", "groups")
            ):
                db.execute(
                    sql.SQL("DELETE FROM {} WHERE NOT ({} = ANY(%s))").format(
                        sql.Identifier(table), sql.Identifier(key_column)
                    ),
                    (list(before[table]),),
                )
