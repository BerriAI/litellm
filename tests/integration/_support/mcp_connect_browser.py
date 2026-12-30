import asyncio
import json
import os
import secrets
import sys
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from traceback import extract_tb
from typing import Final, TextIO
from urllib.parse import parse_qs, urlsplit

import httpx
from integration._support.client import JSON_OBJECT, Gateway, JsonValue, gateway_from_environment, string_value
from integration._support.mcp_connect import (
    Desktop,
    Member,
    ProtectedServer,
    call_add,
    create_member,
    desktop,
    invoke_add,
    protected_server,
)
from integration._support.wire import Request


@dataclass(slots=True)
class Attempt:
    desktop: Desktop
    callbacks: list[Request] = field(default_factory=list, repr=False)
    session: str | None = field(default=None, repr=False)

    def observe(self) -> list[dict[str, list[str]]]:
        self.callbacks.extend(self.desktop.listener.drain())
        for request in self.callbacks:
            assert request.method == "GET"
            assert urlsplit(request.target).path == urlsplit(self.desktop.authorization.redirect_uri).path
        return [parse_qs(urlsplit(request.target).query, keep_blank_values=True) for request in self.callbacks]


@dataclass(slots=True)
class BrowserConnect:
    gateway: Gateway
    cleanups: ExitStack
    member: Member
    servers: tuple[ProtectedServer, ...]
    aggregate: bool = False
    attempts: list[Attempt] = field(default_factory=list)
    vendors: list[Counter[tuple[str, str]]] = field(default_factory=list)
    exchange_attempts: int = 0
    exchanges: int = 0

    def __post_init__(self) -> None:
        if not self.vendors:
            self.vendors = [Counter() for _ in self.servers]

    @property
    def base(self) -> str:
        return str(self.gateway.client.base_url).rstrip("/")

    def start(self) -> dict[str, JsonValue]:
        alias: Final = None if self.aggregate else self.servers[0].alias
        resource: Final = f"{self.base}/mcp" if self.aggregate else f"{self.base}/mcp/{self.servers[0].alias}"
        client: Final = self.cleanups.enter_context(desktop(self.base, alias=alias))
        fresh_state: Final = all(
            client.authorization.state != item.desktop.authorization.state for item in self.attempts
        )
        self.attempts.append(Attempt(client))
        return {
            "authorizationUrl": str(client.authorization.url(client.authorize_url, resource=resource)),
            "callbackOrigin": client.listener.url,
            "freshState": fresh_state,
        }

    def _observe_server(self, index: int) -> tuple[bool, list[JsonValue]]:
        server: Final = self.servers[index]
        issuer: Final = server.issuer
        self.vendors[index].update((item.method, urlsplit(item.target).path) for item in issuer.drain())
        credentials: Final = self.gateway.rows(
            'SELECT 1 FROM "LiteLLM_MCPUserCredentials" WHERE user_id = %s AND server_id = %s',
            (self.member.identity, server.identity),
        )
        with issuer.lock:
            expected_client_id: Final = (
                server.consent.client_id
                if server.consent.client_id is not None
                else next(iter(issuer.clients))
                if len(issuer.clients) == 1
                else None
            )
            expected_grant: Final = {
                "client_id": expected_client_id,
                "subject": self.member.identity,
                "scope": "tools.call",
                "grant": "authorization_code",
            }
            live_grants: Final = [grant for token, grant in issuer.access_tokens.items() if token not in issuer.revoked]
            grant_ready: Final = (
                expected_client_id is not None and len(credentials) == 1 and live_grants == [expected_grant]
            )
            grant_auth: Final[list[JsonValue]] = [*issuer.auth_methods]
        return grant_ready, grant_auth

    def _observe_callbacks(self) -> list[JsonValue]:
        callbacks: Final[list[JsonValue]] = []
        for attempt in self.attempts:
            for query in attempt.observe():
                has_code = set(query) == {"state", "code"} and len(query["code"]) == 1 and bool(query["code"][0])
                denied = set(query) == {"state", "error"} and query["error"] == ["access_denied"]
                callbacks.append(
                    {
                        "outcome": "code" if has_code else "access_denied" if denied else "unexpected",
                        "stateMatches": query.get("state") == [attempt.desktop.authorization.state],
                    }
                )
        return callbacks

    def observe(self) -> dict[str, JsonValue]:
        observed: Final = [self._observe_server(index) for index in range(len(self.servers))]
        callbacks: Final = self._observe_callbacks()
        if not self.aggregate:
            grant_ready, grant_auth = observed[0]
            vendor: Final = self.vendors[0]
            return {
                "grantReady": grant_ready,
                "grantAuthMethods": grant_auth,
                "vendorRegistrations": vendor["POST", "/register"],
                "vendorAuthorizations": vendor["GET", "/authorize"],
                "vendorApprovals": vendor["POST", "/authorize"],
                "vendorExchanges": vendor["POST", "/token"],
                "clientRegistrations": len(self.attempts),
                "callbacks": callbacks,
                "sessionExchangeAttempts": self.exchange_attempts,
                "sessionExchanges": self.exchanges,
                "executions": self.servers[0].executions.qsize(),
            }
        return {
            "grantsReady": [item[0] for item in observed],
            "vendorRegistrations": [vendor["POST", "/register"] for vendor in self.vendors],
            "vendorAuthorizations": [vendor["GET", "/authorize"] for vendor in self.vendors],
            "vendorApprovals": [vendor["POST", "/authorize"] for vendor in self.vendors],
            "vendorExchanges": [vendor["POST", "/token"] for vendor in self.vendors],
            "clientRegistrations": len(self.attempts),
            "callbacks": callbacks,
            "sessionExchangeAttempts": self.exchange_attempts,
            "sessionExchanges": self.exchanges,
            "executions": [server.executions.qsize() for server in self.servers],
        }

    def exchange(self, *, reject: bool) -> dict[str, JsonValue]:
        attempt: Final = self.attempts[-1]
        attempt.observe()
        (callback,) = attempt.callbacks
        client: Final = attempt.desktop
        auth: Final = client.authorization
        verifier: Final = secrets.token_urlsafe(48) if reject else auth.verifier
        assert attempt.session is None
        self.exchange_attempts += 1
        with httpx.Client(trust_env=False) as http:
            response: Final = auth.redeem(
                http, client.token_url, client.listener.url + callback.target, verifier=verifier
            )
        body: Final = JSON_OBJECT.validate_json(response.content)
        if response.status_code == 200:
            session: Final = string_value(body["access_token"])
            assert all(not server.issuer.is_live(session) for server in self.servers)
            attempt.session = session
            self.exchanges += 1
        return {
            "status": response.status_code,
            "error": "invalid_grant" if body.get("error") == "invalid_grant" else None,
            "hasSession": attempt.session is not None,
            "hasTokenFields": "access_token" in body or "refresh_token" in body,
        }

    def _session_with_ordinal(self) -> tuple[str, int]:
        session: Final = self.attempts[-1].session
        assert session is not None
        ordinal: Final = next(
            index for index, attempt in enumerate(self.attempts, start=1) if attempt.session == session
        )
        return session, ordinal

    def call(self) -> dict[str, JsonValue]:
        session, ordinal = self._session_with_ordinal()
        return {"result": asyncio.run(call_add(self.base, session, self.servers[0].tool)), "sessionOrdinal": ordinal}

    def call_server(self, index: int) -> dict[str, JsonValue]:
        session, ordinal = self._session_with_ordinal()
        outcome: Final = asyncio.run(invoke_add(self.base, session, self.servers[index].tool))
        tools: Final[list[JsonValue]] = [*outcome.tools]
        return {
            "tools": tools,
            "isError": outcome.is_error,
            "result": outcome.text,
            "sessionOrdinal": ordinal,
        }


def send(pipe: TextIO, message: Mapping[str, JsonValue]) -> None:
    pipe.write(json.dumps(dict(message)) + "\n")
    pipe.flush()


def failure_chain(error: BaseException) -> list[JsonValue]:
    frames: Final[list[JsonValue]] = [
        f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}" for frame in extract_tb(error.__traceback__)
    ]
    failure: Final[JsonValue] = {"type": type(error).__name__, "frames": frames}
    if error.__context__ is None:
        return [failure]
    return [failure, *failure_chain(error.__context__)]


def run(pipe: TextIO, *, aggregate: bool) -> None:
    environment: Final = {
        **os.environ,
        "INTEGRATION_PROXY_URL": os.environ["E2E_UI_BASE_URL"],
        "INTEGRATION_MASTER_KEY": os.environ["LITELLM_MASTER_KEY"],
    }
    with gateway_from_environment(environment=environment) as gateway, gateway.scenario() as scenario:
        member: Final = create_member(scenario)
        servers: Final = (
            (protected_server(scenario, member.identity), protected_server(scenario, member.identity))
            if aggregate
            else (protected_server(scenario, member.identity),)
        )
        team: Final = scenario.team(object_permission={"mcp_servers": [server.identity for server in servers]})
        gateway.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": member.identity}})
        connect: Final = BrowserConnect(gateway, scenario.cleanups, member, servers, aggregate=aggregate)
        if aggregate:
            ready_servers: Final[list[JsonValue]] = [
                {"alias": server.alias, "id": server.identity, "issuer": server.issuer.issuer} for server in servers
            ]
            send(pipe, {"email": member.email, "password": member.password, "servers": ready_servers})
        else:
            send(
                pipe,
                {
                    "email": member.email,
                    "password": member.password,
                    "server": servers[0].alias,
                    "issuer": servers[0].issuer.issuer,
                },
            )
        for command in sys.stdin:
            match command.rstrip("\n"):
                case "start":
                    send(pipe, connect.start())
                case "observe":
                    send(pipe, connect.observe())
                case "exchange":
                    send(pipe, connect.exchange(reject=False))
                case "reject":
                    send(pipe, connect.exchange(reject=True))
                case "call":
                    send(pipe, connect.call())
                case "call:0":
                    send(pipe, connect.call_server(0))
                case "call:1":
                    send(pipe, connect.call_server(1))
                case "stop":
                    break
                case _:
                    raise ValueError("Unknown Connect helper command")
    send(pipe, {"stopped": True})


def main() -> int:
    mode: Final = sys.argv[1] if len(sys.argv) > 1 else "scoped"
    if mode not in ("scoped", "aggregate"):
        raise ValueError("Unknown Connect helper mode")
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as pipe, redirect_stdout(sys.stderr):
        try:
            run(pipe, aggregate=mode == "aggregate")
        except Exception as error:
            failures: Final = failure_chain(error)
            send(pipe, {"failure": failures})
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
