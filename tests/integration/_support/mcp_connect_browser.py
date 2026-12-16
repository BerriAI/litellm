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
    server: ProtectedServer
    attempts: list[Attempt] = field(default_factory=list)
    vendor: Counter[tuple[str, str]] = field(default_factory=Counter)
    exchange_attempts: int = 0
    exchanges: int = 0

    @property
    def base(self) -> str:
        return str(self.gateway.client.base_url).rstrip("/")

    def start(self) -> dict[str, JsonValue]:
        client: Final = self.cleanups.enter_context(desktop(self.base, alias=self.server.alias))
        fresh_state: Final = all(
            client.authorization.state != item.desktop.authorization.state for item in self.attempts
        )
        self.attempts.append(Attempt(client))
        return {
            "authorizationUrl": str(
                client.authorization.url(client.authorize_url, resource=f"{self.base}/mcp/{self.server.alias}")
            ),
            "callbackOrigin": client.listener.url,
            "freshState": fresh_state,
        }

    def observe(self) -> dict[str, JsonValue]:
        issuer: Final = self.server.issuer
        self.vendor.update((item.method, urlsplit(item.target).path) for item in issuer.drain())
        credentials: Final = self.gateway.rows(
            'SELECT 1 FROM "LiteLLM_MCPUserCredentials" WHERE user_id = %s AND server_id = %s',
            (self.member.identity, self.server.identity),
        )
        with issuer.lock:
            expected_grant: Final = {
                "client_id": self.server.consent.client_id,
                "subject": self.member.identity,
                "scope": "tools.call",
                "grant": "authorization_code",
            }
            live_grants: Final = [grant for token, grant in issuer.access_tokens.items() if token not in issuer.revoked]
            grant_ready: Final = len(credentials) == 1 and live_grants == [expected_grant]
            grant_auth: Final[list[JsonValue]] = [*issuer.auth_methods]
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
        return {
            "grantReady": grant_ready,
            "grantAuthMethods": grant_auth,
            "vendorRegistrations": self.vendor["POST", "/register"],
            "vendorAuthorizations": self.vendor["GET", "/authorize"],
            "vendorApprovals": self.vendor["POST", "/authorize"],
            "vendorExchanges": self.vendor["POST", "/token"],
            "clientRegistrations": len(self.attempts),
            "callbacks": callbacks,
            "sessionExchangeAttempts": self.exchange_attempts,
            "sessionExchanges": self.exchanges,
            "executions": self.server.executions.qsize(),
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
            assert not self.server.issuer.is_live(session)
            attempt.session = session
            self.exchanges += 1
        return {
            "status": response.status_code,
            "error": "invalid_grant" if body.get("error") == "invalid_grant" else None,
            "hasSession": attempt.session is not None,
            "hasTokenFields": "access_token" in body or "refresh_token" in body,
        }

    def call(self) -> dict[str, JsonValue]:
        session: Final = self.attempts[-1].session
        assert session is not None
        ordinal: Final = next(
            index for index, attempt in enumerate(self.attempts, start=1) if attempt.session == session
        )
        return {"result": asyncio.run(call_add(self.base, session, self.server.tool)), "sessionOrdinal": ordinal}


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


def run(pipe: TextIO) -> None:
    environment: Final = {
        **os.environ,
        "INTEGRATION_PROXY_URL": os.environ["E2E_UI_BASE_URL"],
        "INTEGRATION_MASTER_KEY": os.environ["LITELLM_MASTER_KEY"],
    }
    with gateway_from_environment(environment=environment) as gateway, gateway.scenario() as scenario:
        member: Final = create_member(scenario)
        server: Final = protected_server(scenario, member.identity)
        team: Final = scenario.team(object_permission={"mcp_servers": [server.identity]})
        gateway.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": member.identity}})
        connect: Final = BrowserConnect(gateway, scenario.cleanups, member, server)
        send(
            pipe,
            {
                "email": member.email,
                "password": member.password,
                "server": server.alias,
                "issuer": server.issuer.issuer,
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
                case "stop":
                    break
                case _:
                    raise ValueError("Unknown Connect helper command")
    send(pipe, {"stopped": True})


def main() -> int:
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as pipe, redirect_stdout(sys.stderr):
        try:
            run(pipe)
        except Exception as error:
            failures: Final = failure_chain(error)
            send(pipe, {"failure": failures})
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
