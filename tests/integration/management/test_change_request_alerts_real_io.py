import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import SimpleQueue
from typing import Final

import httpx
import pytest
from fastapi import FastAPI
from pydantic import TypeAdapter
from starlette.types import Message, Receive, Scope, Send

from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests.routes import router
from litellm.types.integrations.slack_alerting import DEFAULT_ALERT_TYPES, AlertType
from tests.integration._support.database import read_rows
from tests.integration._support.ports import allocate_port
from tests.integration.management._change_request_routed_world import new_agent, routed_world

CHANGE_REQUEST_ALERTS: Final = (AlertType.change_request_proposed, AlertType.change_request_decided)
_ALERT: Final = TypeAdapter(dict[str, str])


class _Receiver(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", allocate_port()), _Handler)
        self.bodies: Final = SimpleQueue[str]()


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length: Final = int(self.headers["Content-Length"])
        assert isinstance(self.server, _Receiver)
        self.server.bodies.put(self.rfile.read(length).decode())
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return None


@contextmanager
def _receiver() -> Generator[_Receiver]:
    server: Final = _Receiver()
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _slack(webhook_url: str | None, alert_types: Sequence[AlertType]) -> SlackAlerting:
    return SlackAlerting(
        alerting=["slack"], alert_types=list(alert_types), default_webhook_url=webhook_url, batch_size=1
    )


async def _propose_and_decide(
    monkeypatch: pytest.MonkeyPatch, slack: SlackAlerting, secret: str, *, deploy: bool = True
) -> tuple[httpx.Response, httpx.Response, Sequence[Mapping[str, object]]]:
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "slack_alerting_instance", slack)
    agent: Final = new_agent("cr-alert-routed")
    change: Final = {**agent, "litellm_params": {"model": "a2a/upstream", "api_key": secret}}
    async with routed_world(monkeypatch) as world:
        team: Final = await world.team([{"user_id": "ana", "role": "user"}])
        ana: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        root: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
        async with world.signed_in(ana) as as_ana, world.signed_in(root) as as_root:
            proposed: Final = await as_ana.post(
                "/v1/change_requests", json={"resource_type": "agent", "change": change}
            )
            path: Final = f"/v1/change_requests/{proposed.json()['id']}/decide"
            body: Final = {"deploy": deploy, "note": "private decision note"}
            decided: Final = await as_root.post(path, json=body)
            retry: Final = await as_root.post(path, json=body)
            assert retry.status_code == 409
        written: Final = read_rows(
            'SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (agent["agent_name"],)
        )
    return proposed, decided, written


@pytest.mark.asyncio
@pytest.mark.parametrize("deploy", [True, False], ids=("deploy", "reject"))
async def test_the_routes_send_their_alerts_through_the_gateways_slack_alerting(
    monkeypatch: pytest.MonkeyPatch,
    deploy: bool,
) -> None:
    secret: Final = "fake-credential"
    with _receiver() as receiver:
        slack: Final = _slack(f"http://127.0.0.1:{receiver.server_port}/hook", CHANGE_REQUEST_ALERTS)
        proposed, decided, written = await _propose_and_decide(monkeypatch, slack, secret, deploy=deploy)
        await slack.flush_queue()
    assert (proposed.status_code, decided.status_code, len(written)) == (200, 200, int(deploy))
    bodies: Final = tuple(receiver.bodies.get_nowait() for _ in range(receiver.bodies.qsize()))
    texts: Final = tuple(_ALERT.validate_json(body)["text"] for body in bodies)
    assert len(texts) == 2
    assert all(proposed.json()["id"] in text for text in texts)
    proposal_header: Final = "Alert type: `change_request_proposed`\nLevel: `Medium`\n"
    decision_header: Final = "Alert type: `change_request_decided`\nLevel: `Medium`\n"
    assert sum(text.startswith(proposal_header) and "was proposed by ana" in text for text in texts) == 1
    status: Final = "deployed" if deploy else "rejected"
    assert sum(text.startswith(decision_header) and f"was {status} by root" in text for text in texts) == 1
    target: Final = f"to agent {proposed.json()['resource_id']} from team {proposed.json()['team_id']}"
    assert all(target in text for text in texts)
    private: Final = (secret, "private decision note", "cr-alert-routed", "a2a/upstream")
    for body in bodies:
        assert all(value not in body for value in private)


@pytest.mark.asyncio
async def test_each_configured_webhook_receives_both_change_request_events(monkeypatch: pytest.MonkeyPatch) -> None:
    with _receiver() as first, _receiver() as second:
        urls: Final = [f"http://127.0.0.1:{server.server_port}/hook" for server in (first, second)]
        slack: Final = SlackAlerting(
            alerting=["slack"],
            alert_types=list(CHANGE_REQUEST_ALERTS),
            alert_to_webhook_url={kind: urls for kind in CHANGE_REQUEST_ALERTS},
            batch_size=1,
        )
        proposed, decided, _ = await _propose_and_decide(monkeypatch, slack, "fake-credential")
        await slack.flush_queue()
    assert proposed.status_code == decided.status_code == 200
    for server in (first, second):
        assert server.bodies.qsize() == 2
        texts: Final = tuple(_ALERT.validate_json(server.bodies.get_nowait())["text"] for _ in range(2))
        assert all(proposed.json()["id"] in text for text in texts)
        assert sum("was proposed by ana" in text for text in texts) == 1
        assert sum("was deployed by root" in text for text in texts) == 1


@pytest.mark.asyncio
async def test_change_request_alerts_are_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    with _receiver() as receiver:
        slack: Final = _slack(f"http://127.0.0.1:{receiver.server_port}/hook", DEFAULT_ALERT_TYPES)
        proposed, decided, written = await _propose_and_decide(monkeypatch, slack, "fake-credential")
        await slack.flush_queue()
    assert (proposed.status_code, decided.status_code, len(written)) == (200, 200, 1)
    assert receiver.bodies.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [True, False], ids=("missing", "refused"))
async def test_an_alerting_failure_does_not_fail_the_routes(monkeypatch: pytest.MonkeyPatch, missing: bool) -> None:
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("ALERTING_WEBHOOK_URL", raising=False)
    webhook: Final = None if missing else f"http://127.0.0.1:{allocate_port()}/hook"
    slack: Final = _slack(webhook, CHANGE_REQUEST_ALERTS)
    proposed, decided, written = await _propose_and_decide(monkeypatch, slack, "fake-credential")
    assert (proposed.status_code, decided.status_code, len(written)) == (200, 200, 1)
    assert (decided.json()["status"], decided.json()["decided_by"]) == ("deployed", "root")


@pytest.mark.asyncio
async def test_the_response_reaches_the_client_before_the_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    with _receiver() as receiver:
        slack: Final = _slack(f"http://127.0.0.1:{receiver.server_port}/hook", CHANGE_REQUEST_ALERTS)
        monkeypatch.setattr(proxy_server.proxy_logging_obj, "slack_alerting_instance", slack)
        async with routed_world(monkeypatch) as world:
            team: Final = await world.team([{"user_id": "ana", "role": "user"}])
            app: Final = FastAPI()
            app.include_router(router)
            assert callable(user_api_key_auth)
            app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
                user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER
            )

            async def observe(scope: Scope, receive: Receive, send: Send) -> None:
                async def on_send(message: Message) -> None:
                    await send(message)
                    if message["type"] == "http.response.body" and not message.get("more_body"):
                        assert receiver.bodies.empty()

                await app(scope, receive, on_send)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=observe), base_url="http://gateway.example"
            ) as client:
                response: Final = await client.post(
                    "/v1/change_requests", json={"resource_type": "agent", "change": new_agent()}
                )
            assert response.status_code == 200, response.text
            assert response.json()["id"] in receiver.bodies.get_nowait()


@pytest.mark.asyncio
async def test_slack_digest_includes_each_proposal_and_its_own_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    with _receiver() as receiver:
        slack: Final = SlackAlerting(
            alerting=["slack"],
            alert_types=list(CHANGE_REQUEST_ALERTS),
            default_webhook_url=f"http://127.0.0.1:{receiver.server_port}/hook",
            alert_type_config={kind.value: {"digest": True, "digest_interval": 0} for kind in CHANGE_REQUEST_ALERTS},
        )
        slack.periodic_started = True  # mutable-ok: suppress the background timer so only the test flushes the digest
        first, deployed, _ = await _propose_and_decide(monkeypatch, slack, "fake-credential")
        second, rejected, _ = await _propose_and_decide(monkeypatch, slack, "fake-credential", deploy=False)
        await slack._flush_digest_buckets()  # pyright: ignore[reportPrivateUsage]  # advance the digest without waiting for the periodic worker
        await slack.flush_queue()
        texts: Final = tuple(
            _ALERT.validate_json(receiver.bodies.get_nowait())["text"] for _ in range(receiver.bodies.qsize())
        )
    assert len(texts) == 4
    for proposal, decision in ((first, deployed), (second, rejected)):
        assert proposal.status_code == decision.status_code == 200
        for status in ("proposed", decision.json()["status"]):
            assert sum(proposal.json()["id"] in text and f"was {status} by" in text for text in texts) == 1
