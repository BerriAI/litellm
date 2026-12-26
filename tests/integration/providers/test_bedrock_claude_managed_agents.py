import itertools
import json
import os
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from integration._support.forward_proxy import tunnelling_forward_proxy
from integration._support.process import owned_proxy
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

_HOST: Final = "bedrock.us-east-1.amazonaws.com"
_SESSIONS: Final = "/anthropic/v1/sessions"
_EVENTS: Final = _SESSIONS + "/sesn_private/events"
_RUNTIME: Final = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/assistant-abcdefghij"
_CREDENTIAL: Final = "research-bedrock"
_SECRET: Final = "synthetic-bedrock-secret"
_USER_HEADER: Final = "x-integration-user"


def _config(directory: Path, shared: bool) -> Path:
    template: Final = JSON_OBJECT.validate_python(
        yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    )
    settings: Final = {
        **object_value(template["general_settings"]),
        "user_header_mappings": [{"header_name": _USER_HEADER, "litellm_user_role": "internal_user"}],
        **(
            {"coordination_redis": {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"}} if shared else {}
        ),
    }
    credential: Final = {
        "credential_name": _CREDENTIAL,
        "credential_values": {
            "aws_access_key_id": "synthetic-access",
            "aws_secret_access_key": _SECRET,
            "aws_session_token": "synthetic-session-token",
        },
        "credential_info": {"custom_llm_provider": "bedrock"},
    }
    config: Final = directory / "managed.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **template,
                "litellm_settings": template["litellm_settings"] if shared else {"cache": False},
                "general_settings": settings,
                "credential_list": [credential],
                "guardrails": [
                    {
                        "guardrail_name": "reject-keyword",
                        "litellm_params": {
                            "guardrail": "litellm_content_filter",
                            "mode": "pre_call",
                            "blocked_words": [{"keyword": "forbiddenword", "action": "BLOCK"}],
                        },
                    }
                ],
            }
        )
    )
    return config


def _turn(message_id: str, context: str | None = None, stream: bool = False) -> dict[str, JsonValue]:
    return {
        "jsonrpc": "2.0",
        "id": "rpc",
        "method": "message/stream" if stream else "message/send",
        "params": {
            "message": {
                "messageId": message_id,
                "role": "user",
                "parts": [{"kind": "text", "text": "question " + message_id}],
                **({"contextId": context} if context is not None else {}),
            }
        },
    }


@pytest.fixture(scope="module", params=(True, False), ids=("redis", "local"))
def managed_gateway(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Iterator[tuple[Gateway, Wire, threading.Event]]:
    shared: Final = request.param is True  # pyright: ignore[reportAny]  # pytest marks fixture parameters as Any
    tmp_path: Final = tmp_path_factory.mktemp("managed")
    gates: Final = tuple(threading.Event() for _ in range(6))
    streams: Final = itertools.count()
    sends: Final = itertools.count()

    def bedrock(request: Request) -> Reply:
        if request.target == _SESSIONS and request.method == "POST":
            return Reply(body=b'{"id":"sesn_private"}')
        if request.target == _SESSIONS + "/sesn_private" and request.method == "GET":
            return Reply(body=b'{"status":"idle"}')
        if request.target == _EVENTS + "/stream" and request.method == "GET":
            turn: Final = next(streams)
            frames: Final = (
                f'data: {{"id":"input{turn}","type":"user.message"}}\n\n'
                f'data: {{"id":"reply{turn}","type":"agent.message",'
                f'"content":[{{"type":"text","text":"answer "}},{{"type":"text","text":"{turn}"}}]}}\n\n'
                f'data: {{"id":"idle{turn}","type":"session.status_idle","stop_reason":{{"type":"end_turn"}}}}\n\n'
            ).encode()
            return Reply(
                content_type="text/event-stream",
                chunks=(b": ping\n\n", frames[:11], frames[11:]),
                gate_after_first=gates[turn],
            )
        if request.target == _EVENTS and request.method == "POST":
            submitted: Final = next(sends)
            if submitted != 1:
                gates[submitted].set()
            return Reply(body=json.dumps({"data": [{"id": f"input{submitted}", "type": "user.message"}]}).encode())
        return Reply(400)

    cert, key = write_self_signed_cert(tmp_path, (_HOST,))
    with (
        wire_server(bedrock, tls=server_context(cert, key)) as peer,
        tunnelling_forward_proxy(int(peer.url.rsplit(":", 1)[1])) as tunnel,
        gateway_from_environment() as rig,
        owned_proxy(
            rig,
            tmp_path,
            {
                "HTTPS_PROXY": tunnel.url,
                "https_proxy": tunnel.url,
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
                "SSL_VERIFY": str(cert),
                "SSL_CERT_FILE": str(cert),
                "AIOHTTP_TRUST_ENV": "True",
                "AWS_EC2_METADATA_DISABLED": "true",
            },
            config=_config(tmp_path, shared),
            remove_environment=() if shared else ("REDIS_HOST", "REDIS_PORT", "REDIS_URL"),
            workers=2 if shared else 1,
        ) as proxy,
    ):
        yield proxy, peer, gates[1]


def _settings() -> dict[str, JsonValue]:
    return {
        "custom_llm_provider": "bedrock_claude_managed_agents",
        "agent_id": "agent_research",
        "environment_id": _RUNTIME,
        "aws_region_name": "us-east-1",
        "litellm_credential_name": _CREDENTIAL,
        "aws_project_id": "test-project",
    }


@pytest.mark.parametrize("replacement", ("PUT", "PATCH"))
def test_managed_agent_registration_and_edit(
    registered: tuple[Gateway, Wire, threading.Event, str, str], replacement: str
) -> None:
    proxy, peer, _, name, agent_id = registered
    options: Final = TypeAdapter(tuple[dict[str, JsonValue], ...]).validate_json(
        proxy.request("GET", "/public/agents/fields").content
    )
    provider: Final = _settings()["custom_llm_provider"]
    fields: Final = next(info for info in options if info["agent_type"] == provider)
    assert object_value(fields["litellm_params_template"]) == {"custom_llm_provider": provider}
    assert {string_value(object_value(field)["key"]) for field in list_value(fields["credential_fields"])} == (
        set(_settings()) - {"custom_llm_provider"}
    )
    assert any(info["agent_type"] == "bedrock_agentcore" for info in options)
    url: Final = f"/v1/agents/{agent_id}"
    listed: Final = TypeAdapter(tuple[dict[str, JsonValue], ...]).validate_json(
        proxy.request("GET", "/v1/agents").content
    )
    stored: Final = next(row for row in listed if row["agent_id"] == agent_id)
    params: Final = object_value(stored["litellm_params"])
    assert _SECRET not in json.dumps(stored)
    assert params["agent_id"] == "agent_research"
    assert params["require_trace_id_on_calls_to_agent"] is False
    assert params["litellm_credential_name"] == "REDACTED_BY_LITELM"
    edited: Final[dict[str, JsonValue]] = {
        "agent_name": name,
        "agent_card_params": {"url": "", "name": name, "capabilities": {"streaming": True}},
        "litellm_params": {
            **params,
            "aws_project_id": "edited",
            "cost_per_query": "0.10",
            "require_trace_id_on_calls_to_agent": True,
            "guardrails": ["reject-keyword"],
        },
    }
    saved: Final = proxy.request("PUT", url, edited)
    assert saved.status_code == 200, saved.text
    updated: Final = object_value(proxy.get(url)["litellm_params"])
    assert updated["aws_project_id"] == "edited" and updated["cost_per_query"] == 0.1
    patched: Final = proxy.request(
        "PATCH", url, {"litellm_params": {"aws_project_id": "patched", "cost_per_query": "0.20"}}
    )
    assert patched.status_code == 200, patched.text
    current: Final = object_value(proxy.get(url)["litellm_params"])
    assert current["aws_project_id"] == "patched" and current["agent_id"] == params["agent_id"]
    assert current["cost_per_query"] == 0.2 and current["guardrails"] == ["reject-keyword"]
    route: Final = f"/a2a/{name}"
    missing: Final = proxy.request("POST", route, _turn("first"))
    assert missing.status_code == 400 and "x-litellm-trace-id" in missing.text, missing.text
    blocked: Final = proxy.request(
        "POST", route, _turn("forbiddenword"), headers={"x-litellm-trace-id": uuid.uuid4().hex}
    )
    assert blocked.status_code >= 400 and "block" in blocked.text.lower(), blocked.text
    for method, path, invalid in (
        ("POST", "/v1/agents", {"litellm_credential_name": "REDACTED_BY_LITELM"}),
        ("POST", "/v1/agents", {"litellm_credential_name": "missing"}),
        ("POST", "/v1/agents", {"aws_region_name": "evil.example.org/"}),
        ("PUT", url, {"api_key": "inline-secret"}),
        ("PATCH", url, {"api_base": "https://evil.example.org"}),
        ("PATCH", url, {"model": "override"}),
        ("PATCH", url, {"litellm_credential_name": "missing"}),
        ("PATCH", url, {"aws_region_name": "us-west-2"}),
        ("PATCH", url, {"cost_per_query": "NaN"}),
    ):
        rejected = proxy.request(
            method,
            path,
            {
                "agent_name": "other" + uuid.uuid4().hex,
                "litellm_params": invalid if method == "PATCH" else {**_settings(), **invalid},
            },
        )
        assert rejected.status_code == 400 and "inline-secret" not in rejected.text, rejected.text
    assert proxy.request("PATCH", url, {"agent_card_params": {"url": "https://example.org"}}).status_code == 400
    switch: Final = proxy.request(
        replacement, url, {**edited, "litellm_params": {"custom_llm_provider": "langgraph", "api_key": "previous-key"}}
    )
    assert switch.status_code == 200, switch.text
    switched: Final = object_value(proxy.get(url)["litellm_params"])
    assert "agent_id" not in switched and "litellm_credential_name" not in switched
    assert switched["api_key"] == "REDACTED_BY_LITELM"
    restored: Final = proxy.request(replacement, url, {**edited, "litellm_params": _settings()})
    assert restored.status_code == 200, restored.text
    assert "api_key" not in object_value(proxy.get(url)["litellm_params"])
    assert peer.drain() == ()


@pytest.fixture
def registered(
    managed_gateway: tuple[Gateway, Wire, threading.Event],
) -> Iterator[tuple[Gateway, Wire, threading.Event, str, str]]:
    proxy, peer, release = managed_gateway
    with proxy.scenario() as scenario:
        name: Final = "research" + uuid.uuid4().hex[:12]
        params: Final = {**_settings(), "require_trace_id_on_calls_to_agent": "false"}
        created: Final = proxy.request("POST", "/v1/agents", {"agent_name": name, "litellm_params": params})
        assert created.status_code == 200, created.text
        agent_id: Final = string_value(JSON_OBJECT.validate_json(created.content)["agent_id"])
        scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/agents/{agent_id}")
        assert _SECRET not in created.text
        yield proxy, peer, release, name, agent_id


def test_registered_agent_alternates_send_and_stream_on_one_bedrock_session(
    registered: tuple[Gateway, Wire, threading.Event, str, str],
) -> None:
    proxy, peer, release, name, agent_id = registered
    with proxy.scenario() as scenario:
        granted: Final = scenario.key(object_permission={"agents": [agent_id]})
        denied: Final = scenario.key(object_permission={"agents": ["unrelated"]})
        route: Final = "/a2a/" + name
        assert proxy.request("POST", route, _turn("first"), key=denied).status_code == 403
        assert peer.drain() == ()

        assert proxy.request("GET", "/v1/agents").status_code == 200
        first: Final = proxy.request(
            "POST",
            route,
            _turn("first"),
            key=granted,
            headers={f"x-a2a-{name}-authorization": "caller", f"x-a2a-{name}-anthropic-workspace-id": "other"},
        )
        assert first.status_code == 200 and "result" in first.json(), first.text
        message: Final = object_value(JSON_OBJECT.validate_json(first.content)["result"])
        assert object_value(list_value(message["parts"])[0])["text"] == "answer 0"
        context: Final = string_value(message["contextId"])
        assert context and "sesn_private" not in first.text
        with proxy.client.stream(
            "POST",
            f"/a2a/{agent_id}",
            json=_turn("second", context, True),
            headers={"Authorization": f"Bearer {granted}"},
        ) as second:
            assert second.status_code == 200
            lines: Final = (line[5:] for line in second.iter_lines() if line.startswith("data:"))
            try:
                working: Final = next(lines)
                busy: Final = proxy.request("POST", route, _turn("concurrent", context), key=granted)
                assert "in progress" in busy.text and "sesn_private" not in busy.text, busy.text
            finally:
                release.set()
            frames: Final = (working, *lines)
            assert all("sesn_private" not in frame for frame in frames)
            results: Final = tuple(object_value(JSON_OBJECT.validate_json(frame)["result"]) for frame in frames)
        task: Final = results[0]
        assert task["kind"] == "task" and object_value(task["status"])["state"] == "submitted"
        history: Final = object_value(list_value(task["history"])[0])
        assert object_value(list_value(history["parts"])[0])["text"] == "question second"
        assert history["messageId"] == "second" and history["taskId"] == task["id"]
        assert all(update["taskId"] == task["id"] for update in results[1:])
        assert object_value(results[1]["status"])["state"] == "working"
        updates: Final = results[2:-1]
        artifacts: Final = tuple(object_value(update["artifact"]) for update in updates)
        assert tuple(object_value(list_value(item["parts"])[0])["text"] for item in artifacts) == ("answer ", "1")
        assert artifacts[0]["artifactId"] == artifacts[1]["artifactId"]
        assert not updates[0].get("append") and updates[1]["append"] is True
        assert results[-1]["final"] and object_value(results[-1]["status"])["state"] == "completed"
        assert {string_value(part["contextId"]) for part in results} == {context}

        followup: Final = proxy.request(
            "POST",
            route,
            {
                "jsonrpc": "2.0",
                "id": "v1",
                "method": "SendMessage",
                "params": {
                    "message": {
                        "role": "ROLE_USER",
                        "messageId": "v1",
                        "contextId": context,
                        "parts": [{"text": "question v1"}],
                    }
                },
            },
            key=granted,
        )
        assert followup.status_code == 200, followup.text
        reply: Final = object_value(object_value(JSON_OBJECT.validate_json(followup.content)["result"])["message"])
        assert reply["role"] == "ROLE_AGENT" and reply["contextId"] == context
        assert object_value(list_value(reply["parts"])[0])["text"] == "answer 2"

        requests: Final = peer.drain()
        assert tuple((r.method, r.target) for r in requests) == (
            ("POST", _SESSIONS),
            ("GET", _EVENTS + "/stream"),
            ("POST", _EVENTS),
            ("GET", _SESSIONS + "/sesn_private"),
            ("GET", _EVENTS + "/stream"),
            ("POST", _EVENTS),
            ("GET", _SESSIONS + "/sesn_private"),
            ("GET", _EVENTS + "/stream"),
            ("POST", _EVENTS),
        )
        assert json.loads(requests[0].body) == {"agent": "agent_research", "environment_id": _RUNTIME}
        for request in requests:
            assert "/us-east-1/bedrock/aws4_request" in request.headers["authorization"]
            assert request.headers["x-amz-security-token"] == "synthetic-session-token"
            assert request.headers["anthropic-workspace-id"] == "test-project"
        for sent, label in zip((requests[2], requests[5], requests[8]), ("first", "second", "v1")):
            assert json.loads(sent.body) == {
                "events": [{"type": "user.message", "content": [{"type": "text", "text": "question " + label}]}]
            }

        other: Final = scenario.key(object_permission={"agents": [agent_id]})
        for caller, turn in (
            (other, _turn("third", context)),
            (granted, _turn("first")),
            (granted, _turn("third", "sesn_private")),
            (granted, _turn("tampered", context[:12] + "!" + context[13:])),
        ):
            refused = proxy.request("POST", route, turn, key=caller)
            assert refused.status_code >= 400 or "error" in refused.json(), refused.text
        assert peer.drain() == ()


def _dashboard_session(user_id: str) -> str:
    user: Final = LiteLLM_UserTable(user_id=user_id, user_role="internal_user", models=[])
    return ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(user)


def test_dashboard_session_cannot_resume_another_users_context(
    registered: tuple[Gateway, Wire, threading.Event, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy, peer, _, name, _ = registered
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
    with proxy.scenario() as scenario:
        owner: Final = scenario.user(user_role="internal_user")
        intruder: Final = _dashboard_session(scenario.user(user_role="internal_user"))
        route: Final = "/a2a/" + name
        started: Final = proxy.request("POST", route, _turn("dashboard"), key=_dashboard_session(owner))
        assert started.status_code == 200 and "result" in started.json(), started.text
        context: Final = string_value(object_value(JSON_OBJECT.validate_json(started.content)["result"])["contextId"])
        assert len(peer.drain()) == 3
        for attempt, headers in enumerate(({}, {_USER_HEADER: owner})):
            refused = proxy.request("POST", route, _turn(f"intrusion{attempt}", context), key=intruder, headers=headers)
            assert refused.status_code == 400 and "sesn_private" not in refused.text, refused.text
        assert peer.drain() == ()
