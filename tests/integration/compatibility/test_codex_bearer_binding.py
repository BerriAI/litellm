from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from typing import Final, LiteralString

import jwt
import pytest
from fastapi import Request
from integration._support.aws_control_plane import ControlPlane, control_plane, json_reply
from integration._support.client import JSON_OBJECT, Gateway, delete_key_if_present, gateway_from_environment
from integration._support.database import write_rows
from integration._support.process import owned_proxy
from integration._support.wire import Reply
from pydantic import JsonValue

BEARER: Final = "scripted-codex-subscription-bearer"
MODEL: Final[JsonValue] = {"slug": "scripted-subscription-model"}
MODELS: Final[dict[str, JsonValue]] = {"models": [MODEL]}
AUTH_ROUTE: Final = "/health/integration-codex-bearer"


def configure_bearer_probe() -> None:
    from litellm.proxy.proxy_server import app

    async def probe(request: Request) -> dict[str, str | None]:
        from litellm.proxy.auth.chatgpt_bearer_auth import chatgpt_bearer_auth

        key: Final = await chatgpt_bearer_auth(request)
        return {"key_hash": key.token}

    app.add_api_route(AUTH_ROUTE, probe, include_in_schema=False)


@pytest.fixture(scope="module")
def codex(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, ControlPlane]]:
    directory: Final = tmp_path_factory.mktemp("codex-bearer-binding")
    with (
        gateway_from_environment() as parent,
        control_plane(directory, ("chatgpt.com",)) as upstream,
        owned_proxy(
            parent,
            directory,
            {
                **upstream.environment(),
                "LITELLM_WORKER_STARTUP_HOOKS": (
                    "integration.compatibility.test_codex_bearer_binding:configure_bearer_probe"
                ),
            },
            workers=2,
        ) as gateway,
    ):
        yield gateway, upstream


@pytest.mark.parametrize(("method", "path"), (("GET", "models"), ("POST", "responses")))
def test_successful_codex_provider_call_binds_hashed_bearer(
    codex: tuple[Gateway, ControlPlane], method: str, path: str
) -> None:
    gateway, upstream = codex
    with gateway.scenario() as scenario, upstream.answering(BEARER, lambda _: json_reply(200, MODELS)):
        key: Final = scenario.key()
        route: Final = f"/backend-api/codex/{path}"
        response: Final = gateway.request(
            method,
            route,
            {"model": "scripted-subscription-model", "input": []} if method == "POST" else None,
            headers={"Authorization": f"Bearer {BEARER}", "x-litellm-api-key": key},
        )
        assert response.status_code == 200, response.text
        (forwarded,) = upstream.drain()
        assert (forwarded.method, forwarded.path) == (method, route)
        assert "x-litellm-api-key" not in forwarded.headers
        models: Final = JSON_OBJECT.validate_json(response.content)["models"]
        assert isinstance(models, list) and MODEL in models
        assert gateway.rows("""SELECT to_regclass('"LiteLLM_ChatGPTBearerBinding"')::text AS binding_table""", ()) == [
            {"binding_table": '"LiteLLM_ChatGPTBearerBinding"'}
        ]
        assert gateway.rows(
            'SELECT "key_hash" FROM "LiteLLM_ChatGPTBearerBinding" WHERE "bearer_hash" = %s',
            (sha256(BEARER.encode()).hexdigest(),),
        ) == [{"key_hash": sha256(key.encode()).hexdigest()}]
        resolved: Final = gateway.request("GET", AUTH_ROUTE, key=BEARER)
        assert resolved.status_code == 200, resolved.text
        assert resolved.json() == {"key_hash": sha256(key.encode()).hexdigest()}


def test_rejected_upstream_bearer_is_not_bound(codex: tuple[Gateway, ControlPlane]) -> None:
    gateway, upstream = codex
    rejected: Final = f"{BEARER}-upstream-rejected"
    with gateway.scenario() as scenario, upstream.answering(rejected, lambda _: json_reply(401, {})):
        response: Final = gateway.request(
            "GET",
            "/backend-api/codex/models",
            key=rejected,
            headers={"x-litellm-api-key": scenario.key()},
        )
        assert response.status_code == 401, response.text
        assert [request.credential for request in upstream.drain()] == [rejected]
        assert gateway.request("GET", AUTH_ROUTE, key=rejected).status_code == 401


def test_codex_stream_survives_binding_store_outage_and_binds_after_recovery(
    codex: tuple[Gateway, ControlPlane],
) -> None:
    gateway, upstream = codex
    bearer: Final = f"{BEARER}-stream"
    event: Final = b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp-audit"}}\n\n'
    payload: Final[dict[str, JsonValue]] = {"model": "scripted-subscription-model", "input": [], "stream": True}
    route: Final = "/backend-api/codex/responses"
    with (
        gateway.scenario() as scenario,
        upstream.answering(bearer, lambda _: Reply(body=event, content_type="text/event-stream")),
    ):
        key: Final = scenario.key()
        headers: Final = {"x-litellm-api-key": key}
        write_rows(
            'ALTER TABLE "LiteLLM_ChatGPTBearerBinding" RENAME TO "unavailable_binding_store"',
            (),
            database_url=gateway.database_url,
        )
        try:
            during_outage: Final = gateway.request("POST", route, payload, key=bearer, headers=headers)
            assert during_outage.status_code == 200, during_outage.text
            assert during_outage.content == event
            (forwarded,) = upstream.drain()
            assert (forwarded.method, forwarded.path) == ("POST", route)
        finally:
            write_rows(
                'ALTER TABLE "unavailable_binding_store" RENAME TO "LiteLLM_ChatGPTBearerBinding"',
                (),
                database_url=gateway.database_url,
            )
        assert gateway.request("GET", AUTH_ROUTE, key=bearer).status_code == 401
        recovered: Final = gateway.request("POST", route, payload, key=bearer, headers=headers)
        assert recovered.status_code == 200, recovered.text
        assert recovered.content == event
        (forwarded_after_recovery,) = upstream.drain()
        assert (forwarded_after_recovery.method, forwarded_after_recovery.path) == ("POST", route)
        assert gateway.request("GET", AUTH_ROUTE, key=bearer).json() == {"key_hash": sha256(key.encode()).hexdigest()}


def test_rotated_bearer_resolves_while_stale_binding_expires(codex: tuple[Gateway, ControlPlane]) -> None:
    gateway, upstream = codex
    exp: Final = datetime.now(timezone.utc) + timedelta(minutes=5)
    old: Final = jwt.encode({"exp": exp}, "synthetic-test-signing-key-for-codex", algorithm="HS256")
    new: Final = f"{BEARER}-rotated"
    with gateway.scenario() as scenario:
        key: Final = scenario.key()
        key_hash: Final = sha256(key.encode()).hexdigest()
        for bearer in (old, new):
            with upstream.answering(bearer, lambda _: json_reply(200, MODELS)):
                response = gateway.request(
                    "GET", "/backend-api/codex/models", key=bearer, headers={"x-litellm-api-key": key}
                )
                assert response.status_code == 200, response.text
            assert gateway.request("GET", AUTH_ROUTE, key=bearer).json() == {"key_hash": key_hash}
        (old_request, new_request) = upstream.drain()
        assert (old_request.credential, new_request.credential) == (old, new)
        assert gateway.rows(
            """SELECT EXTRACT(EPOCH FROM expires_at)::bigint AS expiration FROM "LiteLLM_ChatGPTBearerBinding"
            WHERE bearer_hash = %s""",
            (sha256(old.encode()).hexdigest(),),
        ) == [{"expiration": int(exp.timestamp())}]
        write_rows(
            """UPDATE "LiteLLM_ChatGPTBearerBinding" SET expires_at = NOW() - INTERVAL '1 second'
            WHERE bearer_hash = %s""",
            (sha256(old.encode()).hexdigest(),),
            database_url=gateway.database_url,
        )
        assert gateway.request("GET", AUTH_ROUTE, key=old).status_code == 401
        assert gateway.request("GET", AUTH_ROUTE, key=new).json() == {"key_hash": key_hash}
        replacement: Final = f"{BEARER}-rotated-again"
        with upstream.answering(replacement, lambda _: json_reply(200, MODELS)):
            assert (
                gateway.request(
                    "GET", "/backend-api/codex/models", key=replacement, headers={"x-litellm-api-key": key}
                ).status_code
                == 200
            )
        upstream.drain()
        assert gateway.rows(
            'SELECT bearer_hash FROM "LiteLLM_ChatGPTBearerBinding" WHERE key_hash = %s ORDER BY bearer_hash',
            (key_hash,),
        ) == [
            {"bearer_hash": digest}
            for digest in sorted(sha256(value.encode()).hexdigest() for value in (new, replacement))
        ]


def test_bind_prunes_expired_bearer_for_an_idle_key(codex: tuple[Gateway, ControlPlane]) -> None:
    gateway, upstream = codex
    idle_bearer: Final = f"{BEARER}-idle"
    active_bearer: Final = f"{BEARER}-active"
    idle_hash: Final = sha256(idle_bearer.encode()).hexdigest()
    binding_query: Final = 'SELECT key_hash FROM "LiteLLM_ChatGPTBearerBinding" WHERE bearer_hash = %s'
    with gateway.scenario() as scenario:
        idle_key: Final = scenario.key()
        active_key: Final = scenario.key()
        with upstream.answering(idle_bearer, lambda _: json_reply(200, MODELS)):
            response = gateway.request(
                "GET", "/backend-api/codex/models", key=idle_bearer, headers={"x-litellm-api-key": idle_key}
            )
            assert response.status_code == 200, response.text
        idle_binding: Final = [{"key_hash": sha256(idle_key.encode()).hexdigest()}]
        assert gateway.rows(binding_query, (idle_hash,)) == idle_binding
        write_rows(
            """UPDATE "LiteLLM_ChatGPTBearerBinding" SET expires_at = NOW() - INTERVAL '1 second'
            WHERE bearer_hash = %s""",
            (idle_hash,),
            database_url=gateway.database_url,
        )
        assert gateway.request("GET", AUTH_ROUTE, key=idle_bearer).status_code == 401
        assert gateway.rows(binding_query, (idle_hash,)) == idle_binding
        with upstream.answering(active_bearer, lambda _: json_reply(200, MODELS)):
            response = gateway.request(
                "POST",
                "/backend-api/codex/responses",
                {"model": "scripted-subscription-model", "input": []},
                key=active_bearer,
                headers={"x-litellm-api-key": active_key},
            )
            assert response.status_code == 200, response.text
        upstream.drain()
        assert gateway.request("GET", AUTH_ROUTE, key=active_bearer).json() == {
            "key_hash": sha256(active_key.encode()).hexdigest()
        }
        assert gateway.rows(binding_query, (idle_hash,)) == []


@pytest.mark.parametrize("state", ("blocked", "expired", "revoked", "team-blocked", "regenerated"))
def test_bearer_resolver_reads_current_key_state(codex: tuple[Gateway, ControlPlane], state: str) -> None:
    gateway, upstream = codex
    bearer: Final = f"{BEARER}-{state}"
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        key: Final = gateway.post("/key/generate", {"team_id": team})["key"]
        assert isinstance(key, str)
        scenario.cleanups.callback(delete_key_if_present, gateway, key)
        key_hash: Final = sha256(key.encode()).hexdigest()
        with upstream.answering(bearer, lambda _: json_reply(200, MODELS)):
            response: Final = gateway.request(
                "GET", "/backend-api/codex/models", key=bearer, headers={"x-litellm-api-key": key}
            )
            assert response.status_code == 200, response.text
        assert [request.credential for request in upstream.drain()] == [bearer]
        assert gateway.request("GET", AUTH_ROUTE, key=bearer).json() == {"key_hash": key_hash}
        mutations: Final[dict[str, LiteralString]] = {
            "blocked": 'UPDATE "LiteLLM_VerificationToken" SET blocked = TRUE WHERE token = %s',
            "expired": """UPDATE "LiteLLM_VerificationToken" SET expires = '2000-01-01' WHERE token = %s""",
            "revoked": 'DELETE FROM "LiteLLM_VerificationToken" WHERE token = %s',
            "team-blocked": 'UPDATE "LiteLLM_TeamTable" SET blocked = TRUE WHERE team_id = %s',
        }
        if state == "regenerated":
            new_key: Final = gateway.post("/key/regenerate", {"key": key})["key"]
            assert isinstance(new_key, str) and new_key != key
            scenario.cleanups.callback(delete_key_if_present, gateway, new_key)
        else:
            write_rows(
                mutations[state], (team if state == "team-blocked" else key_hash,), database_url=gateway.database_url
            )
        refused: Final = gateway.request("GET", AUTH_ROUTE, key=bearer)
        assert refused.status_code == 401, refused.text


def test_repeat_calls_do_not_rewrite_fresh_binding_and_can_rebind_to_a_new_key(
    codex: tuple[Gateway, ControlPlane],
) -> None:
    gateway, upstream = codex
    bearer: Final = f"{BEARER}-repeat"
    with gateway.scenario() as scenario, upstream.answering(bearer, lambda _: json_reply(200, MODELS)):
        key: Final = scenario.key()
        next_key: Final = scenario.key()
        for gateway_key in (key, key, next_key, key):
            response = gateway.request(
                "POST",
                "/backend-api/codex/responses",
                {"model": "scripted-subscription-model", "input": []},
                key=bearer,
                headers={"x-litellm-api-key": gateway_key},
            )
            assert response.status_code == 200, response.text
            resolved = gateway.request("GET", AUTH_ROUTE, key=bearer)
            assert resolved.json() == {"key_hash": sha256(gateway_key.encode()).hexdigest()}
        assert len(upstream.drain()) == 4
        bearer_hash: Final = sha256(bearer.encode()).hexdigest()
        write_rows(
            """UPDATE "LiteLLM_ChatGPTBearerBinding" SET expires_at = expires_at - INTERVAL '1 minute'
            WHERE bearer_hash = %s""",
            (bearer_hash,),
            database_url=gateway.database_url,
        )
        expiry_query: Final = (
            'SELECT expires_at::text AS expiry FROM "LiteLLM_ChatGPTBearerBinding" WHERE bearer_hash = %s'
        )
        before: Final = gateway.rows(expiry_query, (bearer_hash,))
        repeated: Final = gateway.request(
            "POST",
            "/backend-api/codex/responses",
            {"model": "scripted-subscription-model", "input": []},
            key=bearer,
            headers={"x-litellm-api-key": key},
        )
        assert repeated.status_code == 200, repeated.text
        assert gateway.rows(expiry_query, (bearer_hash,)) == before
        assert len(upstream.drain()) == 1
