import asyncio
import base64
import hashlib
import html
import json
import os
import re
import uuid
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Final, Literal
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
import yaml
from anthropic import Anthropic
from anthropic.types import Message
from integration._support import claude_code as cc
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.database import read_rows
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

pytestmark: Final = pytest.mark.shares_worker_state

_CLIENT_ID: Final = "scripted-cli-client"
_CLIENT_SECRET: Final = "scripted-cli-secret"
_AUTHORIZATION_CODE: Final = "scripted-auth-code"
_IDP_ACCESS_TOKEN: Final = "scripted-idp-access-token"
_USER_ID: Final = "gateway-sso-user"
_USER_EMAIL: Final = "gateway-sso-user@example.com"
_TOKEN_SALT: Final = uuid.uuid4().hex
_BACKEND: Final = "claude-sonnet-4-6"
_API_KEY: Final = "synthetic-anthropic-key"
_EXPECTED_BETA: Final = ",".join(
    sorted(set((*cc.CLI_BETA.split(","), "context-management-2025-06-27", "prompt-caching-scope-2026-01-05")))
)
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MESSAGE: Final = TypeAdapter(Message)
_BROWSER_TOKEN: Final = re.compile(r'name="browser_complete_token" value="([^"]+)"')


class _DeviceAuthorization(BaseModel):
    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str | None = None
    expires_in: int
    interval: int


class _AccessToken(BaseModel):
    model_config = ConfigDict(frozen=True)

    access_token: str
    expires_in: int
    token_type: Literal["Bearer"]
    refresh_token: str
    user_id: str
    team_id: str | None
    user_role: str | None
    user_email: str | None
    user_alias: str | None


def _owned_config(
    path: Path,
    default_team_id: str | None = None,
    *,
    auto_enroll: bool = False,
    strict_organization_membership: bool = False,
) -> Path:
    config: Final = _JSON_OBJECT.validate_python(
        yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    )
    general_settings: Final = _JSON_OBJECT.validate_python(config.get("general_settings", {}))
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "general_settings": {
                    **general_settings,
                    "enable_claude_code_gateway": True,
                    **({"strict_organization_membership": True} if strict_organization_membership else {}),
                    **(
                        {
                            "claude_code_gateway": {
                                "default_team_id": default_team_id,
                                **({"auto_enroll": True} if auto_enroll else {}),
                            }
                        }
                        if default_team_id is not None
                        else {}
                    ),
                },
            }
        )
    )
    return path


def _identity_provider(request: Request) -> Reply:
    parsed_target: Final = urlsplit(request.target)
    if request.method == "GET" and parsed_target.path == "/authorize":
        query: Final = parse_qs(parsed_target.query)
        assert query["client_id"] == [_CLIENT_ID], query
        assert query["response_type"] == ["code"], query
        assert query["scope"] == ["openid email profile"], query
        assert query["code_challenge_method"] == ["S256"], query
        assert len(query["code_challenge"][0]) == 43, query
        callback: Final = query["redirect_uri"][0]
        assert urlsplit(callback).path == "/sso/callback", query
        state: Final = query["state"][0]
        assert state.startswith("litellm-session-token:"), query
        location: Final = f"{callback}?{urlencode({'code': _AUTHORIZATION_CODE, 'state': state})}"
        return Reply(status=302, headers={"location": location})

    if request.method == "POST" and parsed_target.path == "/token":
        form: Final = parse_qs(request.body.decode())
        encoded_credentials: Final = base64.b64encode(f"{_CLIENT_ID}:{_CLIENT_SECRET}".encode()).decode()
        assert request.headers["authorization"] == f"Basic {encoded_credentials}", request.headers
        assert request.headers["content-type"] == "application/x-www-form-urlencoded", request.headers
        assert set(form) == {"code", "code_verifier", "grant_type", "redirect_uri"}, form
        assert form["grant_type"] == ["authorization_code"], form
        assert form["code"] == [_AUTHORIZATION_CODE], form
        assert len(form["code_verifier"][0]) == 43, form
        assert urlsplit(form["redirect_uri"][0]).path == "/sso/callback", form
        return Reply(body=json.dumps({"access_token": _IDP_ACCESS_TOKEN, "token_type": "Bearer"}).encode())

    if request.method == "GET" and parsed_target.path == "/userinfo":
        assert request.headers["authorization"] == f"Bearer {_IDP_ACCESS_TOKEN}", request.headers
        return Reply(
            body=json.dumps(
                {"sub": _USER_ID, "email": _USER_EMAIL, "email_verified": True, "role": "internal_user"}
            ).encode()
        )

    raise AssertionError(f"unexpected scripted IdP request: {request.method} {request.target}")


_REPLY_CONTENT: Final = ({"type": "text", "text": "authorized"},)
_REPLY_USAGE: Final = {"input_tokens": 5, "output_tokens": 1}


def _anthropic_reply(request: Request, expected_body: dict[str, JsonValue], message_id: str) -> Reply:
    assert request.method == "POST" and request.target == "/v1/messages", request.target
    assert request.headers["x-api-key"] == _API_KEY, request.headers
    assert request.headers["anthropic-version"] == "2023-06-01", request.headers
    assert request.headers["anthropic-beta"] == _EXPECTED_BETA, request.headers
    assert "authorization" not in request.headers, request.headers
    body: Final = _JSON_OBJECT.validate_json(request.body)
    streamed: Final = body.get("stream") is True
    assert body == {**expected_body, "stream": streamed}, request.body
    if streamed:
        return Reply(
            chunks=cc.message_stream(message_id, _BACKEND, _REPLY_CONTENT, _REPLY_USAGE),
            content_type="text/event-stream",
        )
    return Reply(body=cc.message_reply(message_id, _BACKEND, _REPLY_CONTENT, _REPLY_USAGE))


@pytest.fixture(scope="module")
def identity_provider() -> Iterator[Wire]:
    with wire_server(_identity_provider) as wire:
        yield wire


def _enabled_gateway(
    identity_provider: Wire,
    directory: Path,
    default_team_id: str | None = None,
    *,
    auto_enroll: bool = False,
    strict_organization_membership: bool = False,
) -> Iterator[Gateway]:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE is required for the generic SSO integration test"
    with gateway_from_environment() as base_gateway:
        config: Final = _owned_config(
            directory / "gateway-oauth.yaml",
            default_team_id,
            auto_enroll=auto_enroll,
            strict_organization_membership=strict_organization_membership,
        )
        overrides: Final = {
            "GENERIC_CLIENT_ID": _CLIENT_ID,
            "GENERIC_CLIENT_SECRET": _CLIENT_SECRET,
            "GENERIC_AUTHORIZATION_ENDPOINT": f"{identity_provider.url}/authorize",
            "GENERIC_TOKEN_ENDPOINT": f"{identity_provider.url}/token",
            "GENERIC_USERINFO_ENDPOINT": f"{identity_provider.url}/userinfo",
            "GENERIC_USER_ID_ATTRIBUTE": "sub",
            "GENERIC_USER_EMAIL_ATTRIBUTE": "email",
            "GENERIC_USER_ROLE_ATTRIBUTE": "role",
            "GENERIC_CLIENT_USE_PKCE": "true",
            "GENERIC_INCLUDE_CLIENT_ID": "false",
            "LITELLM_SALT_KEY": _TOKEN_SALT,
        }
        with owned_proxy_process(
            base_gateway,
            directory,
            overrides,
            config=config,
            workers=2,
            remove_environment=("GOOGLE_CLIENT_ID", "MICROSOFT_CLIENT_ID", "PROXY_BASE_URL"),
        ) as owned:
            yield owned.gateway


@pytest.fixture(scope="module")
def enabled_gateway(identity_provider: Wire, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    yield from _enabled_gateway(identity_provider, tmp_path_factory.mktemp("claude-code-gateway-oauth"))


@pytest.fixture(scope="module")
def default_team_gateway(
    identity_provider: Wire, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Iterator[tuple[Gateway, str]]:
    team_id: Final = f"integration-{uuid.uuid4().hex}"
    directory: Final = tmp_path_factory.mktemp("claude-code-gateway-default-team")
    for gateway in _enabled_gateway(identity_provider, directory, team_id, auto_enroll=request.param is True):
        yield gateway, team_id


@pytest.mark.timeout(300)
def test_device_authorization_polls_complete_sso_and_mints_a_model_restricted_bearer(
    enabled_gateway: Gateway, identity_provider: Wire
) -> None:
    request_template: Final = {
        **cc.claude_code_request("oauth-model-restriction"),
        "model": "",
        "stream": False,
    }
    expected_body: Final = {**request_template, "model": _BACKEND}
    run_id: Final = uuid.uuid4().hex
    message_ids: Final = (f"msg_oauth_{run_id}_a", f"msg_oauth_{run_id}_a_stream", f"msg_oauth_{run_id}_c")
    pending_message_ids: Final = deque(message_ids)

    with enabled_gateway.scenario() as scenario:
        with wire_server(
            lambda request: _anthropic_reply(request, expected_body, pending_message_ids.popleft())
        ) as upstream:
            model_a: Final = scenario.model(model=f"anthropic/{_BACKEND}", api_base=upstream.url, api_key=_API_KEY)
            model_b: Final = scenario.model(model=f"anthropic/{_BACKEND}", api_base=upstream.url, api_key=_API_KEY)
            model_c: Final = scenario.model(model=f"anthropic/{_BACKEND}", api_base=upstream.url, api_key=_API_KEY)
            user_id: Final = scenario.user(
                user_id=_USER_ID,
                user_email=_USER_EMAIL,
                user_role="internal_user",
                models=[model_a, model_b],
            )
            team_id: Final = scenario.team(models=[model_a, model_c])
            enabled_gateway.post(
                "/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": user_id}}
            )

            authorization_response: Final = enabled_gateway.client.post(
                "/claude_code_gateway/oauth/device_authorization",
                data={"client_id": _CLIENT_ID},
            )
            assert authorization_response.status_code == 200, authorization_response.text
            authorization: Final = _DeviceAuthorization.model_validate_json(authorization_response.content)
            authorization_body: Final = _JSON_OBJECT.validate_json(authorization_response.content)
            assert authorization_body == authorization.model_dump(exclude_none=True), authorization_response.text
            assert authorization.expires_in > 0 and authorization.interval > 0, authorization_response.text
            login_id, separator, poll_secret = authorization.device_code.partition(".")
            assert separator == "." and login_id.startswith("cli-") and poll_secret, authorization_response.text

            verification_parts: Final = urlsplit(authorization.verification_uri)
            assert verification_parts.path == "/sso/key/generate", authorization.verification_uri
            verification_query: Final = parse_qs(verification_parts.query)
            assert verification_query == {"source": ["litellm-cli"], "key": [login_id]}, authorization.verification_uri

            pending: Final = enabled_gateway.client.post(
                "/claude_code_gateway/oauth/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": authorization.device_code,
                    "client_id": _CLIENT_ID,
                },
            )
            assert pending.status_code == 400, pending.text
            pending_body: Final = _JSON_OBJECT.validate_json(pending.content)
            assert pending_body == {"error": "authorization_pending"}, pending.text

            wrong_secret: Final = enabled_gateway.client.post(
                "/claude_code_gateway/oauth/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": f"{login_id}.wrong-poll-secret",
                    "client_id": _CLIENT_ID,
                },
            )
            assert wrong_secret.status_code == 400, wrong_secret.text
            assert _JSON_OBJECT.validate_json(wrong_secret.content) == {"error": "expired_token"}, wrong_secret.text
            assert "authorization_pending" not in wrong_secret.text, wrong_secret.text

            verification_response: Final = enabled_gateway.client.get(
                authorization.verification_uri,
                follow_redirects=False,
            )
            assert verification_response.status_code == 303, verification_response.text
            assert "litellm_oauth_state" in verification_response.headers.get("set-cookie", ""), (
                verification_response.headers,
            )
            browser_state: Final = enabled_gateway.client.cookies.get("litellm_oauth_state")
            assert browser_state, verification_response.headers

            identity_provider_response: Final = enabled_gateway.client.get(
                verification_response.headers["location"],
                follow_redirects=False,
            )
            assert identity_provider_response.status_code == 302, identity_provider_response.text
            callback_location: Final = identity_provider_response.headers["location"]
            callback_parts: Final = urlsplit(callback_location)
            assert callback_parts.path == "/sso/callback", callback_location
            callback_query: Final = parse_qs(callback_parts.query)
            assert callback_query["state"] == [browser_state], callback_location

            callback_response: Final = enabled_gateway.client.get(callback_location, follow_redirects=False)
            assert callback_response.status_code == 200, callback_response.text
            browser_token_match: Final = _BROWSER_TOKEN.search(callback_response.text)
            assert browser_token_match is not None, callback_response.text
            browser_complete_token: Final = html.unescape(browser_token_match.group(1))

            still_pending: Final = enabled_gateway.client.post(
                "/claude_code_gateway/oauth/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": authorization.device_code,
                    "client_id": _CLIENT_ID,
                },
            )
            assert still_pending.status_code == 400, still_pending.text
            assert _JSON_OBJECT.validate_json(still_pending.content) == {"error": "authorization_pending"}, (
                still_pending.text,
            )

            wrong_code_completion: Final = enabled_gateway.client.post(
                f"/sso/cli/complete/{login_id}",
                data={"user_code": "WRONG-CODE", "browser_complete_token": browser_complete_token},
            )
            assert wrong_code_completion.status_code == 400, wrong_code_completion.text
            assert _JSON_OBJECT.validate_json(wrong_code_completion.content) == {
                "detail": "Invalid verification code"
            }, wrong_code_completion.text

            pending_after_wrong_code: Final = enabled_gateway.client.post(
                "/claude_code_gateway/oauth/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": authorization.device_code,
                    "client_id": _CLIENT_ID,
                },
            )
            assert pending_after_wrong_code.status_code == 400, pending_after_wrong_code.text
            assert _JSON_OBJECT.validate_json(pending_after_wrong_code.content) == {"error": "authorization_pending"}, (
                pending_after_wrong_code.text
            )

            verification_complete: Final = enabled_gateway.client.post(
                f"/sso/cli/complete/{login_id}",
                data={"user_code": authorization.user_code, "browser_complete_token": browser_complete_token},
            )
            assert verification_complete.status_code == 200, verification_complete.text

            async def poll_device_code() -> tuple[httpx.Response, ...]:
                async with httpx.AsyncClient(
                    base_url=str(enabled_gateway.client.base_url),
                    timeout=30,
                    trust_env=False,
                ) as client:
                    return tuple(
                        await asyncio.gather(
                            *(
                                client.post(
                                    "/claude_code_gateway/oauth/token",
                                    data={
                                        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                                        "device_code": authorization.device_code,
                                        "client_id": _CLIENT_ID,
                                    },
                                )
                                for _ in range(8)
                            )
                        )
                    )

            poll_responses: Final = asyncio.run(poll_device_code())
            successful_polls: Final = tuple(response for response in poll_responses if response.status_code == 200)
            assert len(successful_polls) == 1, (
                f"Expected exactly one successful device_code poll, got {len(successful_polls)} "
                f"with statuses {tuple(response.status_code for response in poll_responses)}"
            )
            token_response: Final = successful_polls[0]
            losing_polls: Final = tuple(response for response in poll_responses if response is not token_response)
            assert len(losing_polls) == 7, losing_polls
            for losing_poll in losing_polls:
                assert losing_poll.status_code == 400, losing_poll.text
                assert _JSON_OBJECT.validate_json(losing_poll.content) == {"error": "expired_token"}, losing_poll.text

            assert token_response.status_code == 200, token_response.text
            access_token: Final = _AccessToken.model_validate_json(token_response.content)
            access_token_body: Final = _JSON_OBJECT.validate_json(token_response.content)
            assert access_token_body == access_token.model_dump(), token_response.text
            assert set(access_token_body) == {
                "access_token",
                "expires_in",
                "token_type",
                "refresh_token",
                "user_id",
                "team_id",
                "user_role",
                "user_email",
                "user_alias",
            }, token_response.text
            assert access_token.token_type == "Bearer" and access_token.expires_in > 0, token_response.text
            assert access_token.user_id == user_id, token_response.text
            assert access_token.team_id == team_id, token_response.text
            assert access_token.user_role is None, token_response.text

            second_poll: Final = enabled_gateway.client.post(
                "/claude_code_gateway/oauth/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": authorization.device_code,
                    "client_id": _CLIENT_ID,
                },
            )
            assert second_poll.status_code == 400, second_poll.text
            assert _JSON_OBJECT.validate_json(second_poll.content) == {"error": "expired_token"}, second_poll.text

            unsupported: Final = enabled_gateway.client.post(
                "/claude_code_gateway/oauth/token",
                data={"grant_type": "urn:unsupported"},
            )
            assert unsupported.status_code == 400, unsupported.text
            assert _JSON_OBJECT.validate_json(unsupported.content) == {
                "error": "unsupported_grant_type",
                "error_description": "Unsupported grant_type: urn:unsupported",
            }, unsupported.text

            refresh: Final = enabled_gateway.client.post(
                "/claude_code_gateway/oauth/token",
                data={"grant_type": "refresh_token"},
            )
            assert refresh.status_code == 400, refresh.text
            assert _JSON_OBJECT.validate_json(refresh.content) == {
                "error": "invalid_request",
                "error_description": "refresh_token is required",
            }, refresh.text

            bearer_headers: Final = {
                "authorization": f"Bearer {access_token.access_token}",
                "anthropic-version": "2023-06-01",
                "anthropic-beta": cc.CLI_BETA,
                "x-claude-code-session-id": f"oauth-{user_id}",
            }
            standard_listing: Final = enabled_gateway.client.get("/v1/models", headers=bearer_headers)
            gateway_listing: Final = enabled_gateway.client.get(
                "/claude_code_gateway/v1/models", headers=bearer_headers
            )
            assert standard_listing.status_code == 200, standard_listing.text
            assert gateway_listing.status_code == 200, gateway_listing.text
            assert gateway_listing.json() == standard_listing.json()
            with Anthropic(
                base_url=f"{str(enabled_gateway.client.base_url).rstrip('/')}/claude_code_gateway",
                auth_token=access_token.access_token,
            ) as sdk:
                discovered_models: Final = tuple(sdk.models.list())
            assert {model.id for model in discovered_models} == {model_a, model_c}
            discovered_model: Final = next(model for model in discovered_models if model.id == model_a)
            openai_listing: Final = enabled_gateway.client.get(
                "/claude_code_gateway/v1/models",
                headers={"authorization": f"Bearer {access_token.access_token}"},
            )
            assert openai_listing.status_code == 200, openai_listing.text
            assert openai_listing.json()["object"] == "list"
            assert {model["id"] for model in openai_listing.json()["data"]} == {model_a, model_c}
            unauthenticated: Final = enabled_gateway.client.get("/claude_code_gateway/v1/models")
            assert unauthenticated.status_code == 401, unauthenticated.text
            assert upstream.drain() == ()
            request_body: Final = {**request_template, "model": discovered_model.id}
            expected_message: Final = _MESSAGE.validate_python(
                {
                    **_JSON_OBJECT.validate_json(
                        cc.message_reply(message_ids[0], _BACKEND, _REPLY_CONTENT, _REPLY_USAGE)
                    ),
                    "model": model_a,
                }
            )
            model_a_response: Final = enabled_gateway.client.post(
                "/claude_code_gateway/v1/messages", json=request_body, headers=bearer_headers
            )
            assert model_a_response.status_code == 200, model_a_response.text
            parsed_message: Final = _MESSAGE.validate_json(model_a_response.content)
            assert parsed_message.model_dump(mode="json") == expected_message.model_dump(mode="json"), (
                model_a_response.text,
            )

            model_a_stream: Final = enabled_gateway.client.post(
                "/claude_code_gateway/v1/messages?beta=true",
                json={**request_body, "stream": True},
                headers=bearer_headers,
            )
            assert model_a_stream.status_code == 200, model_a_stream.text
            expected_stream_events: Final = tuple(
                (
                    event,
                    {**data, "message": {**_JSON_OBJECT.validate_python(data["message"]), "model": model_a}}
                    if event == "message_start"
                    else data,
                )
                for event, data in cc.sse_events(
                    b"".join(cc.message_stream(message_ids[1], _BACKEND, _REPLY_CONTENT, _REPLY_USAGE)).decode()
                )
            )
            assert cc.sse_events(model_a_stream.text) == expected_stream_events, model_a_stream.text

            upstream_requests: Final = upstream.drain()
            assert len(upstream_requests) == 2, upstream_requests
            assert tuple(
                (request.method, request.target, _JSON_OBJECT.validate_json(request.body))
                for request in upstream_requests
            ) == (
                ("POST", "/v1/messages", expected_body),
                ("POST", "/v1/messages", {**expected_body, "stream": True}),
            ), upstream_requests

            model_b_response: Final = enabled_gateway.client.post(
                "/claude_code_gateway/v1/messages", json={**request_body, "model": model_b}, headers=bearer_headers
            )
            assert model_b_response.status_code == 404, model_b_response.text
            assert _JSON_OBJECT.validate_json(model_b_response.content) == {
                "type": "error",
                "error": {
                    "type": "not_found_error",
                    "message": (
                        f"The requested model '{model_b}' is not available for this API key, or the model name is "
                        "invalid. Check the models available to you and try again."
                    ),
                    "litellm_error_type": "team_model_access_denied",
                },
            }, model_b_response.text
            assert upstream.drain() == ()

            model_c_response: Final = enabled_gateway.client.post(
                "/claude_code_gateway/v1/messages", json={**request_body, "model": model_c}, headers=bearer_headers
            )
            assert model_c_response.status_code == 200, model_c_response.text
            assert _MESSAGE.validate_json(model_c_response.content).model_dump(mode="json") == (
                expected_message.model_copy(update={"id": message_ids[2], "model": model_c}).model_dump(mode="json")
            ), model_c_response.text
            assert tuple(
                (request.method, request.target, _JSON_OBJECT.validate_json(request.body))
                for request in upstream.drain()
            ) == (("POST", "/v1/messages", expected_body),)

            spend_rows: Final = eventually(
                lambda: read_rows(
                    'SELECT request_id, "user", team_id, model_group, call_type FROM "LiteLLM_SpendLogs" '
                    "WHERE team_id=%s AND status='success' ORDER BY \"startTime\"",
                    (team_id,),
                ),
                lambda rows: len(rows) == 3,
                seconds=70,
                return_last_on_timeout=True,
            )
            assert spend_rows == [
                {
                    "request_id": message_id,
                    "user": _USER_ID,
                    "team_id": team_id,
                    "model_group": model,
                    "call_type": "anthropic_messages",
                }
                for message_id, model in zip(message_ids, (model_a, model_a, model_c), strict=True)
            ], spend_rows
            idp_requests: Final = identity_provider.drain()
            assert len(idp_requests) == 3, idp_requests
            (authorization_request, token_request, userinfo_request) = idp_requests
            authorization_query: Final = parse_qs(urlsplit(authorization_request.target).query)
            assert authorization_request.method == "GET" and urlsplit(authorization_request.target).path == "/authorize"
            assert set(authorization_query) == {
                "client_id",
                "code_challenge",
                "code_challenge_method",
                "redirect_uri",
                "response_type",
                "scope",
                "state",
            }, authorization_query
            assert authorization_query["client_id"] == [_CLIENT_ID], authorization_query
            assert authorization_query["response_type"] == ["code"], authorization_query
            assert authorization_query["scope"] == ["openid email profile"], authorization_query
            assert authorization_query["code_challenge_method"] == ["S256"], authorization_query
            token_form: Final = parse_qs(token_request.body.decode())
            verifier: Final = token_form["code_verifier"][0]
            expected_challenge: Final = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            assert authorization_query["code_challenge"] == [expected_challenge.rstrip(b"=").decode()], token_request
            assert token_request.method == "POST" and urlsplit(token_request.target).path == "/token", token_request
            assert token_request.headers["content-type"] == "application/x-www-form-urlencoded", token_request.headers
            assert set(token_form) == {"code", "code_verifier", "grant_type", "redirect_uri"}, token_form
            assert userinfo_request.method == "GET" and urlsplit(userinfo_request.target).path == "/userinfo"
            assert user_id == _USER_ID


_TEAM_OPTION: Final = re.compile(r'<option value="([^"]+)">')


def _device_code_grant(gateway: Gateway, device_code: str) -> httpx.Response:
    return gateway.client.post(
        "/claude_code_gateway/oauth/token",
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "device_code": device_code,
            "client_id": _CLIENT_ID,
        },
    )


@pytest.mark.timeout(300)
def test_device_flow_mints_the_session_for_the_team_the_developer_picks_in_the_browser(
    enabled_gateway: Gateway, identity_provider: Wire
) -> None:
    with enabled_gateway.scenario() as scenario:
        user_id: Final = scenario.user(user_id=_USER_ID, user_email=_USER_EMAIL, user_role="internal_user")
        team_models: Final = {
            scenario.team(models=[model]): model
            for model in (
                scenario.model(model=f"anthropic/{_BACKEND}", api_key=_API_KEY),
                scenario.model(model=f"anthropic/{_BACKEND}", api_key=_API_KEY),
            )
        }
        for team_id in team_models:
            enabled_gateway.post(
                "/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": user_id}}
            )

        authorization_response: Final = enabled_gateway.client.post(
            "/claude_code_gateway/oauth/device_authorization",
            data={"client_id": _CLIENT_ID},
        )
        assert authorization_response.status_code == 200, authorization_response.text
        authorization: Final = _DeviceAuthorization.model_validate_json(authorization_response.content)
        login_id: Final = authorization.device_code.partition(".")[0]
        verification_response: Final = enabled_gateway.client.get(
            authorization.verification_uri, follow_redirects=False
        )
        assert verification_response.status_code == 303, verification_response.text
        identity_provider_response: Final = enabled_gateway.client.get(
            verification_response.headers["location"], follow_redirects=False
        )
        assert identity_provider_response.status_code == 302, identity_provider_response.text
        callback_response: Final = enabled_gateway.client.get(
            identity_provider_response.headers["location"], follow_redirects=False
        )
        assert callback_response.status_code == 200, callback_response.text
        offered_teams: Final = tuple(_TEAM_OPTION.findall(callback_response.text))
        assert sorted(offered_teams) == sorted(team_models), callback_response.text
        browser_token_match: Final = _BROWSER_TOKEN.search(callback_response.text)
        assert browser_token_match is not None, callback_response.text
        completion_form: Final = {
            "user_code": authorization.user_code,
            "browser_complete_token": html.unescape(browser_token_match.group(1)),
        }

        foreign_team: Final = enabled_gateway.client.post(
            f"/sso/cli/complete/{login_id}",
            data={**completion_form, "team_id": f"integration-{uuid.uuid4().hex}"},
        )
        assert foreign_team.status_code == 400, foreign_team.text
        assert _JSON_OBJECT.validate_json(foreign_team.content) == {
            "detail": "Choose one of the teams you belong to"
        }, foreign_team.text
        pending: Final = _device_code_grant(enabled_gateway, authorization.device_code)
        assert pending.status_code == 400, pending.text
        assert _JSON_OBJECT.validate_json(pending.content) == {"error": "authorization_pending"}, pending.text

        chosen_team: Final = offered_teams[-1]
        chosen: Final = enabled_gateway.client.post(
            f"/sso/cli/complete/{login_id}", data={**completion_form, "team_id": chosen_team}
        )
        assert chosen.status_code == 200, chosen.text
        token_response: Final = _device_code_grant(enabled_gateway, authorization.device_code)
        assert token_response.status_code == 200, token_response.text
        access_token: Final = _AccessToken.model_validate_json(token_response.content)
        assert (access_token.user_id, access_token.team_id) == (user_id, chosen_team), token_response.text

        with Anthropic(
            base_url=f"{str(enabled_gateway.client.base_url).rstrip('/')}/claude_code_gateway",
            auth_token=access_token.access_token,
        ) as sdk:
            served_models: Final = {model.id for model in sdk.models.list()}
        assert served_models == {team_models[chosen_team]}
        assert len(identity_provider.drain()) == 3


@pytest.mark.timeout(300)
def test_gateway_team_picker_opens_on_its_placeholder_when_the_login_link_carries_a_team(
    enabled_gateway: Gateway, identity_provider: Wire
) -> None:
    with enabled_gateway.scenario() as scenario:
        user_id: Final = scenario.user(user_id=_USER_ID, user_email=_USER_EMAIL, user_role="internal_user")
        teams: Final = (scenario.team(), scenario.team())
        for team_id in teams:
            enabled_gateway.post(
                "/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": user_id}}
            )
        authorization_response: Final = enabled_gateway.client.post(
            "/claude_code_gateway/oauth/device_authorization", data={"client_id": _CLIENT_ID}
        )
        assert authorization_response.status_code == 200, authorization_response.text
        authorization: Final = _DeviceAuthorization.model_validate_json(authorization_response.content)
        joiner: Final = "&" if "?" in authorization.verification_uri else "?"
        verification: Final = enabled_gateway.client.get(
            f"{authorization.verification_uri}{joiner}{urlencode({'team': teams[1]})}", follow_redirects=False
        )
        assert verification.status_code == 303, verification.text
        identity_provider_redirect: Final = enabled_gateway.client.get(
            verification.headers["location"], follow_redirects=False
        )
        assert identity_provider_redirect.status_code == 302, identity_provider_redirect.text
        callback: Final = enabled_gateway.client.get(
            identity_provider_redirect.headers["location"], follow_redirects=False
        )
        assert callback.status_code == 200, callback.text
        assert sorted(_TEAM_OPTION.findall(callback.text)) == sorted(teams), callback.text
        assert re.findall(r'<option value="([^"]*)"[^>]*selected', callback.text) == [""], callback.text
        identity_provider.drain()


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    ("default_team_gateway", "case"),
    [
        (True, "first-sign-in"),
        (True, "five-teams"),
        (True, "already-member"),
        (True, "missing-team"),
        (True, "failed-sso"),
        (True, "removed"),
        (True, "deleted"),
        (False, "existing-member"),
        (False, "member-by-sso-id"),
        (False, "member-by-email"),
        (False, "nonmember"),
        (False, "unknown-user"),
        (False, "missing-team-without-enrollment"),
    ],
    indirect=["default_team_gateway"],
    scope="module",
)
def test_device_sign_in_enrolls_only_after_successful_sso_and_mints_for_the_configured_team(
    default_team_gateway: tuple[Gateway, str], identity_provider: Wire, case: str
) -> None:
    gateway, default_team = default_team_gateway
    message_id: Final = f"msg_oauth_{uuid.uuid4().hex}"
    with (
        gateway.scenario() as scenario,
        wire_server(
            lambda request: Reply(body=cc.message_reply(message_id, _BACKEND, _REPLY_CONTENT, _REPLY_USAGE))
        ) as upstream,
    ):
        model: Final = scenario.model(model=f"anthropic/{_BACKEND}", api_base=upstream.url, api_key=_API_KEY)
        default_alias: Final = "Claude default team"
        if case == "deleted":
            gateway.post("/team/new", {"team_id": default_team, "team_alias": default_alias, "models": [model]})

            def delete_configured_team_if_present() -> None:
                if gateway.rows('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (default_team,)):
                    scenario.delete_team(default_team)

            scenario.cleanups.callback(delete_configured_team_if_present)
        elif case not in {"missing-team", "missing-team-without-enrollment"}:
            assert scenario.team(team_id=default_team, team_alias=default_alias, models=[model]) == default_team
        membership_match: Final = case in {"member-by-sso-id", "member-by-email"}
        user_id: Final = f"{_USER_ID}-existing" if membership_match else _USER_ID
        initial_teams: Final = (
            [scenario.team() for _ in range(5)]
            if case == "five-teams"
            else [default_team]
            if case == "already-member"
            else [scenario.team(), default_team]
            if case == "existing-member" or membership_match
            else [scenario.team()]
            if case == "nonmember"
            else []
        )
        new_user: Final = case in {
            "first-sign-in",
            "missing-team",
            "failed-sso",
            "unknown-user",
            "missing-team-without-enrollment",
        }
        if not new_user:
            assert (
                scenario.user(
                    user_id=user_id,
                    user_email=None if case == "member-by-sso-id" else _USER_EMAIL,
                    sso_user_id=_USER_ID if case == "member-by-sso-id" else None,
                    user_role="proxy_admin" if case in {"existing-member", "nonmember"} else "internal_user",
                )
                == user_id
            )
        for team in initial_teams:
            gateway.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": user_id}})

        def user_teams() -> list[dict[str, JsonValue]]:
            return gateway.rows('SELECT teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,))

        def delete_provisioned_user() -> None:
            if user_teams():
                scenario.delete_user(user_id)

        if new_user:
            scenario.cleanups.callback(delete_provisioned_user)
        before: Final = user_teams()
        identity_query: Final = (
            "SELECT sso_user_id, user_email, user_role, xmin::text AS row_version "
            'FROM "LiteLLM_UserTable" WHERE user_id = %s'
        )
        identity_before: Final = gateway.rows(identity_query, (user_id,))

        start: Final = gateway.client.post("/claude_code_gateway/oauth/device_authorization")
        assert start.status_code == 200, start.text
        authorization: Final = _DeviceAuthorization.model_validate_json(start.content)
        login_id, _, poll_secret = authorization.device_code.partition(".")
        browser: Final = gateway.client.get(authorization.verification_uri, follow_redirects=False)
        assert browser.status_code == 303, browser.text
        assert user_teams() == before
        if case == "failed-sso":
            state: Final = parse_qs(urlsplit(browser.headers["location"]).query)["state"][0]
            refused: Final = gateway.client.get(
                "/sso/callback", params={"error": "access_denied", "state": state}, follow_redirects=False
            )
            assert refused.status_code >= 400, refused.text
            assert user_teams() == before == []
            pending: Final = _device_code_grant(gateway, authorization.device_code)
            assert pending.json() == {"error": "authorization_pending"}, pending.text
            return
        idp: Final = gateway.client.get(browser.headers["location"], follow_redirects=False)
        assert idp.status_code == 302, idp.text
        callback: Final = gateway.client.get(idp.headers["location"], follow_redirects=False)
        assert len(identity_provider.drain()) == 3

        if case in {"missing-team", "nonmember", "unknown-user", "missing-team-without-enrollment"}:
            assert callback.status_code == 403, callback.text
            if case == "missing-team":
                assert f"Ask your administrator to configure an existing team: {default_team}" in callback.text
                assert before == []
            else:
                assert f"Ask your administrator for access to team {default_team}" in callback.text
            assert user_teams() == before
            assert gateway.rows(identity_query, (user_id,)) == identity_before
            assert (
                gateway.rows(
                    'SELECT user_id FROM "LiteLLM_TeamMembership" WHERE user_id = %s AND team_id = %s',
                    (user_id, default_team),
                )
                == []
            )
            pending: Final = _device_code_grant(gateway, authorization.device_code)
            assert pending.status_code == 400, pending.text
            assert _JSON_OBJECT.validate_json(pending.content) == {"error": "authorization_pending"}
            return

        assert callback.status_code == 200, callback.text
        if case == "member-by-email":
            assert gateway.rows('SELECT sso_user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,)) == [
                {"sso_user_id": _USER_ID}
            ]
        if case == "existing-member":
            assert gateway.rows('SELECT user_role FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,)) == [
                {"user_role": "internal_user"}
            ]
        assert user_teams() == [{"teams": list(dict.fromkeys([*initial_teams, default_team]))}]
        assert gateway.rows(
            'SELECT user_id, team_id FROM "LiteLLM_TeamMembership" WHERE user_id = %s AND team_id = %s',
            (user_id, default_team),
        ) == [{"user_id": user_id, "team_id": default_team}]
        assert gateway.rows(
            "SELECT member->>'role' AS role FROM \"LiteLLM_TeamTable\" "
            "CROSS JOIN LATERAL jsonb_array_elements(members_with_roles::jsonb) AS member "
            "WHERE team_id = %s AND member->>'user_id' = %s",
            (default_team, user_id),
        ) == [{"role": "user"}]
        assert "<select" not in callback.text
        assert f"Requests are attributed to team <strong>{default_alias}</strong>" in callback.text
        browser_token: Final = _BROWSER_TOKEN.search(callback.text)
        assert browser_token is not None, callback.text
        complete: Final = gateway.client.post(
            f"/sso/cli/complete/{login_id}",
            data={
                "user_code": authorization.user_code,
                "browser_complete_token": html.unescape(browser_token[1]),
                "team_id": initial_teams[0] if case == "five-teams" else "different-team",
            },
        )
        assert complete.status_code == 200, complete.text
        lite_poll: Final = gateway.client.get(
            f"/sso/cli/poll/{login_id}",
            params={"team_id": "different-team"},
            headers={"x-litellm-cli-poll-secret": poll_secret},
        )
        assert lite_poll.status_code == 400, lite_poll.text
        if case == "removed":
            gateway.post("/team/member_delete", {"team_id": default_team, "user_id": user_id})
        if case == "deleted":
            scenario.delete_team(default_team)
        token: Final = _device_code_grant(gateway, authorization.device_code)
        if case in {"removed", "deleted"}:
            assert token.status_code == 400 and token.json()["error"] == "invalid_grant", token.text
            return
        assert token.status_code == 200, token.text
        access: Final = _AccessToken.model_validate_json(token.content)
        assert (access.user_id, access.team_id) == (user_id, default_team)
        if case == "existing-member":
            with pytest.MonkeyPatch.context() as env:
                env.setenv("LITELLM_SALT_KEY", _TOKEN_SALT)
                claims: Final = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(access.access_token)
            assert claims is not None and claims.user_role == "internal_user"
        refresh: Final = gateway.client.post(
            "/claude_code_gateway/oauth/token",
            data={"grant_type": "refresh_token", "refresh_token": access.refresh_token},
        )
        assert refresh.status_code == 200, refresh.text
        refreshed: Final = _AccessToken.model_validate_json(refresh.content)
        assert (refreshed.user_id, refreshed.team_id) == (user_id, default_team)
        assert refreshed.refresh_token != access.refresh_token
        reply: Final = gateway.client.post(
            "/claude_code_gateway/v1/messages",
            json={**cc.claude_code_request("default-team-usage"), "model": model, "stream": False},
            headers={"authorization": f"Bearer {access.access_token}"},
        )
        assert reply.status_code == 200, reply.text
        assert _MESSAGE.validate_json(reply.content).id == message_id
        assert len(upstream.drain()) == 1
        spend: Final = eventually(
            lambda: gateway.rows('SELECT team_id FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (message_id,)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        assert spend == [{"team_id": default_team}]


@pytest.mark.timeout(300)
def test_gateway_login_lists_and_defaults_to_the_first_team_on_the_user_record_after_a_write_to_its_row(
    enabled_gateway: Gateway, identity_provider: Wire
) -> None:
    run_id: Final = uuid.uuid4().hex
    with enabled_gateway.scenario() as scenario:
        user_id: Final = scenario.user(user_id=_USER_ID, user_email=_USER_EMAIL, user_role="internal_user")
        first_team: Final = scenario.team(team_id=f"zeta-{run_id}")
        second_team: Final = scenario.team(team_id=f"alpha-{run_id}")
        for team_id in (first_team, second_team):
            enabled_gateway.post(
                "/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": user_id}}
            )
        enabled_gateway.post("/team/update", {"team_id": first_team, "metadata": {"updated_by_run": run_id}})
        assert enabled_gateway.rows('SELECT teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,)) == [
            {"teams": [first_team, second_team]}
        ]

        authorization_response: Final = enabled_gateway.client.post(
            "/claude_code_gateway/oauth/device_authorization", data={"client_id": _CLIENT_ID}
        )
        assert authorization_response.status_code == 200, authorization_response.text
        authorization: Final = _DeviceAuthorization.model_validate_json(authorization_response.content)
        verification: Final = enabled_gateway.client.get(authorization.verification_uri, follow_redirects=False)
        assert verification.status_code == 303, verification.text
        identity_provider_redirect: Final = enabled_gateway.client.get(
            verification.headers["location"], follow_redirects=False
        )
        assert identity_provider_redirect.status_code == 302, identity_provider_redirect.text
        callback: Final = enabled_gateway.client.get(
            identity_provider_redirect.headers["location"], follow_redirects=False
        )
        assert callback.status_code == 200, callback.text
        assert tuple(_TEAM_OPTION.findall(callback.text)) == (first_team, second_team), callback.text
        browser_token: Final = _BROWSER_TOKEN.search(callback.text)
        assert browser_token is not None, callback.text
        completion_without_a_pick: Final = enabled_gateway.client.post(
            f"/sso/cli/complete/{authorization.device_code.partition('.')[0]}",
            data={
                "user_code": authorization.user_code,
                "browser_complete_token": html.unescape(browser_token.group(1)),
            },
        )
        assert completion_without_a_pick.status_code == 200, completion_without_a_pick.text
        token_response: Final = _device_code_grant(enabled_gateway, authorization.device_code)
        assert token_response.status_code == 200, token_response.text
        token: Final = _AccessToken.model_validate_json(token_response.content)
        identity_provider.drain()

        assert (token.user_id, token.team_id) == (user_id, first_team)


@pytest.fixture(scope="module", params=[True, False], ids=["strict", "flag-off"])
def enrolling_gateway(
    identity_provider: Wire, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Iterator[tuple[Gateway, str, bool]]:
    strict: Final = request.param is True
    team_id: Final = f"integration-{uuid.uuid4().hex}"
    directory: Final = tmp_path_factory.mktemp("claude-code-gateway-org-team")
    for gateway in _enabled_gateway(
        identity_provider, directory, team_id, auto_enroll=True, strict_organization_membership=strict
    ):
        yield gateway, team_id, strict


@pytest.mark.timeout(300)
@pytest.mark.parametrize("existing_role", [None, "org_admin"], ids=["not-in-the-organization", "org-admin"])
def test_enrolling_into_an_organizations_team_adds_the_organization_membership_only_with_strict_membership_on(
    enrolling_gateway: tuple[Gateway, str, bool], identity_provider: Wire, existing_role: str | None
) -> None:
    gateway, team, strict = enrolling_gateway
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        scenario.team(team_id=team, organization_id=organization)
        scenario.user(user_id=_USER_ID, user_email=_USER_EMAIL, user_role="internal_user")
        if existing_role is not None:
            gateway.post(
                "/organization/member_add",
                {"organization_id": organization, "member": {"role": existing_role, "user_id": _USER_ID}},
            )

        start: Final = gateway.client.post("/claude_code_gateway/oauth/device_authorization")
        assert start.status_code == 200, start.text
        authorization: Final = _DeviceAuthorization.model_validate_json(start.content)
        browser: Final = gateway.client.get(authorization.verification_uri, follow_redirects=False)
        idp: Final = gateway.client.get(browser.headers["location"], follow_redirects=False)
        callback: Final = gateway.client.get(idp.headers["location"], follow_redirects=False)
        identity_provider.drain()

        assert callback.status_code == 200, callback.text
        assert gateway.rows('SELECT teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (_USER_ID,)) == [
            {"teams": [team]}
        ]
        expected_role: Final = existing_role or ("internal_user" if strict else None)
        assert gateway.rows(
            'SELECT user_role FROM "LiteLLM_OrganizationMembership" WHERE user_id = %s AND organization_id = %s',
            (_USER_ID, organization),
        ) == ([] if expected_role is None else [{"user_role": expected_role}])
