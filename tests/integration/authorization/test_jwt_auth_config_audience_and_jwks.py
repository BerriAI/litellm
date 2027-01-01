import json
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from pydantic import JsonValue

from tests.integration._support import claude_code
from tests.integration._support.client import Gateway, Scenario, list_value, object_value, string_value
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

KEY_ID: Final = "entra-signing-key"
TENANT_ID: Final = "00000000-0000-4000-8000-00000000c0de"
CLIENT_ID: Final = "11111111-2222-4333-8444-555555555555"
ISSUER: Final = f"https://login.microsoftonline.com/{TENANT_ID}/v2.0"
JWT_ENVIRONMENT: Final = ("JWT_AUDIENCE", "JWT_PUBLIC_KEY_URL", "JWT_ISSUER")
ROUTES: Final = ("/v1/models", "/v1/chat/completions", "/v1/messages")
ANTHROPIC_MODEL: Final = "claude-opus-5-5"
ANTHROPIC_KEY: Final = "synthetic-anthropic-key"
ADMIN_TOOL_LIST_TIMEOUT_SECONDS: Final = 120


@dataclass(frozen=True, slots=True)
class Signer:
    key: rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey

    def jwks(self) -> Reply:
        algorithm: Final = (
            jwt.algorithms.RSAAlgorithm if isinstance(self.key, rsa.RSAPrivateKey) else jwt.algorithms.ECAlgorithm
        )
        public: Final = json.loads(algorithm.to_jwk(self.key.public_key()))
        return Reply(body=json.dumps({"keys": [{**public, "kid": KEY_ID}]}).encode())

    def token(self, audience: str, oid: str, *, issuer: str = ISSUER, email_domain: str = "example.com") -> str:
        now: Final = int(time.time())
        return jwt.encode(
            {
                "iss": issuer,
                "aud": audience,
                "tid": TENANT_ID,
                "oid": oid,
                "sub": f"pairwise-{oid}",
                "email": f"{oid}@{email_domain}",
                "ver": "2.0",
                "iat": now,
                "nbf": now,
                "exp": now + 300,
            },
            self.key,
            algorithm="RS256" if isinstance(self.key, rsa.RSAPrivateKey) else "ES256",
            headers={"kid": KEY_ID},
        )


def _signer() -> Signer:
    return Signer(rsa.generate_private_key(public_exponent=65537, key_size=2048))


@contextmanager
def _jwks_server(signer: Signer) -> Iterator[Wire]:
    def respond(request: Request) -> Reply:
        assert request.method == "GET", request
        return signer.jwks()

    with wire_server(respond) as served:
        yield replace(served, url=f"{served.url}/{uuid.uuid4().hex}")


@contextmanager
def _anthropic_server() -> Iterator[Wire]:
    def respond(request: Request) -> Reply:
        assert request.method == "POST" and request.target == "/v1/messages", request.target
        assert request.headers["x-api-key"] == ANTHROPIC_KEY, request.headers
        return Reply(
            body=claude_code.message_reply(
                f"msg_{uuid.uuid4().hex}",
                ANTHROPIC_MODEL,
                ({"type": "text", "text": "served"},),
                {"input_tokens": 5, "output_tokens": 1},
            )
        )

    with wire_server(respond) as served:
        yield served


@dataclass(frozen=True, slots=True)
class Models:
    chat: str
    messages: str
    anthropic: Wire

    @classmethod
    def registered(cls, scenario: Scenario, anthropic: Wire) -> "Models":
        return cls(
            chat=scenario.model(),
            messages=scenario.model(
                model=f"anthropic/{ANTHROPIC_MODEL}", api_base=anthropic.url, api_key=ANTHROPIC_KEY
            ),
            anthropic=anthropic,
        )


def _config(
    directory: Path,
    jwtauth: Mapping[str, JsonValue],
    *,
    header: str | None = None,
    general_settings: Mapping[str, JsonValue] = MappingProxyType({}),
) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / f"jwt-auth-{uuid.uuid4().hex}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "general_settings": {
                    **config["general_settings"],
                    **general_settings,
                    "enable_jwt_auth": True,
                    **(
                        {
                            "litellm_key_header_name": header,
                            "forward_client_headers_to_llm_api": True,
                            "forward_llm_provider_auth_headers": True,
                        }
                        if header is not None
                        else {}
                    ),
                    "litellm_jwtauth": {
                        "user_id_jwt_field": "oid",
                        "user_email_jwt_field": "email",
                        "user_id_upsert": True,
                        **jwtauth,
                    },
                },
            }
        )
    )
    return path


def _user_rows(gateway: Gateway, oid: str) -> list[dict[str, JsonValue]]:
    return gateway.rows('SELECT user_id, user_email FROM "LiteLLM_UserTable" WHERE user_id = %s', (oid,))


def _delete_user_if_present(scenario: Scenario, oid: str) -> None:
    if _user_rows(scenario.gateway, oid):
        scenario.delete_user(oid)


def _new_subject(scenario: Scenario) -> str:
    oid: Final = str(uuid.uuid4())
    scenario.cleanups.callback(_delete_user_if_present, scenario, oid)
    return oid


def _call(proxy: Gateway, route: str, models: Models, token: str) -> httpx.Response:
    if route == "/v1/models":
        return proxy.request("GET", route, key=token)
    messages: Final[list[JsonValue]] = [{"role": "user", "content": "config audience"}]
    if route == "/v1/messages":
        return proxy.request(
            "POST", route, {"model": models.messages, "max_tokens": 32, "messages": messages}, key=token
        )
    return proxy.request("POST", route, {"model": models.chat, "messages": messages}, key=token)


def _assert_served(response: httpx.Response, route: str, models: Models) -> None:
    assert response.status_code == 200, response.text
    body: Final = object_value(response.json())
    if route == "/v1/models":
        listed: Final = {string_value(object_value(entry)["id"]) for entry in list_value(body["data"])}
        assert {models.chat, models.messages} <= listed, body
    elif route == "/v1/messages":
        assert body["content"] == [{"type": "text", "text": "served"}], body
        assert len(models.anthropic.drain()) == 1, "the Anthropic upstream did not get exactly one request"
    else:
        assert string_value(object_value(object_value(list_value(body["choices"])[0])["message"])["content"]), body


def _assert_refused(proxy: Gateway, response: httpx.Response, oid: str) -> None:
    assert response.status_code == 401, response.text
    assert _user_rows(proxy, oid) == []


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    scenario: Scenario
    models: Models
    signer: Signer
    environment_signer: Signer
    environment_jwks: Wire


@contextmanager
def _rig(
    session_gateway: Gateway,
    directory: Path,
    *,
    config_keys: bool,
    environment_audience: str | None,
    environment_keys: str,
    header: str | None = None,
    general_settings: Mapping[str, JsonValue] = MappingProxyType({}),
    environment: Mapping[str, str] = MappingProxyType({}),
) -> Iterator[Rig]:
    signer: Final = _signer()
    environment_signer: Final = _signer()
    with (
        session_gateway.scenario() as scenario,
        _jwks_server(signer) as jwks,
        _jwks_server(environment_signer if environment_keys == "own" else signer) as environment_jwks,
        _anthropic_server() as anthropic,
    ):
        models: Final = Models.registered(scenario, anthropic)
        config: Final = _config(
            directory,
            {"public_key_url": jwks.url, "audience": CLIENT_ID} if config_keys else {},
            header=header,
            general_settings=general_settings,
        )
        overrides: Final = {
            **environment,
            **(
                {}
                if environment_audience is None
                else {"JWT_PUBLIC_KEY_URL": environment_jwks.url, "JWT_AUDIENCE": environment_audience}
            ),
        }
        with owned_proxy(
            session_gateway,
            directory,
            overrides,
            config=config,
            remove_environment=tuple(name for name in JWT_ENVIRONMENT if name not in overrides),
            workers=2,
        ) as proxy:
            yield Rig(proxy, scenario, models, signer, environment_signer, environment_jwks)


@pytest.fixture(scope="module")
def config_only(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with _rig(
        session_gateway,
        tmp_path_factory.mktemp("jwt-config-only"),
        config_keys=True,
        environment_audience=None,
        environment_keys="own",
    ) as rig:
        yield rig


@pytest.fixture(scope="module")
def config_and_environment(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with _rig(
        session_gateway,
        tmp_path_factory.mktemp("jwt-config-and-environment"),
        config_keys=True,
        environment_audience="environment-application",
        environment_keys="own",
    ) as rig:
        yield rig


@pytest.fixture(scope="module")
def environment_only(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with _rig(
        session_gateway,
        tmp_path_factory.mktemp("jwt-environment-only"),
        config_keys=False,
        environment_audience=CLIENT_ID,
        environment_keys="shared",
    ) as rig:
        yield rig


def _assert_served_and_upserted(rig: Rig, route: str, token_for: Callable[[str], str]) -> None:
    oid: Final = _new_subject(rig.scenario)

    response: Final = _call(rig.proxy, route, rig.models, token_for(oid))

    _assert_served(response, route, rig.models)
    assert _user_rows(rig.proxy, oid) == [{"user_id": oid, "user_email": f"{oid}@example.com"}]


def _assert_token_refused(rig: Rig, route: str, token_for: Callable[[str], str]) -> None:
    oid: Final = _new_subject(rig.scenario)

    response: Final = _call(rig.proxy, route, rig.models, token_for(oid))

    _assert_refused(rig.proxy, response, oid)


@pytest.mark.parametrize("route", ROUTES)
def test_config_audience_and_jwks_serve_a_token_for_that_audience(config_only: Rig, route: str) -> None:
    _assert_served_and_upserted(config_only, route, lambda oid: config_only.signer.token(CLIENT_ID, oid))


@pytest.mark.parametrize("route", ROUTES)
def test_config_audience_refuses_a_token_for_another_audience(config_only: Rig, route: str) -> None:
    _assert_token_refused(config_only, route, lambda oid: config_only.signer.token("another-application", oid))


@pytest.mark.parametrize("route", ROUTES)
def test_config_jwks_refuses_a_token_signed_by_another_key(config_only: Rig, route: str) -> None:
    _assert_token_refused(config_only, route, lambda oid: _signer().token(CLIENT_ID, oid))


@pytest.mark.parametrize("route", ROUTES)
def test_config_audience_and_jwks_win_over_the_environment(config_and_environment: Rig, route: str) -> None:
    _assert_served_and_upserted(
        config_and_environment, route, lambda oid: config_and_environment.signer.token(CLIENT_ID, oid)
    )


@pytest.mark.parametrize("route", ROUTES)
def test_environment_audience_and_jwks_are_ignored_when_config_sets_them(
    config_and_environment: Rig, route: str
) -> None:
    _assert_token_refused(
        config_and_environment,
        route,
        lambda oid: config_and_environment.environment_signer.token("environment-application", oid),
    )
    assert config_and_environment.environment_jwks.drain() == (), "the JWT_PUBLIC_KEY_URL endpoint was contacted"


@pytest.mark.parametrize("route", ROUTES)
def test_environment_audience_and_jwks_still_serve_without_config_keys(environment_only: Rig, route: str) -> None:
    _assert_served_and_upserted(environment_only, route, lambda oid: environment_only.signer.token(CLIENT_ID, oid))


@pytest.mark.parametrize("route", ROUTES)
def test_environment_audience_still_refuses_another_audience(environment_only: Rig, route: str) -> None:
    _assert_token_refused(
        environment_only, route, lambda oid: environment_only.signer.token("another-application", oid)
    )


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(("Cf-Access-Jwt-Assertion", "https://test.cloudflareaccess.com"), id="cloudflare-rs256"),
        pytest.param(("X-Goog-IAP-JWT-Assertion", "https://cloud.google.com/iap"), id="google-iap-es256"),
    ],
)
def iap_gateway(
    request: pytest.FixtureRequest, session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, Signer, Wire, str, str, str]]:
    header, issuer = request.param
    signer: Final = _signer() if header.startswith("Cf-") else Signer(ec.generate_private_key(ec.SECP256R1()))

    def respond(incoming: Request) -> Reply:
        if incoming.target == "/v1/chat/completions":
            return Reply(
                body=json.dumps(
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": "gpt-4o-mini",
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": "served"}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                    }
                ).encode()
            )
        if incoming.target.startswith("/v1/messages/count_tokens"):
            return Reply(body=b'{"input_tokens":17}')
        assert incoming.target == "/v1/messages", incoming.target
        return Reply(
            body=claude_code.message_reply(
                f"msg_{uuid.uuid4().hex}",
                ANTHROPIC_MODEL,
                ({"type": "text", "text": "served"},),
                {"input_tokens": 5, "output_tokens": 1},
            )
        )

    directory: Final = tmp_path_factory.mktemp("iap-jwt")
    with session_gateway.scenario() as scenario, _jwks_server(signer) as jwks, wire_server(respond) as anthropic:
        model: Final = scenario.model(model=f"anthropic/{ANTHROPIC_MODEL}", api_base=anthropic.url, api_key=None)
        scenario.model(name=f"{model}-openai", api_base=f"{anthropic.url}/v1")
        config: Final = _config(
            directory,
            {"issuers": [{"issuer": issuer, "jwks_url": jwks.url, "audience": CLIENT_ID}]},
            header=header,
            general_settings={"strip_user_id_affixes": [{"suffix": "_example"}]},
        )
        with owned_proxy(
            session_gateway,
            directory,
            {"ALLOWED_EMAIL_DOMAINS": "example.com", "LITELLM_CORS_ORIGINS": "*,https://allowed.example.test"},
            config=config,
            remove_environment=(*JWT_ENVIRONMENT, "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
            workers=2,
        ) as proxy:
            yield proxy, signer, anthropic, header, issuer, model


@pytest.mark.parametrize("route", ["/v1/messages", "/v1/messages/count_tokens"])
@pytest.mark.parametrize("prefix", ["", "Bearer "], ids=["raw", "bearer"])
def test_iap_jwt_auth_keeps_subscription_oauth_upstream(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str], route: str, prefix: str
) -> None:
    proxy, signer, anthropic, header, issuer, model = iap_gateway
    subscription: Final = "-".join(("sk", "ant", "oat", uuid.uuid4().hex))
    token: Final = signer.token(CLIENT_ID, str(uuid.uuid4()), issuer=issuer)
    response: Final = proxy.request(
        "POST",
        route,
        {
            "model": model,
            "messages": [{"role": "user", "content": f"Hello from behind an identity-aware proxy ({prefix or 'raw'})"}],
            **({"max_tokens": 32} if route == "/v1/messages" else {}),
        },
        key=subscription,
        headers={header: f"{prefix}{token}", "anthropic-version": "2023-06-01", "user-agent": "claude-code/2.0"},
    )

    assert response.status_code == 200, response.text
    requests: Final = anthropic.drain()
    assert len(requests) == 1, "the Anthropic upstream did not get exactly one request"
    (upstream,) = requests
    assert upstream.headers.get("authorization") == f"Bearer {subscription}", (
        "the upstream OAuth credential did not match"
    )
    assert header.lower() not in upstream.headers
    if route.endswith("/count_tokens"):
        assert object_value(response.json())["input_tokens"] == 17


def test_iap_sign_in_maps_dashboard_and_management_requests_to_the_same_user(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str],
) -> None:
    proxy, signer, _, header, issuer, _ = iap_gateway
    user_id: Final = str(uuid.uuid4())
    assertion: Final = signer.token(CLIENT_ID, user_id, issuer=issuer)
    headers: Final = {header: assertion, "Origin": str(proxy.client.base_url).rstrip("/")}
    config: Final = proxy.client.get("/.well-known/litellm-ui-config", headers=headers)
    assert object_value(config.json())["auto_redirect_to_sso"] is True

    with httpx.Client(base_url=str(proxy.client.base_url)) as browser:
        login: Final = browser.get("/sso/key/generate", headers=headers, follow_redirects=False)
        assert login.status_code == 303, login.text
        assert login.headers["location"].endswith("/ui?login=success")
        cookie: Final = login.cookies["token"]
        session: Final = jwt.decode(cookie, proxy.key, algorithms=["HS256"])
        assert session["user_id"] == user_id
        assert session["login_method"] == "iap"
        assert assertion not in json.dumps(session)

        dashboard_headers: Final = {session["auth_header_name"]: f"Bearer {session['key']}"}
        current_user: Final = browser.get("/management/v1/users/me", headers={**dashboard_headers, **headers})
        assert current_user.status_code == 200, current_user.text
        assert object_value(current_user.json())["user_id"] == user_id
        assert browser.get("/management/v1/users/me", headers=dashboard_headers).status_code == 401

        info: Final = browser.get("/user/info", headers={**headers, "Authorization": f"Bearer {uuid.uuid4().hex}"})
        assert info.status_code == 200, info.text
        assert object_value(info.json())["user_id"] == user_id
        assert browser.get("/user/info").status_code == 401

        invalid: Final = signer.token("other-app", user_id, issuer=issuer)
        rejected: Final = browser.get("/sso/key/generate", headers={header: invalid})
        assert rejected.status_code == 401, rejected.text
        assert "set-cookie" not in rejected.headers


def test_iap_sign_in_as_an_affixed_id_signs_in_as_the_user_the_rule_maps_it_to(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str],
) -> None:
    proxy, signer, _, header, issuer, _ = iap_gateway
    user_id: Final = str(uuid.uuid4())
    assertion: Final = signer.token(CLIENT_ID, f"{user_id}_example", issuer=issuer)

    with httpx.Client(base_url=str(proxy.client.base_url)) as browser:
        login: Final = browser.get("/sso/key/generate", headers={header: assertion}, follow_redirects=False)

    assert login.status_code == 303, login.text
    session: Final = jwt.decode(login.cookies["token"], proxy.key, algorithms=["HS256"])
    assert (session["user_id"], _user_rows(proxy, f"{user_id}_example")) == (user_id, [])


@pytest.mark.parametrize(
    ("return_to", "location"),
    [
        ("/ui/users?view=details", "/ui/users?view=details"),
        ("https://untrusted.example.test/authorize", "/ui?login=success"),
    ],
)
def test_iap_dashboard_login_validates_and_preserves_return_to(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str],
    return_to: str,
    location: str,
) -> None:
    proxy, signer, _, header, issuer, _ = iap_gateway
    assertion: Final = signer.token(CLIENT_ID, str(uuid.uuid4()), issuer=issuer)
    response: Final = proxy.client.get(
        "/sso/key/generate", params={"return_to": return_to}, headers={header: assertion}, follow_redirects=False
    )
    assert response.status_code == 303, response.text
    assert response.headers["location"].endswith(location)


@pytest.fixture(scope="module")
def mcp_authorization_jwt(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with _rig(
        session_gateway,
        tmp_path_factory.mktemp("mcp-authorization-jwt"),
        config_keys=True,
        environment_audience=None,
        environment_keys="own",
        header="Authorization",
    ) as rig:
        yield rig


@pytest.fixture(scope="module")
def admin_mcp_jwt(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with _rig(
        session_gateway,
        tmp_path_factory.mktemp("admin-mcp-jwt"),
        config_keys=True,
        environment_audience=None,
        environment_keys="own",
        general_settings={"strip_user_id_affixes": [{"suffix": "_example"}]},
        environment={"LITELLM_ENABLE_ADMIN_MCP": "true"},
    ) as rig:
        yield rig


@pytest.mark.parametrize(
    ("sent_as_active", "status"), [(True, 200), (False, 401)], ids=["sent_as_active", "sent_as_deactivated"]
)
def test_admin_mcp_refuses_a_jwt_sent_as_an_affixed_id_that_scim_deactivated(
    admin_mcp_jwt: Rig, sent_as_active: bool, status: int
) -> None:
    rig: Final = admin_mcp_jwt
    user: Final = rig.scenario.user(user_role="proxy_admin")
    sent_as: Final = rig.scenario.user(user_id=f"{user}_example", metadata={"scim_active": sent_as_active})
    listed: Final = rig.proxy.client.post(
        "/admin/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={
            "Authorization": f"Bearer {rig.signer.token(CLIENT_ID, sent_as)}",
            "Accept": "application/json, text/event-stream",
        },
        timeout=ADMIN_TOOL_LIST_TIMEOUT_SECONDS,
    )
    assert listed.status_code == status, listed.text[:500]


@pytest.mark.parametrize("route", ["/mcp", "/mcp-rest/tools/list"])
def test_mcp_accepts_existing_bearer_jwt_with_configured_authorization(mcp_authorization_jwt: Rig, route: str) -> None:
    rig: Final = mcp_authorization_jwt
    user: Final = _new_subject(rig.scenario)
    token: Final = rig.signer.token(CLIENT_ID, user)
    headers: Final = {"Authorization": f"Bearer {token}", "Origin": "https://untrusted.example.test"}
    response: Final = (
        rig.proxy.client.post(
            route,
            headers={**headers, "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )
        if route == "/mcp"
        else rig.proxy.client.get(route, headers=headers)
    )
    assert response.status_code == 200, response.text
    assert _user_rows(rig.proxy, user) == [{"user_id": user, "user_email": f"{user}@example.com"}]


def test_mcp_does_not_parse_a_raw_jwt_in_the_configured_header(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str],
) -> None:
    proxy, signer, _, header, issuer, _ = iap_gateway
    assertion: Final = signer.token(CLIENT_ID, str(uuid.uuid4()), issuer=issuer)
    response: Final = proxy.client.get("/v1/mcp/server", headers={header: assertion})
    assert response.status_code == 401, response.text


def test_mcp_does_not_accept_an_iap_dashboard_session(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str],
) -> None:
    proxy, signer, _, header, issuer, _ = iap_gateway
    user: Final = str(uuid.uuid4())
    assertion: Final = signer.token(CLIENT_ID, user, issuer=issuer)
    redirect: Final = "http://127.0.0.1:47000/callback"
    form: Final = {"api_key": uuid.uuid4().hex, "redirect_uri": redirect, "code_challenge": uuid.uuid4().hex}
    with httpx.Client(base_url=str(proxy.client.base_url), follow_redirects=False) as browser:
        login: Final = browser.get("/sso/key/generate", headers={header: assertion})
        assert login.status_code == 303, login.text
        for rejected_headers in ({}, {header: assertion}):
            rejected: Final = browser.post("/v1/mcp/oauth/authorize", data=form, headers=rejected_headers)
            assert rejected.status_code == 401, rejected.text


@pytest.mark.parametrize(
    ("browser_headers", "expected_status"),
    [
        ({"Origin": "https://untrusted.example.test"}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Origin": "https://allowed.example.test", "Sec-Fetch-Site": "cross-site"}, 200),
        ({}, 200),
    ],
    ids=["untrusted-origin", "cross-site-without-origin", "allowlisted-origin", "no-browser-headers"],
)
def test_iap_http_origin_policy(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str],
    browser_headers: dict[str, str],
    expected_status: int,
) -> None:
    proxy, signer, _, header, issuer, _ = iap_gateway
    assertion: Final = signer.token(CLIENT_ID, str(uuid.uuid4()), issuer=issuer)
    response: Final = proxy.client.get("/user/info", headers={header: assertion, **browser_headers})
    assert response.status_code == expected_status, response.text


def test_iap_dashboard_login_refuses_an_email_outside_the_allowed_domains(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str],
) -> None:
    proxy, signer, _, header, issuer, _ = iap_gateway
    assertion: Final = signer.token(CLIENT_ID, str(uuid.uuid4()), issuer=issuer, email_domain="other.example")
    response: Final = proxy.client.get("/sso/key/generate", headers={header: assertion}, follow_redirects=False)
    assert response.status_code == 401, response.text
    assert "not an allowed email domain" in response.text
    assert "set-cookie" not in response.headers


def test_iap_jwt_authenticates_non_anthropic_inference(
    iap_gateway: tuple[Gateway, Signer, Wire, str, str, str],
) -> None:
    proxy, signer, upstream, header, issuer, model = iap_gateway
    assertion: Final = signer.token(CLIENT_ID, str(uuid.uuid4()), issuer=issuer)
    provider_key: Final = uuid.uuid4().hex
    response: Final = proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": f"{model}-openai", "messages": [{"role": "user", "content": "Hello"}]},
        key=uuid.uuid4().hex,
        headers={header: assertion, "x-api-key": provider_key},
    )
    assert response.status_code == 200, response.text
    (request,) = upstream.drain()
    assert header.lower() not in request.headers
    assert request.headers["authorization"] == f"Bearer {provider_key}"


def test_iap_user_can_read_own_key_info(iap_gateway: tuple[Gateway, Signer, Wire, str, str, str]) -> None:
    proxy, signer, _, header, issuer, _ = iap_gateway
    with proxy.scenario() as scenario:
        user_id: Final = scenario.user()
        key: Final = scenario.key(user_id=user_id)
        response: Final = proxy.request(
            "GET",
            "/key/info",
            params={"key": sha256(key.encode()).hexdigest()},
            headers={header: signer.token(CLIENT_ID, user_id, issuer=issuer)},
            key=uuid.uuid4().hex,
        )
        assert response.status_code == 200, response.text
        assert object_value(object_value(response.json())["info"])["user_id"] == user_id
