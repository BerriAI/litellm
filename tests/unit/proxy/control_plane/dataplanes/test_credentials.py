from typing import Final, cast

import httpx2 as httpx
import pytest
from starlette.datastructures import Headers

from litellm.exceptions import Timeout
from litellm.litellm_core_utils.oauth_token_exchange import OAuthTokenExchangeConfig, OAuthTokenExchangeError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.auth.impersonation import (
    IMPERSONATE_EMAIL_HEADER,
    IMPERSONATE_USER_HEADER,
    read_impersonation_request,
)
from litellm.proxy.control_plane.dataplanes.credentials import (
    Caller,
    CredentialChain,
    CredentialUnavailable,
    IssuedCredential,
    OidcTokenExchange,
    ServiceTokenImpersonation,
    http_token_exchanger,
)
from tests.unit.proxy.control_plane.dataplanes.conftest import caller, principal


async def _exchange(config: OAuthTokenExchangeConfig, subject_token: str) -> str:
    return f"exchanged({subject_token})->{config.audience}"


async def _failing_exchange(config: OAuthTokenExchangeConfig, subject_token: str) -> str:
    raise OAuthTokenExchangeError(status_code=401, message="nope")


@pytest.mark.asyncio
async def test_service_token_asserts_the_caller_in_impersonation_headers() -> None:
    issued: Final = await ServiceTokenImpersonation("sk-svc").headers(caller("session"))
    assert issued == IssuedCredential(
        "service_token",
        {"Authorization": "Bearer sk-svc", IMPERSONATE_USER_HEADER: "alice", IMPERSONATE_EMAIL_HEADER: "alice@x.test"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subject,email",
    [
        ("用户", "user@example.test"),
        ("alice", "élise@example.test"),
        ("用户", None),
        ("alice%20smith", "alice@example.test"),
    ],
)
async def test_impersonation_identities_survive_http_headers(subject: str, email: str | None) -> None:
    issued: Final = await ServiceTokenImpersonation("sk-svc").headers(
        Caller(principal("session", subject, email), "cp")
    )
    assert isinstance(issued, IssuedCredential)

    def respond(request: httpx.Request) -> httpx.Response:
        identity: Final = read_impersonation_request(Headers(headers=request.headers))
        assert identity is not None
        return httpx.Response(200, json={"subject": identity.user_id, "email": identity.email})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        response: Final = await client.get("https://dataplane.test/user/info", headers=issued.headers)
    assert response.json() == {"subject": subject, "email": email}


@pytest.mark.asyncio
async def test_master_key_caller_uses_the_service_token_as_itself() -> None:
    issued: Final = await ServiceTokenImpersonation("sk-svc").headers(caller("master_key"))
    assert isinstance(issued, IssuedCredential)
    assert dict(issued.headers) == {"Authorization": "Bearer sk-svc"}


@pytest.mark.asyncio
async def test_oidc_exchange_needs_an_idp_token(exchange_config: OAuthTokenExchangeConfig) -> None:
    result: Final = await OidcTokenExchange(exchange_config, _exchange).headers(caller("session"))
    assert isinstance(result, CredentialUnavailable) and result.kind == "oidc_exchange"
    assert "session" in result.reason


@pytest.mark.asyncio
async def test_oidc_exchange_trades_the_callers_bearer_for_a_dataplane_token(
    exchange_config: OAuthTokenExchangeConfig,
) -> None:
    issued: Final = await OidcTokenExchange(exchange_config, _exchange).headers(caller("oidc", "idp-token"))
    assert issued == IssuedCredential("oidc_exchange", {"Authorization": "Bearer exchanged(idp-token)->dp"})


@pytest.mark.asyncio
async def test_oidc_exchange_does_not_replay_a_secret_to_a_redirect_target(
    exchange_config: OAuthTokenExchangeConfig,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == exchange_config.token_endpoint
        return httpx.Response(307, headers={"Location": "https://redirect.test/token"})

    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond), follow_redirects=False)
    try:
        result: Final = await OidcTokenExchange(exchange_config, http_token_exchanger(handler, timeout=1.0)).headers(
            caller("oidc", "idp-secret")
        )
    finally:
        await handler.client.aclose()

    assert result == CredentialUnavailable("oidc_exchange", "token exchange failed with status 307")


@pytest.mark.asyncio
async def test_failed_exchange_is_a_value_with_the_idp_status(exchange_config: OAuthTokenExchangeConfig) -> None:
    result: Final = await OidcTokenExchange(exchange_config, _failing_exchange).headers(caller("oidc"))
    assert result == CredentialUnavailable("oidc_exchange", "token exchange failed with status 401")


@pytest.mark.asyncio
async def test_chain_falls_back_to_the_service_token_when_exchange_cannot_serve_the_caller(
    exchange_config: OAuthTokenExchangeConfig,
) -> None:
    chain: Final = CredentialChain((OidcTokenExchange(exchange_config, _exchange), ServiceTokenImpersonation("sk-svc")))
    assert chain.kinds == ("oidc_exchange", "service_token")
    via_session: Final = await chain.headers(caller("session"))
    via_oidc: Final = await chain.headers(caller("oidc"))
    assert isinstance(via_session, IssuedCredential) and via_session.kind == "service_token"
    assert isinstance(via_oidc, IssuedCredential) and via_oidc.kind == "oidc_exchange"


@pytest.mark.asyncio
async def test_chain_reports_every_failure_when_nothing_can_authenticate(
    exchange_config: OAuthTokenExchangeConfig,
) -> None:
    result: Final = await CredentialChain((OidcTokenExchange(exchange_config, _failing_exchange),)).headers(
        caller("oidc")
    )
    assert isinstance(result, CredentialUnavailable)
    assert result.reason == "oidc_exchange: token exchange failed with status 401"
    assert isinstance(await CredentialChain(()).headers(caller("oidc")), CredentialUnavailable)


class _TimingOutHandler:
    """Stands in for AsyncHTTPHandler, whose post raises litellm.Timeout instead of an httpx error."""

    async def post(self, url: str, *, data: dict[str, str], timeout: float) -> httpx.Response:
        raise Timeout("timed out", model=None, llm_provider="oidc")


@pytest.mark.asyncio
async def test_exchange_transport_timeout_is_a_credential_failure_not_a_crash(
    exchange_config: OAuthTokenExchangeConfig,
) -> None:
    exchanger: Final = http_token_exchanger(
        cast(AsyncHTTPHandler, _TimingOutHandler()),  # cast-ok: the handler protocol slice the exchange uses
        timeout=1.0,
    )
    result: Final = await OidcTokenExchange(exchange_config, exchanger).headers(caller("oidc"))
    assert result == CredentialUnavailable("oidc_exchange", "token exchange failed with status 502")
