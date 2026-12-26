"""Renew the stored SSO identity assertion so an ID-JAG agent outlives one id_token.

The ``oauth2_id_jag`` arm asserts the id_token captured at the user's last interactive sign-in, so
without renewal an agent holding a brokered LiteLLM key can act for that user only until that token's
``exp``, typically an hour, and the sole recovery is another interactive login. The assertion already
carries the IdP refresh token beside it; this module is what redeems it.

``RefreshingSSOAssertionStore`` wraps any ``SSOAssertionStore`` and satisfies the same protocol, so
the egress arm is unchanged: it still reads one assertion and still judges expiry itself. Renewal is
lazy (only a read that finds a near-expiry assertion triggers one, so IdP traffic tracks actual use,
not the size of the user table) and single-flighted per user through the same ``RefreshCoordinator``
the ``authorization_code`` arm uses, because an IdP that rotates refresh tokens treats two concurrent
redemptions of one token as replay and can revoke the whole grant chain.

The refresh is redeemed against the SSO client the login itself used, resolved in the same order
the login callback dispatches (Google, then Microsoft, then generic OIDC, from the client ids the
proxy reconciles from the stored SSO row into the process environment at startup), authenticated the
way that login authenticated: the Google and Microsoft logins and the non-PKCE generic path send
HTTP Basic, while the PKCE generic path sends the credentials in the body when
``GENERIC_INCLUDE_CLIENT_ID`` is set, and an IdP application may accept only one of the two. An
assertion can only exist if that client minted it, so no other client could redeem its refresh
token, and no other method is known to be accepted. A login whose authorization request never asked
for a refresh token captures none at all: the Google and Microsoft logins ask (``access_type=offline``,
``offline_access``) only while an ``oauth2_id_jag`` server exists, and generic OIDC asks only when
``GENERIC_SCOPE`` carries ``offline_access``, which is why that miss names the cause rather than
failing silently.

Failures are values internally (``Result[_, RefreshFailure]``). At the store boundary they collapse
onto the protocol's existing two-outcome contract: a refusal returns the expired assertion unchanged
so the reader's own guard challenges the user to sign in again, while a transient IdP failure raises
``AssertionStoreUnavailable`` so the reader answers 503 instead of blaming the user for an outage.

One ambiguity remains under Redis-coordinated renewal across replicas. A cross-replica loser that
finds the row still expiring after the holder finished cannot tell a refused refresh from a renewal
that could not be recorded. Redeeming itself could consume a refresh token the holder may already
have rotated, so it answers retryable 503 rather than guessing a sign-in challenge. The next
uncontended read settles the outcome itself: a refusal challenges, and a successful refresh persists.
If the holder rotated the token but its write failed, that rotation is lost and the next uncontended
read's refusal challenges, which is the only honest answer because the rotated token was never
recorded. On the refusal path, the loser pays for one retry before that challenge.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final, Literal, Protocol

import httpx
from pydantic import SecretStr, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import Timeout
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # litellm http handler is untyped
)
from litellm.proxy.mcp_server.auth.token_endpoint_auth import (
    build_token_endpoint_client_auth,
)
from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import (
    InProcessRefreshCoordinator,
    RefreshCoordinator,
)
from litellm.proxy.mcp_server.outbound_credentials.result import (
    Error,
    Ok,
    Result,
)
from litellm.proxy.mcp_server.outbound_credentials.runtime_refresh_coordinator import (
    runtime_refresh_coordinator,
)
from litellm.proxy.mcp_server.outbound_credentials.sso_assertion_store import (
    AssertionStoreUnavailable,
    DbSSOAssertionStore,
    SSOAssertionStore,
    SSOIdentityAssertion,
    assertion_expired,
    assertion_from_sso_login,
    carry_exchanged_refresh_token,
    fetch_sso_identity_assertion,
    is_saml_assertion,
    persist_sso_identity_assertion,
)
from litellm.secret_managers.main import async_get_secret_str_with_env_fallback, get_secret_str_with_env_fallback
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.mcp import MCPTokenEndpointAuthMethod

_BODY_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(dict[str, object])

_REFRESH_GRANT_TYPE: Final = "refresh_token"
# The lock namespace for the one assertion row a user has; the sibling arm keys the same lock by
# server_id, and no server_id can collide with this literal.
_SINGLE_FLIGHT_KEY: Final = "sso_identity_assertion"
# Renew this far ahead of ``exp`` so a token that would die between resolution and the second leg of
# the exchange is replaced first. Matches the sibling per-user token store's skew.
_DEFAULT_EXPIRY_SKEW_SECONDS: Final = 60.0
# Where fastapi-sso's Google login redeemed the authorization code, read from Google's discovery
# document; Microsoft's mirrors ``CustomMicrosoftSSO``, override first, tenant template second.
_GOOGLE_TOKEN_ENDPOINT: Final = "https://oauth2.googleapis.com/token"
_MICROSOFT_TOKEN_ENDPOINT_TEMPLATE: Final = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"


class AssertionRead(Protocol):
    """Reads the user's stored assertion row."""

    async def __call__(self, user_id: str) -> SSOIdentityAssertion | None: ...


class AssertionWrite(Protocol):
    """Replaces the user's stored assertion row."""

    async def __call__(self, user_id: str, assertion: SSOIdentityAssertion) -> None: ...


class CoordinatorFactory(Protocol):
    """Builds the cross-replica coordinator, or ``None`` when there is no shared lock to build on."""

    def __call__(self) -> RefreshCoordinator[None] | None: ...


def _runtime_none_coordinator() -> RefreshCoordinator[None] | None:
    return runtime_refresh_coordinator()


class FormPost(Protocol):
    """POSTs an OAuth form and hands back the raw response."""

    async def __call__(
        self, url: str, form: Mapping[str, str], headers: Mapping[str, str]
    ) -> httpx.Response | None: ...


@dataclass(frozen=True, slots=True)
class SSOClientConfig:
    """The SSO client credentials a refresh_token grant has to authenticate as, and how."""

    token_endpoint: str
    client_id: str
    client_secret: SecretStr
    auth_method: MCPTokenEndpointAuthMethod


def sso_client_config(env: Mapping[str, str]) -> SSOClientConfig | None:
    """The configured SSO client the login used, or ``None`` when the deployment has none.

    Read from the process environment because that is where the login callback reads it and where
    the proxy materializes the stored ``sso_config`` row at startup, and resolved in the callback's
    own order (``GOOGLE_CLIENT_ID``, then ``MICROSOFT_CLIENT_ID``, then ``GENERIC_CLIENT_ID``, each
    selecting its branch when set at all), so this is the same client that minted the assertion: a
    deployment carrying both a Google and a generic client signed the user in through Google. ``None``
    is an ordinary state, not an error: a deployment signing in through a provider that captures no
    assertion has nothing here to renew, and a client with no secret is not a confidential client
    that could redeem one.

    ``auth_method`` follows how each login authenticated at the token endpoint. The Google and
    Microsoft logins (fastapi-sso) and the non-PKCE generic path send HTTP Basic, while the PKCE
    generic path puts the credentials in the body when ``GENERIC_INCLUDE_CLIENT_ID`` is set. A
    constant here would authenticate the renewal differently from the sign-in that produced the
    refresh token and 401 against an IdP application registered for only one of the two.
    """
    if env.get("GOOGLE_CLIENT_ID") is not None:
        return _confidential_client(
            _GOOGLE_TOKEN_ENDPOINT, env.get("GOOGLE_CLIENT_ID"), env.get("GOOGLE_CLIENT_SECRET"), "client_secret_basic"
        )
    if env.get("MICROSOFT_CLIENT_ID") is not None:
        tenant: Final = env.get("MICROSOFT_TENANT")
        microsoft_client_secret: Final = (
            get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET", env=env)
            if env is os.environ
            else env.get("MICROSOFT_CLIENT_SECRET")
        )
        return _confidential_client(
            env.get("MICROSOFT_TOKEN_ENDPOINT")
            or (_MICROSOFT_TOKEN_ENDPOINT_TEMPLATE.format(tenant=tenant) if tenant else None),
            env.get("MICROSOFT_CLIENT_ID"),
            microsoft_client_secret,
            "client_secret_basic",
        )
    includes_client_id: Final = env.get("GENERIC_INCLUDE_CLIENT_ID", "false").lower() == "true"
    return _confidential_client(
        env.get("GENERIC_TOKEN_ENDPOINT"),
        env.get("GENERIC_CLIENT_ID"),
        env.get("GENERIC_CLIENT_SECRET"),
        "client_secret_post" if includes_client_id else "client_secret_basic",
    )


async def async_sso_client_config(env: Mapping[str, str]) -> SSOClientConfig | None:
    """Async counterpart to ``sso_client_config`` using async secret manager reads."""
    if env.get("GOOGLE_CLIENT_ID") is not None:
        return _confidential_client(
            _GOOGLE_TOKEN_ENDPOINT, env.get("GOOGLE_CLIENT_ID"), env.get("GOOGLE_CLIENT_SECRET"), "client_secret_basic"
        )
    if env.get("MICROSOFT_CLIENT_ID") is not None:
        tenant: Final = env.get("MICROSOFT_TENANT")
        microsoft_client_secret: Final = (
            await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET", env=env)
            if env is os.environ
            else env.get("MICROSOFT_CLIENT_SECRET")
        )
        return _confidential_client(
            env.get("MICROSOFT_TOKEN_ENDPOINT")
            or (_MICROSOFT_TOKEN_ENDPOINT_TEMPLATE.format(tenant=tenant) if tenant else None),
            env.get("MICROSOFT_CLIENT_ID"),
            microsoft_client_secret,
            "client_secret_basic",
        )
    includes_client_id: Final = env.get("GENERIC_INCLUDE_CLIENT_ID", "false").lower() == "true"
    return _confidential_client(
        env.get("GENERIC_TOKEN_ENDPOINT"),
        env.get("GENERIC_CLIENT_ID"),
        env.get("GENERIC_CLIENT_SECRET"),
        "client_secret_post" if includes_client_id else "client_secret_basic",
    )


def _confidential_client(
    token_endpoint: str | None,
    client_id: str | None,
    client_secret: str | None,
    auth_method: MCPTokenEndpointAuthMethod,
) -> SSOClientConfig | None:
    if not token_endpoint or not client_id or not client_secret:
        return None
    return SSOClientConfig(
        token_endpoint=token_endpoint,
        client_id=client_id,
        client_secret=SecretStr(client_secret),
        auth_method=auth_method,
    )


@dataclass(frozen=True, slots=True)
class RefreshFailure:
    """Why a renewal produced nothing, split by what the caller can do about it.

    ``rejected`` is settled: this refresh token will never work again, so the user has to sign in.
    ``unavailable`` is transient: the same attempt may succeed in a minute, so telling the user to
    sign in again would be a lie about whose problem it is. Both arms carry the same payload, so
    this is a ``Literal`` discriminant rather than a ``tagged_union``; consumers still ``match`` on
    ``kind`` with an ``assert_never`` tail.
    """

    kind: Literal["rejected", "unavailable"]
    detail: str

    @staticmethod
    def of_rejected(detail: str) -> RefreshFailure:
        return RefreshFailure(kind="rejected", detail=detail)

    @staticmethod
    def of_unavailable(detail: str) -> RefreshFailure:
        return RefreshFailure(kind="unavailable", detail=detail)


class TokenEndpointTransport(Protocol):
    """One form POST to the IdP token endpoint, with the refusal/outage split preserved.

    That split is the whole reason this is not the resolver's ``TokenEndpointClient``: that
    collaborator maps every non-2xx to ``upstream_unavailable``, which is right for an exchange leg
    and wrong here, where a 400 ``invalid_grant`` means the stored refresh token is dead and the user
    must act.
    """

    async def post(
        self, url: str, form: Mapping[str, str], headers: Mapping[str, str]
    ) -> Result[Mapping[str, object], RefreshFailure]: ...


async def post_form(url: str, form: Mapping[str, str], headers: Mapping[str, str]) -> httpx.Response | None:
    # litellm's httpx handler is only partially typed; nothing but the response object crosses back,
    # and the transport below validates its body, so the untyped boundary is contained here.
    client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.MCP)  # pyright: ignore[reportUnknownVariableType]  # litellm http handler is untyped
    return await client.post(url, data=form, headers=headers)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportReturnType,reportArgumentType]  # litellm http handler is untyped and its stub narrows data=/headers= to dict, which httpx itself does not require


class HttpxTokenEndpointTransport:
    """The live transport. 4xx is the IdP refusing this grant; anything else is an outage.

    The POST itself is injected so that split, which decides whether the user is challenged or told
    to wait, is testable without a live IdP.
    """

    def __init__(self, post: FormPost = post_form) -> None:
        self._post = post

    async def post(
        self, url: str, form: Mapping[str, str], headers: Mapping[str, str]
    ) -> Result[Mapping[str, object], RefreshFailure]:
        try:
            response: Final = await self._post(url, form, headers)
            if response is None:
                return Error(RefreshFailure.of_unavailable("the IdP token endpoint returned no response"))
            response.raise_for_status()
            body: Final = _BODY_ADAPTER.validate_python(response.json())  # pyright: ignore[reportAny]  # untyped JSON; the adapter is the type gate
        except httpx.HTTPStatusError as exc:
            status: Final = exc.response.status_code
            if 400 <= status < 500:
                return Error(RefreshFailure.of_rejected(f"the IdP refused the refresh with status {status}"))
            return Error(RefreshFailure.of_unavailable(f"the IdP token endpoint answered with status {status}"))
        except (httpx.RequestError, Timeout) as exc:
            return Error(RefreshFailure.of_unavailable(f"the IdP token endpoint is unreachable ({type(exc).__name__})"))
        except json.JSONDecodeError:
            return Error(RefreshFailure.of_unavailable("the IdP token endpoint returned a non-JSON response"))
        except ValidationError:
            return Error(RefreshFailure.of_unavailable("the IdP token endpoint returned a non-object response"))
        return Ok(body)


class SSOAssertionRefresher:
    """Redeems the stored refresh token for a current id_token and writes the rotation back.

    Collaborators are injected so the orchestration, the untyped response parsing and the
    write-back race are all testable without an IdP or a database.
    """

    def __init__(
        self,
        transport: TokenEndpointTransport,
        *,
        client_config: Callable[[], SSOClientConfig | None] | None = None,
        read: AssertionRead = fetch_sso_identity_assertion,
        write: AssertionWrite = persist_sso_identity_assertion,
    ) -> None:
        self._transport = transport
        self._client_config = client_config
        self._read = read
        self._write = write

    async def refresh(
        self, user_id: str, assertion: SSOIdentityAssertion
    ) -> Result[SSOIdentityAssertion, RefreshFailure]:
        if is_saml_assertion(assertion):
            verbose_proxy_logger.warning(
                "ID-JAG: the stored SAML assertion for user_id=%s has reached its NotOnOrAfter. A SAML assertion "
                "cannot be renewed, so the user has to sign in through SAML SSO again.",
                user_id,
            )
            return Error(RefreshFailure.of_rejected("a SAML assertion cannot be renewed; sign in again"))
        if assertion.refresh_token is None:
            verbose_proxy_logger.warning(
                "ID-JAG: the stored IdP identity assertion for user_id=%s has expired and no refresh token was "
                "captured with it, so it cannot be renewed without another interactive sign-in. Google and Microsoft "
                "logins ask for one once an oauth2_id_jag MCP server is registered, so a user who signed in before "
                "that has to sign in again. Generic OIDC asks only with 'offline_access' in GENERIC_SCOPE.",
                user_id,
            )
            return Error(RefreshFailure.of_rejected("no refresh token was captured at sign-in"))
        config: Final = (
            await async_sso_client_config(os.environ) if self._client_config is None else self._client_config()
        )
        if config is None:
            verbose_proxy_logger.warning(
                "ID-JAG: the stored IdP identity assertion for user_id=%s has expired and cannot be renewed "
                "because the active SSO provider has no confidential client configured (GOOGLE_CLIENT_ID and "
                "GOOGLE_CLIENT_SECRET, MICROSOFT_CLIENT_ID with MICROSOFT_CLIENT_SECRET and MICROSOFT_TENANT, or "
                "GENERIC_TOKEN_ENDPOINT with GENERIC_CLIENT_ID and GENERIC_CLIENT_SECRET).",
                user_id,
            )
            return Error(RefreshFailure.of_rejected("the SSO client is not configured"))

        carried_refresh_token: Final = assertion.refresh_token.get_secret_value()
        # Whichever method the SSO login used for this client, since that is the one the IdP
        # application is known to accept: an assertion only exists to renew because a sign-in already
        # authenticated this client that way.
        client_auth: Final = build_token_endpoint_client_auth(
            auth_method=config.auth_method,
            client_id=config.client_id,
            client_secret=config.client_secret.get_secret_value(),
        )
        form: Final = {
            "grant_type": _REFRESH_GRANT_TYPE,
            "refresh_token": carried_refresh_token,
            **client_auth.body,
        }
        match await self._transport.post(config.token_endpoint, form, client_auth.headers):
            case Error(failure):
                return Error(failure)
            case Ok(body):
                return await self._renewed_from(user_id, assertion, body, carried_refresh_token)

    async def _renewed_from(
        self,
        user_id: str,
        previous: SSOIdentityAssertion,
        body: Mapping[str, object],
        carried_refresh_token: str,
    ) -> Result[SSOIdentityAssertion, RefreshFailure]:
        """The renewed assertion, built by the same validator the login path uses.

        A rotated refresh token replaces the stored one; an omitted one carries forward, since an
        IdP that does not rotate expects the original to keep working.
        """
        rotated: Final = body.get("refresh_token")
        renewed: Final = assertion_from_sso_login(
            body.get("id_token"),
            rotated if isinstance(rotated, str) and rotated else carried_refresh_token,
        )
        if renewed is None:
            verbose_proxy_logger.warning(
                "ID-JAG: the IdP accepted the refresh for user_id=%s but returned no usable id_token, so there "
                "is nothing to assert upstream. The SSO client's grant needs the 'openid' scope for the token "
                "endpoint to return one on a refresh.",
                user_id,
            )
            return Error(RefreshFailure.of_rejected("the IdP's refresh response carried no usable id_token"))
        carried: Final = carry_exchanged_refresh_token(previous, renewed)
        failure: Final = await self._store_renewal(user_id, previous, carried)
        if failure is not None:
            return Error(failure)
        return Ok(carried)

    async def _store_renewal(
        self, user_id: str, previous: SSOIdentityAssertion, renewed: SSOIdentityAssertion
    ) -> RefreshFailure | None:
        """Write the renewal back, unless the row moved on while this renewal was in flight.

        The row is one per user and last-write-wins, so an interactive sign-in landing mid-renewal
        would otherwise be overwritten with a refresh token the IdP has already rotated away, costing
        that user a sign-in later. Comparing against the id_token this renewal started from is what
        detects that; skipping is safe because the newer row is the one the reader wants anyway. A row
        that is gone went with its deleted user, and writing it back would hand it to the next holder
        of that user_id.

        A failed write is transient, not settled. The store, not this return value, is what every
        caller reads, so a renewal that could not be recorded is a renewal nobody will see; saying so
        keeps a database problem answering 503 rather than telling the user to sign in again over it.
        """
        try:
            current: Final = await self._read(user_id)
            if current is None:
                return None
            if current.id_token.get_secret_value() != previous.id_token.get_secret_value():
                verbose_proxy_logger.info(
                    "ID-JAG: a newer IdP identity assertion for user_id=%s was stored while this renewal was in "
                    "flight; keeping the stored one.",
                    user_id,
                )
                return None
            await self._write(user_id, renewed)
        except Exception as exc:  # noqa: BLE001  # any storage failure is transient here, never the user's fault
            verbose_proxy_logger.warning(
                "ID-JAG: could not persist the renewed IdP identity assertion for user_id=%s, so the rotated "
                "refresh token is lost and this user will have to sign in again once the renewed token expires: %s",
                user_id,
                exc,
            )
            return RefreshFailure.of_unavailable("the renewed IdP identity assertion could not be persisted")
        return None


class RefreshingSSOAssertionStore:
    """An ``SSOAssertionStore`` that renews a near-expiry assertion before handing it back.

    Reads the inner store; an assertion still comfortably inside its lifetime is returned untouched,
    so the common path costs exactly what it did before. Otherwise one renewal runs per user through
    the injected ``RefreshCoordinator`` and every caller then re-reads the inner store, which is the
    authority: the winner's write is what they all observe, and a renewal the write-back guard
    skipped yields the newer assertion that displaced it rather than a private copy.

    A refusal leaves the expired assertion in place for the reader's own guard to reject, so the user
    sees the same sign-in-again challenge as before this store existed. A transient IdP failure
    raises ``AssertionStoreUnavailable``, the protocol's existing signal for "this is not the user's
    fault"; concurrent in-process callers share that outcome, while a cross-replica loser answers 503
    when its re-read still finds the row expiring. On the refusal path that costs the loser one retry,
    which then challenges. If the holder rotated the token but its write failed, the rotation is lost
    and the next uncontended read's refusal challenges, the only honest answer because that token was
    never recorded.
    """

    def __init__(
        self,
        inner: SSOAssertionStore,
        refresher: SSOAssertionRefresher,
        *,
        fresh_read: AssertionRead,
        coordinator_factory: CoordinatorFactory = _runtime_none_coordinator,
        expiry_skew_seconds: float = _DEFAULT_EXPIRY_SKEW_SECONDS,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._inner = inner
        self._refresher = refresher
        self._fresh_read = fresh_read
        self._coordinator_factory = coordinator_factory
        self._in_process_coordinator: InProcessRefreshCoordinator[None] = InProcessRefreshCoordinator()
        self._distributed_coordinator: RefreshCoordinator[None] | None = None
        self._skew = timedelta(seconds=expiry_skew_seconds)
        self._clock = clock

    async def fetch_stored(self, user_id: str) -> SSOIdentityAssertion | None:
        return await self._inner.fetch(user_id)

    async def fetch(self, user_id: str) -> SSOIdentityAssertion | None:
        assertion: Final = await self._inner.fetch(user_id)
        if assertion is None or is_saml_assertion(assertion) or not self._expiring(assertion):
            return assertion
        await self._coordinator().run(
            user_id,
            _SINGLE_FLIGHT_KEY,
            refresh=lambda: self._renew(user_id),
            reread=lambda: self._reread_renewed(user_id),
        )
        return await self._fresh_read(user_id)

    def _expiring(self, assertion: SSOIdentityAssertion | None) -> bool:
        return assertion is not None and assertion_expired(assertion, self._clock() + self._skew)

    def _coordinator(self) -> RefreshCoordinator[None]:
        """The cross-replica coordinator once Redis is reachable, else the in-process one.

        Built on first use and kept, because the proxy's Redis client is not wired at import time;
        retried while it is absent so a proxy that gains Redis later stops electing per-worker.
        """
        if self._distributed_coordinator is None:
            self._distributed_coordinator = self._coordinator_factory()
        return self._distributed_coordinator or self._in_process_coordinator

    async def _renew(self, user_id: str) -> None:
        """The elected renewal, judged from a fresh read so a rotation another replica just landed is
        never redeemed again. Returns nothing: the inner store, not this return value, is what every
        caller reads afterwards, so the winner and the losers cannot disagree."""
        latest: Final = await self._fresh_read(user_id)
        if latest is None or not self._expiring(latest):
            return
        match await self._refresher.refresh(user_id, latest):
            case Ok(_):
                return
            case Error(failure):
                match failure.kind:
                    case "rejected":
                        return
                    case "unavailable":
                        raise AssertionStoreUnavailable(failure.detail)
                assert_never(failure.kind)

    async def _reread_renewed(self, user_id: str) -> None:
        """A loser cannot distinguish refusal from an unrecorded renewal without risking token replay.

        It answers retryable 503 instead of guessing a sign-in challenge; the retry runs uncontended
        and settles the outcome itself.
        """
        latest: Final = await self._fresh_read(user_id)
        if self._expiring(latest):
            raise AssertionStoreUnavailable(
                f"the IdP identity assertion for user_id={user_id} was being renewed by another replica "
                "and is not yet current; retry shortly"
            )


def default_sso_assertion_store() -> SSOAssertionStore:
    """The live read seam for the ``id_jag`` arm: the stored assertion, renewed when it is stale."""
    db_store: Final = DbSSOAssertionStore()
    fresh_read: Final = db_store.fetch_uncached
    return RefreshingSSOAssertionStore(
        db_store,
        SSOAssertionRefresher(HttpxTokenEndpointTransport(), read=fresh_read),
        fresh_read=fresh_read,
    )
