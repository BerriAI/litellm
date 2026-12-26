"""
Regression tests for SAML 2.0 SSO (SP- and IdP-initiated) on the admin UI.

These exercise the real OneLogin python3-saml validation by generating signed
SAML responses with a freshly minted IdP keypair, so a mutation that weakens
signature, signing-requirement, expiry, replay or attribute-mapping handling
makes a test fail.
"""

import base64
import datetime
import json
import logging
import re
import time
from http.cookies import SimpleCookie
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import pytest
import time_machine
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse

pytest.importorskip("onelogin", reason="python3-saml (saml extra) is required for SAML SSO tests")

from typing import cast

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from onelogin.saml2.utils import OneLogin_Saml2_Utils
from starlette.datastructures import URL
from starlette.types import Message

from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_endpoints.sso.saml_sso import (
    _SAML_AUTHN_REQUEST_CACHE_PREFIX,
    _SAML_AUTHN_STATE_COOKIE,
    _SAML_MAX_POST_BYTES,
    _SAML_REPLAY_GUARD_DEFAULT_TTL_SECONDS,
    _SAML_REPLAY_GUARD_MAX_TTL_SECONDS,
    SAMLAuthHandler,
)
from litellm.proxy.management_endpoints.types import CustomOpenID
from litellm.proxy.mcp_server.outbound_credentials.sso_assertion_store import SSOIdentityAssertion
from litellm.redis.stores.auth_cache import AuthObject


def _shared_cache(store: InMemoryCache | None = None) -> DualCache:
    """A DualCache whose replay guard is backed by a shared, atomic store.

    An InMemoryCache instance stands in for Redis; passing the same instance to
    two DualCaches simulates two workers sharing one atomic backend."""
    return DualCache(redis_cache=cast(RedisCache, store or InMemoryCache()))


IDP_ENTITY = "https://idp.example.com/metadata"
SP_ENTITY = "https://proxy.example.com/sso/saml/metadata"
ACS = "https://proxy.example.com/sso/saml/callback"
SSO_URL = "https://idp.example.com/sso"
PROXY_BASE_URL = "https://proxy.example.com"


def _make_idp_keypair() -> tuple[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "idp.example.com")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.utcnow() - datetime.timedelta(days=1))
        .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=365))
        .sign(key, hashes.SHA256())
    )
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ).decode()
    cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode()
    return key_pem, cert_pem


def _idp_metadata_xml(cert_pem):
    cert_body = "".join(line for line in cert_pem.splitlines() if "CERTIFICATE" not in line)
    return (
        '<?xml version="1.0"?>'
        f'<EntityDescriptor xmlns="urn:oasis:names:tc:SAML:2.0:metadata" entityID="{IDP_ENTITY}">'
        '<IDPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol">'
        '<KeyDescriptor use="signing"><KeyInfo xmlns="http://www.w3.org/2000/09/xmldsig#">'
        f"<X509Data><X509Certificate>{cert_body}</X509Certificate></X509Data>"
        "</KeyInfo></KeyDescriptor>"
        '<SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect" '
        f'Location="{SSO_URL}"/>'
        "</IDPSSODescriptor></EntityDescriptor>"
    )


def _saml_time(delta_seconds):
    t = datetime.datetime.utcnow() + datetime.timedelta(seconds=delta_seconds)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_signed_response(
    key_pem: str,
    cert_pem: str,
    *,
    in_response_to: str | None = None,
    response_level_in_response_to: bool = True,
    email: str = "alice@example.com",
    attributes: dict[str, list[str]] | None = None,
    not_before_delta: int = -60,
    not_on_or_after_delta: int = 300,
    sign: bool = True,
) -> str:
    if attributes is None:
        attributes = {
            "email": [email],
            "givenName": ["Alice"],
            "sn": ["Smith"],
            "role": ["internal_user"],
        }
    assertion_id = "_assertion_" + OneLogin_Saml2_Utils.generate_unique_id()
    response_id = "_response_" + OneLogin_Saml2_Utils.generate_unique_id()
    not_before = _saml_time(not_before_delta)
    not_on_or_after = _saml_time(not_on_or_after_delta)
    issue_instant = _saml_time(-1)
    irt = f'InResponseTo="{in_response_to}"' if in_response_to else ""
    response_irt = irt if response_level_in_response_to else ""

    attr_xml = "".join(
        f'<saml:Attribute Name="{name}">'
        + "".join(f"<saml:AttributeValue>{v}</saml:AttributeValue>" for v in values)
        + "</saml:Attribute>"
        for name, values in attributes.items()
    )

    assertion = (
        '<saml:Assertion xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion" '
        f'ID="{assertion_id}" Version="2.0" IssueInstant="{issue_instant}">'
        f"<saml:Issuer>{IDP_ENTITY}</saml:Issuer>"
        "<saml:Subject>"
        '<saml:NameID Format="urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress">'
        f"{email}</saml:NameID>"
        '<saml:SubjectConfirmation Method="urn:oasis:names:tc:SAML:2.0:cm:bearer">'
        f'<saml:SubjectConfirmationData {irt} NotOnOrAfter="{not_on_or_after}" Recipient="{ACS}"/>'
        "</saml:SubjectConfirmation></saml:Subject>"
        f'<saml:Conditions NotBefore="{not_before}" NotOnOrAfter="{not_on_or_after}">'
        f"<saml:AudienceRestriction><saml:Audience>{SP_ENTITY}</saml:Audience>"
        "</saml:AudienceRestriction></saml:Conditions>"
        f'<saml:AuthnStatement AuthnInstant="{issue_instant}" SessionIndex="_session">'
        "<saml:AuthnContext><saml:AuthnContextClassRef>"
        "urn:oasis:names:tc:SAML:2.0:ac:classes:Password"
        "</saml:AuthnContextClassRef></saml:AuthnContext></saml:AuthnStatement>"
        f"<saml:AttributeStatement>{attr_xml}</saml:AttributeStatement>"
        "</saml:Assertion>"
    )

    if sign:
        signed = OneLogin_Saml2_Utils.add_sign(assertion, key_pem, cert_pem)
        assertion = (signed.decode() if isinstance(signed, bytes) else signed).replace('<?xml version="1.0"?>', "")

    return (
        '<?xml version="1.0"?>'
        '<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol" '
        'xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion" '
        f'ID="{response_id}" Version="2.0" IssueInstant="{issue_instant}" '
        f'Destination="{ACS}" {response_irt}>'
        f"<saml:Issuer>{IDP_ENTITY}</saml:Issuer>"
        '<samlp:Status><samlp:StatusCode Value="urn:oasis:names:tc:SAML:2.0:status:Success"/>'
        "</samlp:Status>"
        f"{assertion}</samlp:Response>"
    )


def _b64(xml: str) -> str:
    return base64.b64encode(xml.encode()).decode()


def _fake_request(cookies: dict[str, str] | None = None):
    return type(
        "Req",
        (),
        {
            "base_url": URL(PROXY_BASE_URL + "/"),
            "query_params": {},
            "cookies": cookies or {},
        },
    )()


async def _acs_login(
    b64: str, cache: DualCache, cookies: dict[str, str] | None = None
) -> tuple[CustomOpenID, SSOIdentityAssertion | None]:
    identity: Final = await SAMLAuthHandler.handle_acs(_fake_request(cookies), cache, {"SAMLResponse": b64})
    assert isinstance(identity, tuple)
    return identity


async def _acs(b64, cache, cookies=None):
    return (await _acs_login(b64, cache, cookies))[0]


@pytest.fixture
def saml_env(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    key_pem, cert_pem = _make_idp_keypair()
    monkeypatch.setenv("SAML_IDP_METADATA_XML", _idp_metadata_xml(cert_pem))
    monkeypatch.setenv("SAML_SP_ENTITY_ID", SP_ENTITY)
    monkeypatch.setenv("PROXY_BASE_URL", PROXY_BASE_URL)
    for var in (
        "SAML_IDP_METADATA_URL",
        "SAML_ATTRIBUTE_EMAIL",
        "SAML_ATTRIBUTE_TEAM_IDS",
        "SAML_ALLOW_UNSOLICITED",
        "ALLOWED_EMAIL_DOMAINS",
    ):
        monkeypatch.delenv(var, raising=False)
    return key_pem, cert_pem


@pytest.fixture
def saml_env_idp_initiated(saml_env: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    monkeypatch.setenv("SAML_ALLOW_UNSOLICITED", "true")
    return saml_env


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled_at_callback", (True, False))
async def test_saml_debug_callback_requires_opt_in_and_works_without_a_database(
    saml_env: tuple[str, str], monkeypatch: pytest.MonkeyPatch, enabled_at_callback: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.ui_sso import router

    key, cert = saml_env
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setattr(proxy_server, "saml_sso_cache", _shared_cache())
    monkeypatch.setenv("ENABLE_SSO_DEBUG", "true")
    for name in ("GOOGLE_CLIENT_ID", "MICROSOFT_CLIENT_ID", "GENERIC_CLIENT_ID", "DISABLE_ADMIN_UI"):
        monkeypatch.delenv(name, raising=False)
    app: Final = FastAPI()
    app.include_router(router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=PROXY_BASE_URL) as browser:
        login: Final = await browser.get("/sso/debug/login")
        ticket: Final = login.cookies[_SAML_AUTHN_STATE_COOKIE]
        relay: Final = parse_qs(urlparse(login.headers["location"]).query)["RelayState"][0]
        signed: Final = _build_signed_response(
            key, cert, in_response_to=ticket, attributes={"sn": ["Smith"], "groups": ["west", "north"]}
        )
        if not enabled_at_callback:
            monkeypatch.delenv("ENABLE_SSO_DEBUG")
        callback: Final = await browser.post(
            "/sso/saml/callback", data={"SAMLResponse": _b64(signed), "RelayState": relay}
        )
    if enabled_at_callback:
        assert callback.status_code == 200
        payload: Final = json.loads(callback.text.split("const ssoData = ", 1)[1].split(";\n", 1)[0])
        assert payload["parsed_by_proxy"]["team_ids"] == ["west", "north"]
        assert payload["parsed_by_proxy"]["last_name"] == "Smith"
    else:
        assert callback.status_code == 404


@pytest.mark.asyncio
async def test_valid_idp_initiated_login_maps_assertion_to_user(saml_env_idp_initiated):
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(key_pem, cert_pem)

    result = await _acs(_b64(resp), _shared_cache())

    assert result.email == "alice@example.com"
    assert result.id == "alice@example.com"
    assert result.first_name == "Alice"
    assert result.last_name == "Smith"
    assert result.user_role == LitellmUserRoles.INTERNAL_USER
    assert result.provider == "saml"


@pytest.mark.asyncio
async def test_valid_login_retains_the_signed_assertion_as_a_saml2_subject_token(
    saml_env_idp_initiated: tuple[str, str],
):
    """The retained material is the inner <saml:Assertion>, still carrying a verifiable signature, with
    the assertion's own NotOnOrAfter as its expiry and no refresh token, since SAML has none."""
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(key_pem, cert_pem, not_on_or_after_delta=300)

    user, assertion = await _acs_login(_b64(resp), _shared_cache())

    assert assertion is not None
    assert assertion.subject_token_type == "urn:ietf:params:oauth:token-type:saml2"
    assert assertion.refresh_token is None
    assert assertion.issuer == IDP_ENTITY
    retained = _retained_bytes(assertion.id_token.get_secret_value())
    assert retained.startswith(b"<saml:Assertion")
    assert b"<samlp:Response" not in retained
    assert _signature_valid(retained, cert_pem)
    assert assertion.expires_at == datetime.datetime.strptime(
        _conditions_not_on_or_after(resp), "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=datetime.timezone.utc)


def _conditions_not_on_or_after(response_xml: str) -> str:
    match = re.search(r'<saml:Conditions[^>]*NotOnOrAfter="([^"]+)"', response_xml)
    assert match is not None
    return match.group(1)


def _signature_valid(xml: bytes, cert_pem: str) -> bool:
    return bool(OneLogin_Saml2_Utils.validate_sign(xml, cert_pem, raise_exceptions=True, xpath="//ds:Signature"))


def _retained_bytes(encoded: str) -> bytes:
    assert set(encoded) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"), encoded[:40]
    return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))


@pytest.mark.asyncio
async def test_retained_assertion_keeps_non_ascii_subject_bytes_verbatim(saml_env_idp_initiated: tuple[str, str]):
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(key_pem, cert_pem, email="zo\u00eb@example.com")

    user, assertion = await _acs_login(_b64(resp), _shared_cache())

    assert assertion is not None
    retained = _retained_bytes(assertion.id_token.get_secret_value())
    assert "zo\u00eb@example.com".encode() in retained
    assert b"&#" not in retained
    assert _signature_valid(retained, cert_pem)


class _UnparseableResponseAuth:
    def get_last_response_xml(self) -> bytes:
        return b"<samlp:Response><saml:Assertion"

    def get_last_assertion_not_on_or_after(self) -> int | None:
        return None


def test_assertion_retention_failure_does_not_fail_the_validated_login(caplog: pytest.LogCaptureFixture):
    """Retention is optional egress material, so a response the retention step cannot parse logs and yields
    no assertion instead of turning an IdP-validated login into a 500."""
    with caplog.at_level(logging.WARNING):
        retained = SAMLAuthHandler._retained_assertion(_UnparseableResponseAuth())

    assert retained is None
    assert "could not be retained for oauth2_id_jag" in caplog.text


@pytest.mark.asyncio
async def test_retained_assertion_is_the_one_the_user_was_mapped_from(saml_env_idp_initiated: tuple[str, str]):
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(key_pem, cert_pem, email="bob@example.com")

    user, assertion = await _acs_login(_b64(resp), _shared_cache())

    assert user.email == "bob@example.com"
    assert assertion is not None
    assert b"bob@example.com" in _retained_bytes(assertion.id_token.get_secret_value())


@pytest.mark.asyncio
async def test_tampered_assertion_is_rejected(saml_env):
    key_pem, cert_pem = saml_env
    resp = _build_signed_response(key_pem, cert_pem)
    tampered = resp.replace("alice@example.com", "attacker@example.com")

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(tampered), DualCache())
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_unsigned_assertion_is_rejected(saml_env):
    key_pem, cert_pem = saml_env
    resp = _build_signed_response(key_pem, cert_pem, sign=False)

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), DualCache())
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_signature_from_untrusted_key_is_rejected(saml_env):
    _, cert_pem = saml_env
    attacker_key, attacker_cert = _make_idp_keypair()
    resp = _build_signed_response(attacker_key, attacker_cert)

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), DualCache())
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_expired_assertion_is_rejected(saml_env):
    key_pem, cert_pem = saml_env
    resp = _build_signed_response(key_pem, cert_pem, not_before_delta=-7200, not_on_or_after_delta=-3600)

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), DualCache())
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_sp_initiated_unknown_in_response_to_is_rejected(saml_env):
    key_pem, cert_pem = saml_env
    resp = _build_signed_response(key_pem, cert_pem, in_response_to="_never_issued")

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), DualCache())
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_sp_initiated_known_request_succeeds_once_then_replay_rejected(saml_env):
    key_pem, cert_pem = saml_env
    cache = DualCache()
    request_id = "_authn_req_known"
    cache.set_cache(key=f"{_SAML_AUTHN_REQUEST_CACHE_PREFIX}:{request_id}", value="1", ttl=600)
    resp = _build_signed_response(key_pem, cert_pem, in_response_to=request_id)
    cookies = {_SAML_AUTHN_STATE_COOKIE: request_id}

    result = await _acs(_b64(resp), cache, cookies=cookies)
    assert result.email == "alice@example.com"

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), cache, cookies=cookies)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_sp_initiated_response_not_bound_to_browser_is_rejected(saml_env):
    key_pem, cert_pem = saml_env
    cache = DualCache()
    request_id = "_authn_req_known"
    cache.set_cache(key=f"{_SAML_AUTHN_REQUEST_CACHE_PREFIX}:{request_id}", value="1", ttl=600)
    resp = _build_signed_response(key_pem, cert_pem, in_response_to=request_id)

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), cache)
    assert exc.value.status_code == 401

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), cache, cookies={_SAML_AUTHN_STATE_COOKIE: "_attacker_request"})
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_subjectconfirmation_only_in_response_to_without_cookie_is_rejected(
    saml_env_idp_initiated,
):
    """An IdP that stamps InResponseTo only on the SubjectConfirmationData (not the
    Response element) is still solicited and must be browser-bound: with unsolicited
    explicitly allowed, a missing cookie must still 401 rather than slip through."""
    key_pem, cert_pem = saml_env_idp_initiated
    cache = DualCache()
    request_id = "_authn_req_known"
    cache.set_cache(key=f"{_SAML_AUTHN_REQUEST_CACHE_PREFIX}:{request_id}", value="1", ttl=600)
    resp = _build_signed_response(
        key_pem,
        cert_pem,
        in_response_to=request_id,
        response_level_in_response_to=False,
    )

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), cache)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_subjectconfirmation_only_in_response_to_with_cookie_succeeds(saml_env):
    key_pem, cert_pem = saml_env
    cache = DualCache()
    request_id = "_authn_req_known"
    cache.set_cache(key=f"{_SAML_AUTHN_REQUEST_CACHE_PREFIX}:{request_id}", value="1", ttl=600)
    resp = _build_signed_response(
        key_pem,
        cert_pem,
        in_response_to=request_id,
        response_level_in_response_to=False,
    )

    result = await _acs(_b64(resp), cache, cookies={_SAML_AUTHN_STATE_COOKIE: request_id})
    assert result.email == "alice@example.com"


@pytest.mark.asyncio
async def test_unsolicited_response_rejected_by_default(saml_env):
    key_pem, cert_pem = saml_env
    resp = _build_signed_response(key_pem, cert_pem)

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), DualCache())
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_idp_initiated_assertion_replay_is_rejected(saml_env_idp_initiated):
    key_pem, cert_pem = saml_env_idp_initiated
    cache = _shared_cache()
    resp = _build_signed_response(key_pem, cert_pem, email="bob@example.com")

    first = await _acs(_b64(resp), cache)
    assert first.email == "bob@example.com"

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), cache)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_assertion_without_id_is_rejected(saml_env_idp_initiated):
    """An assertion with no ID attribute has no stable replay key. On the unsolicited
    path there is no browser binding, so the consumed-assertion guard is the only replay
    defense; a missing ID must be rejected rather than silently skipping the guard."""

    class _AuthNoAssertionId:
        def get_last_response_in_response_to(self):
            return None

        def get_last_response_xml(self):
            return None

        def get_last_assertion_id(self):
            return None

    with pytest.raises(HTTPException) as exc:
        await SAMLAuthHandler._enforce_response_binding(_AuthNoAssertionId(), _shared_cache(), None)
    assert exc.value.status_code == 401
    assert "ID" in exc.value.detail


@pytest.mark.asyncio
async def test_unsolicited_response_rejected_when_disabled(saml_env, monkeypatch):
    key_pem, cert_pem = saml_env
    monkeypatch.setenv("SAML_ALLOW_UNSOLICITED", "false")
    resp = _build_signed_response(key_pem, cert_pem)

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), DualCache())
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_invalid_email_in_assertion_is_rejected_cleanly(saml_env_idp_initiated):
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(
        key_pem,
        cert_pem,
        email="not-an-email",
        attributes={"email": ["not-an-email"], "givenName": ["X"]},
    )

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), _shared_cache())
    assert exc.value.status_code == 401
    assert "invalid subject or email" in exc.value.detail


@pytest.mark.asyncio
async def test_email_less_assertion_rejected_when_domain_restriction_configured(saml_env_idp_initiated, monkeypatch):
    key_pem, cert_pem = saml_env_idp_initiated
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "example.com")
    resp = _build_signed_response(
        key_pem,
        cert_pem,
        email="opaque-persistent-id-123",
        attributes={"givenName": ["Alice"]},
    )

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), _shared_cache())
    assert exc.value.status_code == 401
    assert "ALLOWED_EMAIL_DOMAINS" in exc.value.detail


@pytest.mark.asyncio
async def test_email_less_assertion_allowed_without_domain_restriction(saml_env_idp_initiated):
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(
        key_pem,
        cert_pem,
        email="opaque-persistent-id-123",
        attributes={"givenName": ["Alice"]},
    )

    result = await _acs(_b64(resp), _shared_cache())
    assert result.email is None
    assert result.id == "opaque-persistent-id-123"


@pytest.mark.asyncio
async def test_custom_email_attribute_override(saml_env_idp_initiated, monkeypatch):
    key_pem, cert_pem = saml_env_idp_initiated
    monkeypatch.setenv("SAML_ATTRIBUTE_EMAIL", "corpMail")
    resp = _build_signed_response(
        key_pem,
        cert_pem,
        email="ignored@example.com",
        attributes={
            "corpMail": ["real@corp.example.com"],
            "givenName": ["Real"],
        },
    )

    result = await _acs(_b64(resp), _shared_cache())
    assert result.email == "real@corp.example.com"


@pytest.mark.asyncio
async def test_team_ids_extracted_from_groups_attribute(saml_env_idp_initiated):
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(
        key_pem,
        cert_pem,
        attributes={
            "email": ["carol@example.com"],
            "groups": ["team-a", "team-b"],
        },
    )

    result = await _acs(_b64(resp), _shared_cache())
    assert result.team_ids == ["team-a", "team-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "roles",
    [
        ["internal_user", "proxy_admin_viewer"],
        ["proxy_admin_viewer", "internal_user"],
    ],
)
async def test_multi_valued_role_attribute_resolves_to_highest_privilege(saml_env_idp_initiated, roles):
    """An assertion carrying several roles must not depend on the order the IdP emitted them in."""
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(
        key_pem,
        cert_pem,
        attributes={
            "email": ["dave@example.com"],
            "role": roles,
        },
    )

    result = await _acs(_b64(resp), _shared_cache())
    assert result.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY


@pytest.mark.asyncio
async def test_assertion_without_role_attribute_has_no_user_role(saml_env_idp_initiated):
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(key_pem, cert_pem, attributes={"email": ["erin@example.com"]})

    result = await _acs(_b64(resp), _shared_cache())
    assert result.user_role is None


@pytest.mark.asyncio
async def test_build_login_redirect_targets_idp_and_caches_request_id(saml_env):
    cache = DualCache()
    redirect = await SAMLAuthHandler.build_login_redirect(_fake_request(), cache)

    location = redirect.headers["location"]
    assert location.startswith(SSO_URL)
    assert "SAMLRequest=" in location
    cached = [k for k in cache.in_memory_cache.cache_dict if k.startswith(_SAML_AUTHN_REQUEST_CACHE_PREFIX)]
    assert len(cached) == 1

    request_id = cached[0].split(":", 1)[1]
    set_cookie = redirect.headers["set-cookie"]
    assert f"{_SAML_AUTHN_STATE_COOKIE}={request_id}" in set_cookie
    assert "httponly" in set_cookie.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_code", "relay_override", "sign", "unsolicited", "prefill_enabled", "disable_admin_ui", "relay_carries_code"),
    [
        (None, None, True, False, True, False, False),
        ("ABCD-EFGH", None, True, False, True, False, False),
        (None, "litellm-session-token:", True, False, True, False, False),
        (None, "litellm-session-token:cli-never-issued-session-00", True, False, True, False, False),
        (None, None, False, False, True, False, False),
        (None, None, True, True, True, False, False),
        ("ABCD-EFGH", None, True, False, False, False, False),
        pytest.param(None, None, True, False, True, True, False, id="disabled-ui-cli"),
        pytest.param(None, None, False, False, True, True, False, id="disabled-ui-unsigned"),
        pytest.param(None, None, True, True, True, True, False, id="disabled-ui-unsolicited"),
        pytest.param("ABCD-EFGH", None, True, False, False, False, True, id="prefill-off-code-in-relay"),
    ],
)
async def test_saml_cli_device_login_completes_after_signed_assertion(
    saml_env: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    user_code: str | None,
    relay_override: str | None,
    sign: bool,
    unsolicited: bool,
    prefill_enabled: bool,
    disable_admin_ui: bool,
    relay_carries_code: bool,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.ui_sso import (
        _get_cli_sso_flow_cache_key,
        google_login,
        saml_callback,
    )

    key_pem, cert_pem = saml_env
    monkeypatch.setenv("SAML_ALLOW_UNSOLICITED", "true")
    login_id: Final = "cli-saml-device-login-0001"
    cli_cache: Final = DualCache()
    flow_key: Final = _get_cli_sso_flow_cache_key(login_id)
    cli_cache.set_cache(key=flow_key, value={"poll_secret_hash": "hash", "code_challenge": "pkce-challenge"})
    user_cache: Final = UserApiKeyCache()
    user_cache.set_cache(
        key=AuthObject.user("alice@example.com"),
        value=LiteLLM_UserTable(user_id="alice@example.com", user_email="alice@example.com", teams=[]),
    )
    monkeypatch.setattr(proxy_server, "cli_sso_session_cache", cli_cache)
    monkeypatch.setattr(proxy_server, "saml_sso_cache", _shared_cache())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", user_cache)
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(
            db=SimpleNamespace(
                litellm_usertable=SimpleNamespace(update_many=AsyncMock()),
            )
        ),
    )
    monkeypatch.setattr(proxy_server, "master_key", "sk-test-master")
    monkeypatch.setattr(proxy_server, "general_settings", {"allow_cli_sso_verification_uri_complete": prefill_enabled})
    monkeypatch.setattr(proxy_server, "user_custom_ui_sso_sign_in_handler", None)
    for name in ("MICROSOFT_CLIENT_ID", "GOOGLE_CLIENT_ID", "GENERIC_CLIENT_ID", "DISABLE_ADMIN_UI"):
        monkeypatch.delenv(name, raising=False)
    if disable_admin_ui:
        monkeypatch.setenv("DISABLE_ADMIN_UI", "true")

    request: Final = Request(
        {
            "type": "http",
            "scheme": "https",
            "server": ("proxy.example.com", 443),
            "path": "/sso/key/generate",
            "query_string": b"",
            "headers": [],
        }
    )
    expected_relay: Final = f"litellm-session-token:{login_id}" + (f":{user_code}" if user_code and prefill_enabled else "")
    redirect: Final = await google_login(request, source="litellm-cli", key=login_id, user_code=user_code)
    relay: Final = parse_qs(urlparse(redirect.headers["location"]).query)["RelayState"][0]
    assert relay == expected_relay
    ticket: Final = SimpleCookie(redirect.headers["set-cookie"])[_SAML_AUTHN_STATE_COOKIE].value
    signed: Final = _build_signed_response(key_pem, cert_pem, in_response_to=None if unsolicited else ticket, sign=sign)
    callback_relay: Final = relay_override or (f"{relay}:{user_code}" if relay_carries_code else relay)
    body: Final = urlencode({"SAMLResponse": _b64(signed), "RelayState": callback_relay}).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    callback: Final = Request(
        {
            "type": "http",
            "scheme": "https",
            "server": ("proxy.example.com", 443),
            "path": "/sso/saml/callback",
            "query_string": b"",
            "headers": [
                (b"cookie", b"" if unsolicited else f"{_SAML_AUTHN_STATE_COOKIE}={ticket}".encode()),
                (b"content-type", b"application/x-www-form-urlencoded"),
            ],
        },
        receive,
    )
    if relay_override is not None or not sign or unsolicited:
        with pytest.raises(HTTPException) as exc:
            await saml_callback(callback)
        if unsolicited:
            assert exc.value.status_code == 400
            assert exc.value.detail == "CLI/Claude Code sign-in must start from the CLI."
        assert "sso_complete" not in cli_cache.get_cache(key=flow_key)
        return
    response: Final = await saml_callback(callback)
    completed: Final = cli_cache.get_cache(key=flow_key)
    assert completed["sso_complete"] is True
    assert completed["session_data"]["user_id"] == "alice@example.com"
    assert completed["code_challenge"] == "pkce-challenge"
    assert response.status_code == 200
    assert f"sso/cli/complete/{login_id}" in response.body.decode()
    verification_input: Final = re.search(r'<input\b[^>]*\bname="user_code"[^>]*>', response.body.decode())
    assert verification_input is not None
    if user_code and prefill_enabled:
        assert f'value="{user_code}"' in verification_input.group()
    else:
        assert "value=" not in verification_input.group()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["google_login", "saml_login"])
@pytest.mark.parametrize(
    ("return_to", "carried"),
    [
        ("/ui/?tab=keys", True),
        ("litellm-session-token:cli-saml-device-login-0001", False),
        ("litellm-session-token:cli-saml-device-login-0001:ABCD-EFGH", False),
    ],
)
async def test_saml_login_never_turns_return_to_into_a_cli_relay_state(
    saml_env: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    entry_point: str,
    return_to: str,
    carried: bool,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.ui_sso import google_login, saml_login

    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace())
    monkeypatch.setattr(proxy_server, "master_key", "sk-test-master")
    monkeypatch.setattr(proxy_server, "saml_sso_cache", _shared_cache())
    monkeypatch.setattr(proxy_server, "user_custom_ui_sso_sign_in_handler", None)
    for name in ("MICROSOFT_CLIENT_ID", "GOOGLE_CLIENT_ID", "GENERIC_CLIENT_ID", "DISABLE_ADMIN_UI"):
        monkeypatch.delenv(name, raising=False)
    login: Final = google_login if entry_point == "google_login" else saml_login
    request: Final = Request(
        {
            "type": "http",
            "scheme": "https",
            "server": ("proxy.example.com", 443),
            "path": "/sso/key/generate",
            "query_string": b"",
            "headers": [],
        }
    )

    async def relay_for(value: str | None) -> list[str]:
        response: Final[object] = await login(request, return_to=value)
        assert isinstance(response, RedirectResponse)
        return parse_qs(urlparse(response.headers["location"]).query)["RelayState"]

    relay: Final = await relay_for(return_to)
    assert relay == ([return_to] if carried else await relay_for(None))


@pytest.mark.asyncio
async def test_saml_ui_login_stays_blocked_when_admin_ui_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.management_endpoints.ui_sso import google_login, saml_callback, saml_login

    monkeypatch.setenv("DISABLE_ADMIN_UI", "true")
    body: Final = urlencode({"SAMLResponse": "unused", "RelayState": "/ui/?tab=keys"}).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/sso/saml/callback",
            "headers": [(b"content-type", b"application/x-www-form-urlencoded")],
        },
        receive,
    )
    for response in (await google_login(request), await saml_login(request), await saml_callback(request)):
        assert "Admin UI is Disabled" in response.body.decode()


@pytest.mark.asyncio
async def test_sp_metadata_contains_acs_and_entity_id(saml_env):
    metadata = await SAMLAuthHandler.build_sp_metadata(_fake_request(), DualCache())
    assert ACS in metadata
    assert SP_ENTITY in metadata
    assert "AssertionConsumerService" in metadata


@time_machine.travel("2026-07-15T10:17:00Z", tick=False)
def test_replay_guard_ttl_tracks_assertion_validity():
    class _Auth:
        def __init__(self, not_on_or_after):
            self._not_on_or_after = not_on_or_after

        def get_last_assertion_not_on_or_after(self):
            return self._not_on_or_after

    now = int(time.time())

    long_lived = SAMLAuthHandler._replay_guard_ttl(_Auth(now + 7200))
    assert long_lived == 7200

    short_lived = SAMLAuthHandler._replay_guard_ttl(_Auth(now + 60))
    assert short_lived == _SAML_REPLAY_GUARD_DEFAULT_TTL_SECONDS

    missing = SAMLAuthHandler._replay_guard_ttl(_Auth(None))
    assert missing == _SAML_REPLAY_GUARD_DEFAULT_TTL_SECONDS

    capped = SAMLAuthHandler._replay_guard_ttl(_Auth(now + 10 * 86400))
    assert capped == _SAML_REPLAY_GUARD_MAX_TTL_SECONDS


def test_is_saml_configured_reflects_env(monkeypatch):
    monkeypatch.delenv("SAML_IDP_METADATA_URL", raising=False)
    monkeypatch.delenv("SAML_IDP_METADATA_XML", raising=False)
    assert SAMLAuthHandler.is_saml_configured() is False

    monkeypatch.setenv("SAML_IDP_METADATA_URL", "https://idp.example.com/metadata.xml")
    assert SAMLAuthHandler.is_saml_configured() is True


@pytest.mark.asyncio
async def test_idp_initiated_rejected_without_shared_cache(saml_env_idp_initiated):
    key_pem, cert_pem = saml_env_idp_initiated
    resp = _build_signed_response(key_pem, cert_pem)

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), DualCache())
    assert exc.value.status_code == 401
    assert "shared Redis cache" in exc.value.detail


@pytest.mark.asyncio
async def test_idp_initiated_replay_rejected_across_workers(saml_env_idp_initiated):
    key_pem, cert_pem = saml_env_idp_initiated
    shared_store = InMemoryCache()
    worker_one = _shared_cache(shared_store)
    worker_two = _shared_cache(shared_store)
    resp = _build_signed_response(key_pem, cert_pem, email="bob@example.com")

    first = await _acs(_b64(resp), worker_one)
    assert first.email == "bob@example.com"

    with pytest.raises(HTTPException) as exc:
        await _acs(_b64(resp), worker_two)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_sp_initiated_login_endpoint_ticket_is_accepted_by_another_worker(saml_env, monkeypatch):
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.management_endpoints.ui_sso import saml_login

    key_pem, cert_pem = saml_env
    shared_store = InMemoryCache()
    monkeypatch.setattr(proxy_server, "saml_sso_cache", _shared_cache(shared_store))

    redirect = await saml_login(_fake_request())
    assert redirect.headers["location"].startswith(SSO_URL)
    ticket = SimpleCookie(redirect.headers["set-cookie"])[_SAML_AUTHN_STATE_COOKIE].value

    resp = _build_signed_response(key_pem, cert_pem, in_response_to=ticket, email="carol@example.com")
    result = await _acs(_b64(resp), _shared_cache(shared_store), cookies={_SAML_AUTHN_STATE_COOKIE: ticket})
    assert result.email == "carol@example.com"


@pytest.mark.asyncio
async def test_sp_metadata_endpoint_serves_acs_and_entity_id(saml_env):
    from litellm.proxy.management_endpoints.ui_sso import saml_metadata

    response = await saml_metadata(_fake_request())
    body = bytes(response.body).decode()
    assert response.media_type == "application/xml"
    assert ACS in body
    assert SP_ENTITY in body


class _FakeChunkedRequest:
    def __init__(self, chunks, content_length=None):
        self._chunks = chunks
        self.headers = {} if content_length is None else {"content-length": content_length}

    async def stream(self):
        for chunk in self._chunks:
            yield chunk


@pytest.mark.asyncio
async def test_read_acs_post_data_parses_form():
    body = b"SAMLResponse=abc123&RelayState=%2Fui%2F"
    request = _FakeChunkedRequest([body], content_length=str(len(body)))

    post_data = await SAMLAuthHandler.read_acs_post_data(cast(Request, request))

    assert post_data == {"SAMLResponse": "abc123", "RelayState": "/ui/"}


@pytest.mark.asyncio
async def test_read_acs_post_data_rejects_oversized_content_length():
    request = _FakeChunkedRequest([b""], content_length=str(_SAML_MAX_POST_BYTES + 1))

    with pytest.raises(HTTPException) as exc:
        await SAMLAuthHandler.read_acs_post_data(cast(Request, request))
    assert exc.value.status_code == 413


@pytest.mark.asyncio
async def test_read_acs_post_data_rejects_oversized_stream_without_content_length():
    chunk = b"a" * (1024 * 1024)
    chunk_count = _SAML_MAX_POST_BYTES // len(chunk) + 2
    request = _FakeChunkedRequest([chunk] * chunk_count)

    with pytest.raises(HTTPException) as exc:
        await SAMLAuthHandler.read_acs_post_data(cast(Request, request))
    assert exc.value.status_code == 413


def _fake_request_with_scheme(scheme, headers=None, client_host="203.0.113.5"):
    """A fuller fake Request than ``_fake_request``: adds ``url``, ``headers`` and
    ``client``, which ``IPAddressUtils.is_request_https`` reads directly instead of
    going through ``PROXY_BASE_URL``."""
    return type(
        "Req",
        (),
        {
            "base_url": URL(f"{scheme}://proxy.example.com/"),
            "url": URL(f"{scheme}://proxy.example.com/sso/saml/login"),
            "query_params": {},
            "cookies": {},
            "headers": headers or {},
            "client": type("Client", (), {"host": client_host})(),
        },
    )()


class TestSAMLAuthnCookieSecureFlag:
    """Regression tests for the litellm_saml_authn cookie's Secure attribute.
    litellm only sees a plain-HTTP hop whenever TLS terminates at a reverse
    proxy, so Secure must not be derived from the literal request scheme alone."""

    @pytest.mark.asyncio
    async def test_secure_over_direct_https(self, saml_env, monkeypatch):
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        cache = DualCache()
        request = _fake_request_with_scheme("https")
        redirect = await SAMLAuthHandler.build_login_redirect(request, cache)
        cookie = redirect.headers["set-cookie"]
        assert "Secure" in cookie
        assert "SameSite=none" in cookie

    @pytest.mark.asyncio
    async def test_not_secure_over_direct_http(self, saml_env, monkeypatch):
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        cache = DualCache()
        request = _fake_request_with_scheme("http")
        redirect = await SAMLAuthHandler.build_login_redirect(request, cache)
        cookie = redirect.headers["set-cookie"]
        assert "Secure" not in cookie
        assert "SameSite=lax" in cookie

    @pytest.mark.asyncio
    async def test_secure_behind_trusted_tls_terminating_proxy(self, saml_env, monkeypatch):
        """THE regression: TLS terminates at a reverse proxy, litellm only sees a
        plain-HTTP hop, but the cookie must still be marked Secure when the operator
        has configured a trusted proxy reporting X-Forwarded-Proto: https."""
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.general_settings",
            {"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["10.0.0.0/8"]},
        )
        cache = DualCache()
        request = _fake_request_with_scheme("http", headers={"X-Forwarded-Proto": "https"}, client_host="10.0.0.5")
        redirect = await SAMLAuthHandler.build_login_redirect(request, cache)
        cookie = redirect.headers["set-cookie"]
        assert "Secure" in cookie

    @pytest.mark.asyncio
    async def test_untrusted_spoofed_forwarded_proto_is_ignored(self, saml_env, monkeypatch):
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        cache = DualCache()
        request = _fake_request_with_scheme("http", headers={"X-Forwarded-Proto": "https"}, client_host="203.0.113.5")
        redirect = await SAMLAuthHandler.build_login_redirect(request, cache)
        cookie = redirect.headers["set-cookie"]
        assert "Secure" not in cookie


def test_an_encrypted_assertion_is_not_retained_and_the_login_log_says_why(caplog: pytest.LogCaptureFixture):
    """An IdP that encrypts its assertion still signs the user in, but the ID-JAG arm has nothing to
    present. The login log has to name that, otherwise every later 412 looks like a bug re-login cannot fix."""

    class _Encrypted:
        def get_last_response_xml(self) -> bytes:
            return (
                b'<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol" '
                b'xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion">'
                b'<saml:EncryptedAssertion><xenc:EncryptedData xmlns:xenc="http://www.w3.org/2001/04/xmlenc#"/>'
                b"</saml:EncryptedAssertion></samlp:Response>"
            )

        def get_last_assertion_not_on_or_after(self) -> int | None:
            return None

    with caplog.at_level(logging.WARNING, logger="litellm.proxy"):
        retained = SAMLAuthHandler._retained_assertion(_Encrypted())  # pyright: ignore[reportArgumentType]  # stub auth  # pyright: ignore[reportPrivateUsage]  # the retention seam under test

    assert retained is None
    assert any(
        "1 saml:EncryptedAssertion" in r.getMessage() and "oauth2_id_jag" in r.getMessage() for r in caplog.records
    )


_AUTHORIZE_RETURN_TO: Final = "/v1/mcp/server/oauth/attio/authorize?redirect_uri=https%3A%2F%2Fclient.test%2Fcb&state=abc"


@pytest.mark.asyncio
@pytest.mark.parametrize("control_plane_url", [None, "https://control-plane.example.com"])
@pytest.mark.parametrize(
    ("unsolicited", "landing"),
    [(False, _AUTHORIZE_RETURN_TO), (True, "https://proxy.example.com/ui/?login=success")],
    ids=["login_started_here", "idp_initiated"],
)
async def test_saml_callback_resumes_a_same_origin_return_to_only_for_a_login_this_browser_started(
    saml_env: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    control_plane_url: str | None,
    unsolicited: bool,
    landing: str,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints import ui_sso
    from litellm.proxy.management_endpoints.ui_sso import google_login, saml_callback

    key_pem, cert_pem = saml_env
    monkeypatch.setenv("SAML_ALLOW_UNSOLICITED", "true")
    monkeypatch.setattr(proxy_server, "saml_sso_cache", _shared_cache())
    users: Final = SimpleNamespace(find_unique=AsyncMock(return_value=None))
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(litellm_usertable=users))
    )
    monkeypatch.setattr(proxy_server, "master_key", "sk-test-master")
    monkeypatch.setattr(
        proxy_server, "general_settings", {} if control_plane_url is None else {"control_plane_url": control_plane_url}
    )
    monkeypatch.setattr(proxy_server, "user_custom_ui_sso_sign_in_handler", None)
    monkeypatch.setattr(proxy_server, "user_custom_sso", None)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    monkeypatch.setattr(
        proxy_server,
        "generate_key_helper_fn",
        AsyncMock(return_value={"token": "ui-session-key", "user_id": "alice@example.com"}),
    )
    monkeypatch.setattr(ui_sso, "get_user_info_from_db", AsyncMock(return_value=None))
    monkeypatch.setattr(ui_sso, "check_and_update_if_proxy_admin_id", AsyncMock(return_value="internal_user"))
    for name in ("MICROSOFT_CLIENT_ID", "GOOGLE_CLIENT_ID", "GENERIC_CLIENT_ID", "DISABLE_ADMIN_UI"):
        monkeypatch.delenv(name, raising=False)

    login: Final = await google_login(
        Request(
            {
                "type": "http",
                "scheme": "https",
                "server": ("proxy.example.com", 443),
                "path": "/sso/key/generate",
                "query_string": b"",
                "headers": [],
            }
        ),
        return_to=_AUTHORIZE_RETURN_TO,
    )
    relay: Final = parse_qs(urlparse(login.headers["location"]).query)["RelayState"][0]
    ticket: Final = SimpleCookie(login.headers["set-cookie"])[_SAML_AUTHN_STATE_COOKIE].value
    signed: Final = _build_signed_response(key_pem, cert_pem, in_response_to=None if unsolicited else ticket)
    body: Final = urlencode({"SAMLResponse": _b64(signed), "RelayState": relay}).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    response: Final = await saml_callback(
        Request(
            {
                "type": "http",
                "scheme": "https",
                "server": ("proxy.example.com", 443),
                "path": "/sso/saml/callback",
                "query_string": b"",
                "headers": [
                    (b"cookie", b"" if unsolicited else f"{_SAML_AUTHN_STATE_COOKIE}={ticket}".encode()),
                    (b"content-type", b"application/x-www-form-urlencoded"),
                ],
            },
            receive,
        )
    )

    assert response.status_code == 303
    assert response.headers["location"] == landing
    assert "token" in SimpleCookie(response.headers["set-cookie"])
