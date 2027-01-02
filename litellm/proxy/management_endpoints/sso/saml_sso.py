"""
SAML 2.0 SSO for the LiteLLM proxy admin UI.

Supports both SP-initiated and IdP-initiated login via the HTTP-POST binding,
using the OneLogin python3-saml toolkit for signature, audience and time
validation. The IdP is configured from its metadata (``SAML_IDP_METADATA_URL``
or inline ``SAML_IDP_METADATA_XML``); a successful login is mapped to a
``CustomOpenID`` and handed to the shared post-login path used by every other
SSO provider.

python3-saml pulls in the native ``xmlsec``/``libxml2`` libraries, so it is an
optional dependency. When it is not installed the SAML routes return a clear
error instead of breaking proxy startup.
"""

# python3-saml ships no type stubs, so the type checker sees every onelogin call
# as Unknown and the guarded optional import as possibly-unbound. Values crossing
# that boundary are cast() to concrete types at each use site; these directives
# silence only the unavoidable noise from the untyped dependency in this module.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownParameterType=false
# pyright: reportMissingTypeStubs=false, reportPossiblyUnboundVariable=false
# pyright: reportConstantRedefinition=false

import asyncio
import hashlib
import os
import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast
from urllib.parse import parse_qsl

from fastapi import HTTPException, Request, status
from fastapi.responses import RedirectResponse
from pydantic import ValidationError

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.management_endpoints.sso_helper_utils import SSO_SESSIONS_TARGET
from litellm.proxy.management_endpoints.types import CustomOpenID, get_litellm_user_role
from litellm.proxy.mcp_server.outbound_credentials.sso_assertion_store import (
    SSOIdentityAssertion,
    assertion_from_saml_login,
)
from litellm.proxy.utils import get_custom_url

try:
    from onelogin.saml2.auth import OneLogin_Saml2_Auth
    from onelogin.saml2.idp_metadata_parser import OneLogin_Saml2_IdPMetadataParser
    from onelogin.saml2.settings import OneLogin_Saml2_Settings
    from onelogin.saml2.xml_utils import OneLogin_Saml2_XML

    SAML_AVAILABLE = True
except ImportError:
    SAML_AVAILABLE = False

SAML_LOGIN_ROUTE: Final = "sso/saml/login"
SAML_CALLBACK_ROUTE: Final = "sso/saml/callback"
SAML_METADATA_ROUTE: Final = "sso/saml/metadata"

SAML_DEBUG_RELAY_STATE: Final = "litellm_saml_debug"
_SAML_AUTHN_STATE_COOKIE: Final = "litellm_saml_authn"
_SAML_IDP_SETTINGS_CACHE_PREFIX: Final = "saml_idp_settings"
_SAML_AUTHN_REQUEST_CACHE_PREFIX: Final = "saml_authn_request"
_SAML_CONSUMED_ASSERTION_CACHE_PREFIX: Final = "saml_consumed_assertion"
SAML_AUTHN_REQUEST_TTL_SECONDS: Final = 600
_SAML_IDP_METADATA_TTL_SECONDS: Final = 3600
_SAML_METADATA_FETCH_TIMEOUT_SECONDS: Final = 10
_SAML_MAX_POST_BYTES: Final = 5 * 1024 * 1024
# The replay guard tracks each assertion's NotOnOrAfter so it spans the full
# validity window; the floor covers IdPs that issue hour-long assertions or omit
# the timestamp, and the cap bounds cache growth.
_SAML_REPLAY_GUARD_DEFAULT_TTL_SECONDS: Final = 3600
_SAML_REPLAY_GUARD_MAX_TTL_SECONDS: Final = 86400

_EMAIL_ATTRIBUTE_CANDIDATES: Final = (
    "urn:oid:0.9.2342.19200300.100.1.3",
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress",
    "email",
    "emailAddress",
    "mail",
    "Email",
)
_FIRST_NAME_ATTRIBUTE_CANDIDATES: Final = (
    "urn:oid:2.5.4.42",
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/givenname",
    "givenName",
    "first_name",
    "firstName",
)
_LAST_NAME_ATTRIBUTE_CANDIDATES: Final = (
    "urn:oid:2.5.4.4",
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/surname",
    "sn",
    "surname",
    "last_name",
    "lastName",
)
_ROLE_ATTRIBUTE_CANDIDATES: Final = ("role", "roles", "litellm_role")
_TEAM_IDS_ATTRIBUTE_CANDIDATES: Final = ("teams", "team_ids", "groups")


def _saml_unavailable_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=(
            "SAML SSO requires the optional 'python3-saml' dependency, which is "
            "not installed. Re-install litellm with the saml extra: "
            "'pip install litellm[saml]'. The saml extra bundles the native "
            "xmlsec/libxml2 libraries, so no system packages are required."
        ),
    )


@dataclass(frozen=True, slots=True)
class SAMLDebugIdentity:
    parsed: Mapping[str, object]
    attributes: Mapping[str, Sequence[str]]


def _authn_request_key(request_id: str, *, debug: bool) -> str:
    prefix: Final = "saml_debug_authn_request" if debug else _SAML_AUTHN_REQUEST_CACHE_PREFIX
    return f"{prefix}:{request_id}"


class SAMLAuthHandler:
    """SP- and IdP-initiated SAML 2.0 login for the admin UI."""

    @staticmethod
    def _env(name: str, default: str | None = None) -> str | None:
        return os.getenv(name, default)

    @staticmethod
    def is_saml_configured() -> bool:
        return bool(SAMLAuthHandler._env("SAML_IDP_METADATA_URL") or SAMLAuthHandler._env("SAML_IDP_METADATA_XML"))

    @staticmethod
    def _bool_env(name: str, default: bool) -> bool:
        raw: Final = SAMLAuthHandler._env(name)
        if raw is None:
            return default
        return raw.strip().lower() in ("true", "1", "yes", "on")

    @staticmethod
    def _base_url(request: Request) -> str:
        base: Final = get_custom_url(request_base_url=str(request.base_url))
        return base if base.endswith("/") else base + "/"

    @staticmethod
    def _is_https(request: Request) -> bool:
        return IPAddressUtils.is_request_https(request)

    @staticmethod
    def _acs_url(request: Request) -> str:
        return SAMLAuthHandler._base_url(request) + SAML_CALLBACK_ROUTE

    @staticmethod
    def _metadata_url(request: Request) -> str:
        return SAMLAuthHandler._base_url(request) + SAML_METADATA_ROUTE

    @staticmethod
    def _sp_entity_id(request: Request) -> str:
        return SAMLAuthHandler._env("SAML_SP_ENTITY_ID") or SAMLAuthHandler._metadata_url(request)

    @staticmethod
    @with_service_target(SSO_SESSIONS_TARGET)
    async def _load_idp_settings(cache: DualCache) -> dict[str, object]:
        metadata_url: Final = SAMLAuthHandler._env("SAML_IDP_METADATA_URL")
        metadata_xml: Final = SAMLAuthHandler._env("SAML_IDP_METADATA_XML")
        source: Final = metadata_url or metadata_xml
        if source is None:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="SAML SSO is not configured. Set SAML_IDP_METADATA_URL or SAML_IDP_METADATA_XML.",
            )

        cache_key: Final = f"{_SAML_IDP_SETTINGS_CACHE_PREFIX}:{hashlib.sha256(source.encode()).hexdigest()}"
        cached: Final = await cache.async_get_cache(key=cache_key)
        if isinstance(cached, dict):
            return cast(dict[str, object], cached)  # cast-ok: untyped python3-saml

        if metadata_url is not None:
            parsed = await asyncio.to_thread(
                OneLogin_Saml2_IdPMetadataParser.parse_remote,
                metadata_url,
                validate_cert=SAMLAuthHandler._bool_env("SAML_IDP_METADATA_VALIDATE_CERT", True),
                timeout=_SAML_METADATA_FETCH_TIMEOUT_SECONDS,
            )
        else:
            parsed = OneLogin_Saml2_IdPMetadataParser.parse(cast(str, metadata_xml))  # cast-ok: untyped python3-saml

        idp_settings: Final = cast(dict[str, object], parsed)  # cast-ok: untyped python3-saml
        if not idp_settings.get("idp"):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Could not parse an IdP entityID/SSO URL/certificate from the SAML metadata.",
            )
        await cache.async_set_cache(key=cache_key, value=idp_settings, ttl=_SAML_IDP_METADATA_TTL_SECONDS)
        return idp_settings

    @staticmethod
    def _build_settings(request: Request, idp_settings: dict[str, object]) -> dict[str, object]:
        sp_settings: Final[dict[str, object]] = {
            "strict": SAMLAuthHandler._bool_env("SAML_STRICT", True),
            "debug": False,
            "sp": {
                "entityId": SAMLAuthHandler._sp_entity_id(request),
                "assertionConsumerService": {
                    "url": SAMLAuthHandler._acs_url(request),
                    "binding": "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST",
                },
                "NameIDFormat": SAMLAuthHandler._env(
                    "SAML_SP_NAME_ID_FORMAT",
                    "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress",
                ),
            },
            "security": {
                "wantAssertionsSigned": SAMLAuthHandler._bool_env("SAML_WANT_ASSERTIONS_SIGNED", True),
                "wantMessagesSigned": SAMLAuthHandler._bool_env("SAML_WANT_MESSAGES_SIGNED", False),
                "authnRequestsSigned": SAMLAuthHandler._bool_env("SAML_AUTHN_REQUESTS_SIGNED", False),
                "wantNameId": True,
                "requestedAuthnContext": False,
                "rejectUnsolicitedResponsesWithInResponseTo": False,
            },
        }
        return OneLogin_Saml2_IdPMetadataParser.merge_settings(sp_settings, idp_settings)

    @staticmethod
    def _prepare_request_data(request: Request, post_data: Mapping[str, str] | None = None) -> dict[str, object]:
        base: Final = SAMLAuthHandler._base_url(request)
        scheme, _, host_part = base.partition("://")
        host: Final = host_part.split("/", 1)[0]
        return {
            "https": "on" if scheme == "https" else "off",
            "http_host": host,
            "script_name": "/" + SAML_CALLBACK_ROUTE,
            "get_data": dict(request.query_params),
            "post_data": post_data or {},
        }

    @staticmethod
    async def _build_auth(
        request: Request,
        cache: DualCache,
        post_data: Mapping[str, str] | None = None,
    ) -> "OneLogin_Saml2_Auth":
        if not SAML_AVAILABLE:
            raise _saml_unavailable_error()
        idp_settings: Final = await SAMLAuthHandler._load_idp_settings(cache)
        settings: Final = SAMLAuthHandler._build_settings(request, idp_settings)
        request_data: Final = SAMLAuthHandler._prepare_request_data(request, post_data)
        try:
            return OneLogin_Saml2_Auth(request_data, old_settings=settings)
        except Exception as e:  # noqa: BLE001 - toolkit exposes no common exception base; fail closed
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Invalid SAML configuration: {e}",
            )

    @staticmethod
    @with_service_target(SSO_SESSIONS_TARGET)
    async def build_login_redirect(
        request: Request, cache: DualCache, relay_state: str | None = None
    ) -> RedirectResponse:
        auth: Final = await SAMLAuthHandler._build_auth(request, cache)
        redirect_url: Final = cast(str, auth.login(return_to=relay_state))  # cast-ok: untyped python3-saml
        response: Final = RedirectResponse(url=redirect_url, status_code=303)
        request_id: Final = cast(str | None, auth.get_last_request_id())  # cast-ok: untyped python3-saml
        if request_id is not None:
            await cache.async_set_cache(
                key=_authn_request_key(request_id, debug=relay_state == SAML_DEBUG_RELAY_STATE),
                value="1",
                ttl=SAML_AUTHN_REQUEST_TTL_SECONDS,
            )
            secure: Final = SAMLAuthHandler._is_https(request)
            response.set_cookie(
                key=_SAML_AUTHN_STATE_COOKIE,
                value=request_id,
                max_age=SAML_AUTHN_REQUEST_TTL_SECONDS,
                httponly=True,
                secure=secure,
                samesite="none" if secure else "lax",
            )
        return response

    @staticmethod
    async def build_sp_metadata(request: Request, cache: DualCache) -> str:
        if not SAML_AVAILABLE:
            raise _saml_unavailable_error()
        idp_settings: Final = await SAMLAuthHandler._load_idp_settings(cache)
        settings: Final = SAMLAuthHandler._build_settings(request, idp_settings)
        saml_settings: Final = OneLogin_Saml2_Settings(settings, sp_validation_only=True)
        metadata: Final = cast(str, saml_settings.get_sp_metadata())  # cast-ok: untyped python3-saml
        errors: Final = cast(list[str], saml_settings.validate_metadata(metadata))  # cast-ok: untyped python3-saml
        if errors:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Invalid SP metadata: {', '.join(errors)}",
            )
        return metadata

    @staticmethod
    async def read_acs_post_data(request: Request) -> dict[str, str]:
        """Read the ACS POST form under a hard size cap before any base64/XML decoding.

        Bounds both Content-Length-declared and chunked requests so an unauthenticated
        caller cannot force unbounded buffering while decoding the SAMLResponse."""
        declared: Final = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > _SAML_MAX_POST_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="SAML response exceeds the maximum allowed size.",
            )

        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > _SAML_MAX_POST_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail="SAML response exceeds the maximum allowed size.",
                )

        return dict(parse_qsl(body.decode("utf-8", "replace")))

    @staticmethod
    def login_started_in_this_browser(request: Request) -> bool:
        """True when this browser carries the sign-in ticket `build_login_redirect` set.
        `handle_acs` rejects a response that does not answer that ticket, so call this only after it"""
        return _SAML_AUTHN_STATE_COOKIE in request.cookies

    @staticmethod
    async def handle_acs(
        request: Request, cache: DualCache, post_data: Mapping[str, str], *, require_sp_initiated: bool = False
    ) -> tuple[CustomOpenID, SSOIdentityAssertion | None] | SAMLDebugIdentity:
        auth: Final = await SAMLAuthHandler._build_auth(request, cache, post_data=post_data)
        browser_request_id: Final = request.cookies.get(_SAML_AUTHN_STATE_COOKIE)
        try:
            auth.process_response(request_id=browser_request_id)
        except Exception as e:  # noqa: BLE001 - toolkit exposes no common exception base; fail closed
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Could not process SAML response: {e}",
            )

        errors: Final = cast(list[str], auth.get_errors())  # cast-ok: untyped python3-saml
        if errors or not auth.is_authenticated():
            reason: Final = auth.get_last_error_reason()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"SAML authentication failed: {reason or ', '.join(errors)}",
            )

        debug: Final = post_data.get("RelayState") == SAML_DEBUG_RELAY_STATE
        if (require_sp_initiated or debug) and SAMLAuthHandler._response_in_response_to(auth) is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Debug sign-in must start from the debugger."
                if debug
                else "CLI/Claude Code sign-in must start from the CLI.",
            )
        await SAMLAuthHandler._enforce_response_binding(auth, cache, browser_request_id, debug=debug)
        attributes: Final = cast(dict[str, list[str]], auth.get_attributes())  # cast-ok: untyped python3-saml
        name_id: Final = cast(str | None, auth.get_nameid())  # cast-ok: untyped python3-saml
        user: Final = SAMLAuthHandler._map_attributes(attributes, name_id)
        if debug:
            return SAMLDebugIdentity(user.model_dump(mode="json", exclude_none=True), attributes)
        return user, SAMLAuthHandler._retained_assertion(auth)

    @staticmethod
    def _retained_assertion(auth: "OneLogin_Saml2_Auth") -> SSOIdentityAssertion | None:
        """The one signed ``<saml:Assertion>`` the validated response carried, serialized on its own
        so its enveloped signature still verifies at the IdP's token endpoint. Retention is optional
        egress material, so a failure here is logged and the validated login goes on without it."""
        try:
            return SAMLAuthHandler._parse_retained_assertion(auth)
        except Exception as e:  # noqa: BLE001 - lxml and python3-saml expose no common base; capture must not block login
            verbose_proxy_logger.warning(
                "SAML login validated but its assertion could not be retained for oauth2_id_jag MCP servers: %s", e
            )
            return None

    @staticmethod
    def _parse_retained_assertion(auth: "OneLogin_Saml2_Auth") -> SSOIdentityAssertion | None:
        xml: Final = cast(bytes | None, auth.get_last_response_xml())  # cast-ok: untyped python3-saml
        if not xml:
            verbose_proxy_logger.warning(
                "SAML login validated but the response XML was not retained, so this user has no identity "
                "assertion for oauth2_id_jag MCP servers."
            )
            return None
        root: Final = OneLogin_Saml2_XML.to_etree(xml)
        assertions: Final = OneLogin_Saml2_XML.query(root, "//saml:Assertion")
        if len(assertions) != 1:
            encrypted: Final = OneLogin_Saml2_XML.query(root, "//saml:EncryptedAssertion")
            verbose_proxy_logger.warning(
                "SAML login validated but the response carried %d plaintext saml:Assertion elements and %d "
                "saml:EncryptedAssertion elements, so no identity assertion was retained for oauth2_id_jag MCP "
                "servers. Those servers need exactly one signed, unencrypted assertion from the IdP.",
                len(assertions),
                len(encrypted),
            )
            return None
        issuers: Final = OneLogin_Saml2_XML.query(assertions[0], "./saml:Issuer")
        issuer: Final = cast(str | None, issuers[0].text) if issuers else None  # cast-ok: untyped python3-saml
        not_on_or_after: Final = auth.get_last_assertion_not_on_or_after()
        return assertion_from_saml_login(
            assertion_xml=cast(bytes, OneLogin_Saml2_XML.to_string(assertions[0], encoding="utf-8")),  # cast-ok: saml
            not_on_or_after=not_on_or_after if isinstance(not_on_or_after, int) else None,
            issuer=issuer,
        )

    @staticmethod
    def _replay_guard_ttl(auth: "OneLogin_Saml2_Auth") -> int:
        not_on_or_after: Final = auth.get_last_assertion_not_on_or_after()
        if not isinstance(not_on_or_after, int):
            return _SAML_REPLAY_GUARD_DEFAULT_TTL_SECONDS
        remaining: Final = not_on_or_after - int(time.time())
        return min(
            max(remaining, _SAML_REPLAY_GUARD_DEFAULT_TTL_SECONDS),
            _SAML_REPLAY_GUARD_MAX_TTL_SECONDS,
        )

    @staticmethod
    def _response_in_response_to(auth: "OneLogin_Saml2_Auth") -> str | None:
        """The request id this response answers, read from the Response element or, when the
        IdP only stamps it on the bearer SubjectConfirmationData, from there. A non-None value
        marks the response as solicited (SP-initiated) and so requiring browser binding."""
        value: Final = cast(str | None, auth.get_last_response_in_response_to())  # cast-ok: untyped python3-saml
        if value:
            return value
        xml: Final = cast(bytes | None, auth.get_last_response_xml())  # cast-ok: untyped python3-saml
        if not xml:
            return None
        root: Final = OneLogin_Saml2_XML.to_etree(xml)
        for node in OneLogin_Saml2_XML.query(root, "//saml:SubjectConfirmationData[@InResponseTo]"):
            irt = cast(str | None, node.get("InResponseTo"))  # cast-ok: untyped python3-saml
            if irt:
                return irt
        return None

    @staticmethod
    @with_service_target(SSO_SESSIONS_TARGET)
    async def _enforce_response_binding(
        auth: "OneLogin_Saml2_Auth",
        cache: DualCache,
        browser_request_id: str | None,
        *,
        debug: bool = False,
    ) -> None:
        in_response_to: Final = SAMLAuthHandler._response_in_response_to(auth)

        if in_response_to is not None:
            authn_key: Final = _authn_request_key(in_response_to, debug=debug)
            if await cache.async_get_cache(key=authn_key) is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="SAML response references an unknown or already-used login request.",
                )
            if browser_request_id is None or not secrets.compare_digest(browser_request_id, in_response_to):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="SAML response is not bound to this browser's login request.",
                )
        elif browser_request_id is not None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="SAML response is not bound to this browser's login request.",
            )
        elif not SAMLAuthHandler._bool_env("SAML_ALLOW_UNSOLICITED", False):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unsolicited (IdP-initiated) SAML responses are disabled.",
            )
        elif cache.redis_cache is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=(
                    "Unsolicited (IdP-initiated) SAML responses require a shared Redis cache "
                    "so the replay guard is enforced across every worker."
                ),
            )

        assertion_id: Final = cast(str | None, auth.get_last_assertion_id())  # cast-ok: untyped python3-saml
        if assertion_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="SAML assertion is missing the required ID attribute.",
            )
        consumed_key: Final = f"{_SAML_CONSUMED_ASSERTION_CACHE_PREFIX}:{assertion_id}"
        consumed_count: Final = await cache.async_increment_cache(
            key=consumed_key, value=1, ttl=SAMLAuthHandler._replay_guard_ttl(auth)
        )
        if consumed_count is not None and consumed_count > 1:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="SAML assertion has already been used (replay detected).",
            )

    @staticmethod
    def _map_attributes(attributes: Mapping[str, Sequence[str]], name_id: str | None) -> CustomOpenID:
        email = SAMLAuthHandler._attribute_value(attributes, "SAML_ATTRIBUTE_EMAIL", _EMAIL_ATTRIBUTE_CANDIDATES)
        if email is None and name_id is not None and "@" in name_id:
            email = name_id

        if email is None and SAMLAuthHandler._env("ALLOWED_EMAIL_DOMAINS") is not None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=(
                    "SAML assertion did not contain an email address, but ALLOWED_EMAIL_DOMAINS "
                    "restricts sign-in by email domain."
                ),
            )

        user_id: Final = SAMLAuthHandler._attribute_value(attributes, "SAML_ATTRIBUTE_USER_ID", ()) or name_id or email
        if user_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="SAML assertion did not contain a usable subject (NameID) or email.",
            )

        first_name: Final = SAMLAuthHandler._attribute_value(
            attributes, "SAML_ATTRIBUTE_FIRST_NAME", _FIRST_NAME_ATTRIBUTE_CANDIDATES
        )
        last_name: Final = SAMLAuthHandler._attribute_value(
            attributes, "SAML_ATTRIBUTE_LAST_NAME", _LAST_NAME_ATTRIBUTE_CANDIDATES
        )
        role_values: Final = SAMLAuthHandler._attribute_values(
            attributes, "SAML_ATTRIBUTE_ROLE", _ROLE_ATTRIBUTE_CANDIDATES
        )
        team_ids: Final = SAMLAuthHandler._attribute_values(
            attributes, "SAML_ATTRIBUTE_TEAM_IDS", _TEAM_IDS_ATTRIBUTE_CANDIDATES
        )

        display_name: Final = " ".join(part for part in (first_name, last_name) if part) or email

        verbose_proxy_logger.info(
            "SAML login: subject=%s, email=%s, attributes=%s", user_id, email, list(attributes.keys())
        )

        try:
            return CustomOpenID(
                id=user_id,
                email=email,
                first_name=first_name,
                last_name=last_name,
                display_name=display_name,
                picture=None,
                provider="saml",
                team_ids=team_ids,
                user_role=get_litellm_user_role(role_values),
            )
        except ValidationError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"SAML assertion contained an invalid subject or email: {e}",
            )

    @staticmethod
    def _attribute_value(
        attributes: Mapping[str, Sequence[str]],
        env_override: str,
        candidates: tuple[str, ...],
    ) -> str | None:
        values: Final = SAMLAuthHandler._attribute_values(attributes, env_override, candidates)
        return values[0] if values else None

    @staticmethod
    def _attribute_values(
        attributes: Mapping[str, Sequence[str]],
        env_override: str,
        candidates: tuple[str, ...],
    ) -> list[str]:
        override: Final = SAMLAuthHandler._env(env_override)
        keys: Final = (override, *candidates) if override else candidates
        for key in keys:
            values = attributes.get(key)
            if values:
                return [v for v in values if v]
        return []
