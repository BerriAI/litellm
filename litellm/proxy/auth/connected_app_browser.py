import hashlib
import html
import json
import re
import secrets
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import jwt
from fastapi import Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import TypeAdapter

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.proxy.auth.connected_app_oauth import (
    CONNECTED_APP_CONTRACT,
    NO_STORE,
    configured_issuer,
    feature_enabled,
    repository,
    router,
)
from litellm.proxy.db.connected_app_tokens import approved_scopes, credential_digest, new_secret
from litellm.proxy.db.connected_apps import (
    ConnectedAppMembershipDenied,
    ConnectedAppPolicyUnavailable,
    ConnectedAppRepository,
)

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

_BROWSER_COOKIE: Final = "litellm_connected_authorize"
_BROWSER_PATH: Final = "/connected_apps/authorize"
_KEYS: Final = frozenset(CONNECTED_APP_CONTRACT["$defs"]["AuthorizeQuery"]["required"])
_SCOPES: Final = frozenset(CONNECTED_APP_CONTRACT["$defs"]["Capability"]["properties"]["scopes_supported"]["const"])
_BASE64URL: Final = re.compile(r"[A-Za-z0-9_-]{43}", re.ASCII)
_SECURITY_HEADERS: Final = {
    **NO_STORE,
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
}


def _page(message: str, status: int) -> HTMLResponse:
    return HTMLResponse(
        f"<!doctype html><title>LiteLLM authorization</title><p>{html.escape(message)}</p>",
        status_code=status,
        headers=_SECURITY_HEADERS,
    )


def _callback(
    redirect_uri: str, *, state: str, iss: str, code: str | None = None, error: str | None = None
) -> RedirectResponse:
    target: Final = urlsplit(redirect_uri)
    existing: Final = [
        (key, value)
        for key, value in parse_qsl(target.query, keep_blank_values=True)
        if key not in {"code", "state", "iss", "error", "error_description"}
    ]
    parameters: Final = {"state": state, "iss": iss, **({"code": code} if code is not None else {"error": error})}
    return RedirectResponse(
        urlunsplit(target._replace(query=urlencode([*existing, *parameters.items()]))),
        status_code=303,
        headers=_SECURITY_HEADERS,
    )


def _flow_hash(nonce: str) -> str:
    return hashlib.sha256(b"litellm-connected-browser-v1\0" + nonce.encode()).hexdigest()


def _authorize_query(request: Request, issuer: str) -> Mapping[str, str] | None:
    items: Final = request.query_params.multi_items()
    params: Final = dict(items)
    if len(items) != len(params) or params.keys() != _KEYS:
        return None
    scopes: Final = params["scope"].split(" ")
    if (params["response_type"], params["code_challenge_method"], params["resource"]) != ("code", "S256", issuer):
        return None
    if not 0 < len(params["state"]) <= 512 or not 0 < len(params["redirect_uri"]) <= 2048:
        return None
    if not _BASE64URL.fullmatch(params["code_challenge"]) or not _BASE64URL.fullmatch(params["dpop_jkt"]):
        return None
    if not params["client_id"].startswith("llmca_client_") or not _BASE64URL.fullmatch(params["client_id"][13:]):
        return None
    if len(scopes) != len(set(scopes)) or not set(scopes) <= _SCOPES:
        return None
    return params


async def begin_authorization(request: Request) -> Response:
    if not feature_enabled():
        return _page("Connected apps are disabled", 404)
    try:
        issuer: Final = configured_issuer()
        params: Final = _authorize_query(request, issuer)
        if params is None:
            return _page("Invalid connected authorization request", 400)
        nonce: Final = secrets.token_urlsafe(32)
        async with repository().transaction() as tx:
            client: Final = await tx.query_first(
                """SELECT c.redirect_uri, c.dpop_jkt, to_json(c.allowed_scopes) AS scopes
                   FROM "LiteLLM_ConnectedAppClient" c JOIN "LiteLLM_ConnectedAppGateway" g
                     ON g.instance_id = c.gateway_id
                   WHERE c.client_id = $1 AND c.disabled_at IS NULL AND g.issuer = $2 AND g.resource = $2
                   FOR SHARE OF c""",
                params["client_id"],
                issuer,
            )
            if client is None or params["redirect_uri"] != client["redirect_uri"]:
                return _page("The application or its callback is not approved", 400)
            if params["dpop_jkt"] != client["dpop_jkt"]:
                return _callback(params["redirect_uri"], error="invalid_request", state=params["state"], iss=issuer)
            ceiling: Final = set(approved_scopes(client["scopes"]))
            selected: Final = [scope for scope in params["scope"].split(" ") if scope in ceiling]
            if not selected:
                return _callback(params["redirect_uri"], error="invalid_scope", state=params["state"], iss=issuer)
            await tx.execute_raw(
                """INSERT INTO "LiteLLM_ConnectedAppBrowserFlow" (nonce_hash, client_id, parameters, expires_at)
                   VALUES (decode($1, 'hex'), $2, $3::text::jsonb, now() + interval '10 minutes')""",
                _flow_hash(nonce),
                params["client_id"],
                json.dumps({**params, "scope": " ".join(selected)}),
            )
        response: Final = RedirectResponse(f"{issuer}{_BROWSER_PATH}", status_code=303, headers=_SECURITY_HEADERS)
        response.set_cookie(
            _BROWSER_COOKIE,
            nonce,
            max_age=600,
            secure=True,
            httponly=True,
            samesite="lax",
            path=urlsplit(issuer).path + _BROWSER_PATH,
        )
    except ConnectedAppPolicyUnavailable:
        return _page("Connected authorization is unavailable", 503)
    else:
        return response


def _browser_identity(request: Request) -> tuple[str, str, str, datetime] | None:
    from litellm.proxy.proxy_server import master_key

    token: Final = request.cookies.get("token")
    if not token or not master_key:
        return None
    try:
        claims: Final = jwt.decode(token, master_key, algorithms=["HS256"], options={"require": ["exp"]})
    except jwt.InvalidTokenError:
        return None
    user, key, method, expiry = (claims.get(name) for name in ("user_id", "key", "login_method", "exp"))
    if not isinstance(user, str) or not user or user == LITELLM_PROXY_ADMIN_NAME:
        return None
    if not isinstance(key, str) or not key.startswith("sk-") or method not in ("sso", "username_password"):
        return None
    if type(expiry) is not int or claims.get("password_reset_required") is True or claims.get("type") is not None:
        return None
    try:
        return user, hashlib.sha256(key.encode()).hexdigest(), method, datetime.fromtimestamp(expiry, timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


async def _eligible_contexts(
    tx: "PrismaTransaction",
    client_id: str,
    user_id: str,
    key_hash: str,
    method: str,
) -> tuple[Sequence[str], bool]:
    row: Final = await tx.query_first(
        """SELECT c.allow_personal_context, to_json(u.teams) AS teams, c.allowed_team_ids
           FROM "LiteLLM_UserTable" u
           JOIN "LiteLLM_VerificationToken" k ON u.user_id = k.user_id
           JOIN "LiteLLM_ConnectedAppClient" c ON c.client_id = $1
           WHERE k.token = $2 AND u.user_id = $3 AND k.team_id = 'litellm-dashboard'
             AND k.expires > clock_timestamp() AND k.blocked IS DISTINCT FROM true
             AND k.created_at >= u.created_at AND c.disabled_at IS NULL
             AND u.metadata->'scim_active' IS DISTINCT FROM 'false'::jsonb
             AND u.password_reset_required IS DISTINCT FROM true
             AND k.metadata->'password_reset_required' IS DISTINCT FROM 'true'::jsonb
             AND k.metadata->>'login_method' = $4
             AND ($4 <> 'sso' OR (
                (u.user_id = k.metadata->>'connected_app_sso_id' OR u.sso_user_id = k.metadata->>'connected_app_sso_id')
                AND 1 = (SELECT count(*) FROM "LiteLLM_UserTable" candidate
                         WHERE candidate.user_id = k.metadata->>'connected_app_sso_id'
                            OR candidate.sso_user_id = k.metadata->>'connected_app_sso_id')
             ))""",
        client_id,
        key_hash,
        user_id,
        method,
    )
    roster: Final = as_object_list(row["teams"]) if row is not None else None
    if row is None or roster is None:
        raise ConnectedAppMembershipDenied("Named browser login is unavailable")
    teams: Final = await tx.query_raw(
        """SELECT team_id FROM "LiteLLM_TeamTable"
           WHERE team_id = ANY(ARRAY(SELECT jsonb_array_elements_text($1::text::jsonb)))
             AND connected_app_roster_member(members_with_roles, $2)
           ORDER BY team_id""",
        json.dumps(row["teams"]),
        user_id,
    )
    roster_ids: Final = {str(team["team_id"]) for team in teams}
    if roster_ids != set(roster):
        raise ConnectedAppMembershipDenied("Team membership evidence does not agree")
    ceiling: Final = row["allowed_team_ids"]
    allowed: Final = sorted(
        team for team in roster_ids if ceiling is None or (isinstance(ceiling, list) and team in ceiling)
    )
    return allowed, not allowed and row["allow_personal_context"] is True


async def _read_context_selection(request: Request, nonce: str) -> str | None | HTMLResponse:
    if request.method != "POST":
        return None
    fields: Final = (await request.form()).multi_items()
    if len(fields) != 2 or {key for key, _ in fields} != {"confirm", "context"}:
        return _page("Invalid team selection", 400)
    values: Final = dict(fields)
    context: Final = values["context"]
    if values["confirm"] != nonce or not isinstance(context, str):
        return _page("Invalid authorization confirmation", 400)
    return context


@router.api_route("/authorize", methods=["GET", "POST"])
async def resume_authorization(request: Request) -> Response:
    if not feature_enabled():
        return _page("Connected apps are disabled", 404)
    nonce: Final = request.cookies.get(_BROWSER_COOKIE)
    if nonce is None or not _BASE64URL.fullmatch(nonce):
        return _page("This authorization request is no longer available", 400)
    try:
        issuer: Final = configured_issuer()
        browser: Final = _browser_identity(request)
        if browser is None:
            if "token" in request.cookies:
                return _page("Sign out of the Gateway and sign in with a named user", 403)
            resume: Final = urlsplit(issuer).path + _BROWSER_PATH
            return RedirectResponse(
                f"{issuer}/sso/key/generate?{urlencode({'return_to': resume})}",
                status_code=303,
                headers=_SECURITY_HEADERS,
            )
        user_id, key_hash, method, deadline = browser
        selected: Final = await _read_context_selection(request, nonce)
        if isinstance(selected, HTMLResponse):
            return selected

        async def authorize_context(tx: "PrismaTransaction") -> Response:
            flow: Final = await tx.query_first(
                """SELECT client_id, parameters::text FROM "LiteLLM_ConnectedAppBrowserFlow"
                   WHERE nonce_hash = decode($1, 'hex') AND expires_at > clock_timestamp()""",
                _flow_hash(nonce),
            )
            if flow is None:
                return _page("This authorization request is no longer available", 400)
            params: Final = TypeAdapter(dict[str, str]).validate_json(str(flow["parameters"]))
            client_id: Final = str(flow["client_id"])
            teams, personal = await _eligible_contexts(tx, client_id, user_id, key_hash, method)
            if selected is None:
                choices: Final = (
                    '<button name="context" value="personal">Personal</button>'
                    if personal
                    else "".join(
                        f'<button name="context" value="{html.escape("team:" + team)}">{html.escape(team)}</button>'
                        for team in teams
                    )
                )
                if not choices:
                    return _page("No approved context is available to this account", 403)
                return HTMLResponse(
                    f"<!doctype html><title>LiteLLM authorization</title><h1>Choose a context</h1>"
                    f"<p>Approve {html.escape(urlsplit(params['redirect_uri']).netloc)}</p>"
                    f'<form method="post"><input type="hidden" name="confirm" value="{nonce}">{choices}</form>',
                    headers=_SECURITY_HEADERS,
                )
            team_id: Final = selected.removeprefix("team:") if selected.startswith("team:") else None
            if not ((selected == "personal" and personal) or (team_id is not None and team_id in teams)):
                return _page("The selected context is not available", 403)
            identity: Final = await ConnectedAppRepository.lock_identity(tx, client_id, user_id, team_id)
            consumed: Final = await tx.execute_raw(
                """DELETE FROM "LiteLLM_ConnectedAppBrowserFlow"
                   WHERE nonce_hash = decode($1, 'hex') AND expires_at > clock_timestamp()""",
                _flow_hash(nonce),
            )
            if consumed != 1:
                return _page("This authorization request is no longer available", 400)
            code: Final = new_secret("llmca_code_")
            inserted: Final = await tx.execute_raw(
                """INSERT INTO "LiteLLM_ConnectedAppCode"
                   (code_hash, client_id, subject_id, team_incarnation_id, redirect_uri, issuer, resource, scopes,
                    dpop_jkt, pkce_challenge, security_epoch, expires_at, grant_deadline)
                   SELECT decode($1, 'hex'), c.client_id, $2::text::uuid, $3::text::uuid, c.redirect_uri, $4, $4,
                          ARRAY(SELECT jsonb_array_elements_text($5::text::jsonb)), c.dpop_jkt, $6, $7::bigint,
                          clock_timestamp() + interval '60 seconds', least($8::timestamptz, now() + interval '12 hours')
                   FROM "LiteLLM_ConnectedAppClient" c WHERE c.client_id = $9 AND c.dpop_jkt = $10 AND c.redirect_uri = $11
                     AND $8::timestamptz > clock_timestamp()""",
                credential_digest("llmca_code_", code),
                identity.subject_id,
                identity.team_incarnation_id,
                issuer,
                json.dumps(params["scope"].split(" ")),
                params["code_challenge"],
                identity.security_epoch,
                deadline.isoformat(),
                client_id,
                params["dpop_jkt"],
                params["redirect_uri"],
            )
            if inserted != 1:
                raise ConnectedAppMembershipDenied("The login or application configuration changed")
            response: Final = _callback(params["redirect_uri"], code=code, state=params["state"], iss=issuer)
            response.delete_cookie(
                _BROWSER_COOKIE, path=urlsplit(issuer).path + _BROWSER_PATH, secure=True, httponly=True, samesite="lax"
            )
            return response

        return await repository().issue(authorize_context)
    except ConnectedAppMembershipDenied:
        return _page("Named browser login or team membership evidence is unavailable", 403)
    except ConnectedAppPolicyUnavailable:
        return _page("Connected authorization is unavailable", 503)
