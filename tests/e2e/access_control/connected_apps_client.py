import argparse
import json
import logging
import os
import secrets
import ssl
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import httpx
import jwt
import psycopg
from cryptography.hazmat.primitives.asymmetric import ec
from playwright.sync_api import sync_playwright

from litellm.proxy.auth.connected_app_proofs import sha256_b64
from litellm.proxy.utils import hash_password

CALLBACK = "https://moyai.localhost/callback"
ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
logger = logging.getLogger(__name__)


def key():
    private = ec.generate_private_key(ec.SECP256R1())
    public = jwt.algorithms.ECAlgorithm.to_jwk(private.public_key(), as_dict=True)
    jwk = {field: public[field] for field in ("kty", "crv", "x", "y")}
    thumbprint = sha256_b64(json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode())
    return private, jwk, thumbprint


def check(response, expected):
    logger.info("%s %s %d", response.request.method, response.request.url.path, response.status_code)
    assert response.status_code == expected, f"Expected HTTP {expected}, got {response.status_code}"
    return response


def run(base, certificate, screenshots, model):
    installation = str(uuid4())
    user = f"connected-qualification-{installation}"
    email = f"{user}@example.test"
    password = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(32)
    state = secrets.token_urlsafe(32)
    scopes = ["identity:read"] + (["models:read", "models:invoke"] if model else [])
    assertion_key, assertion_jwk, assertion_jkt = key()
    proof_key, proof_jwk, proof_jkt = key()

    def proof(method, path, access=None):
        claims = {"htm": method, "htu": base + path, "iat": int(time.time()), "jti": str(uuid4())}
        if access:
            claims["ath"] = sha256_b64(access.encode())
        return jwt.encode(claims, proof_key, algorithm="ES256", headers={"typ": "dpop+jwt", "jwk": proof_jwk})

    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute(
            """INSERT INTO "LiteLLM_UserTable" (user_id, user_email, password, user_role, updated_at, last_breach_check_at)
               VALUES (%s, %s, %s, 'internal_user', now(), now())""",
            (user, email, hash_password(password)),
        )

    tls = ssl.create_default_context(cafile=certificate)
    with httpx.Client(base_url=base, verify=tls, timeout=60) as http:
        local = os.environ.get("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE") == "local"
        metadata = check(http.get("/.well-known/oauth-authorization-server"), 200).json()
        discovered = metadata.get("connected_apps")
        if local:
            assert discovered["qualification"] is True and discovered["issuer"] == base
        else:
            assert discovered is None
        approval = check(
            http.post(
                "/connected_apps/clients",
                headers={"Authorization": "Bearer " + os.environ["LITELLM_MASTER_KEY"]},
                json={
                    "registration": {
                        "protocol_version": 1,
                        "installation_id": installation,
                        "redirect_uri": CALLBACK,
                        "client_auth_jwk": assertion_jwk,
                        "client_auth_jkt": assertion_jkt,
                        "dpop_jwk": proof_jwk,
                        "dpop_jkt": proof_jkt,
                    },
                    "scopes": scopes,
                    "allowed_team_ids": None,
                    "allow_personal_context": True,
                },
            ),
            201,
        ).json()
        assert approval["installation_id"] == installation
        client = approval["client_id"]

        def protocol(path, **fields):
            now = int(time.time())
            assertion = jwt.encode(
                {"iss": client, "sub": client, "aud": base, "iat": now, "exp": now + 60, "jti": str(uuid4())},
                assertion_key,
                algorithm="ES256",
                headers={"kid": assertion_jkt, "typ": "client-authentication+jwt"},
            )
            return http.post(
                path,
                data={
                    **fields,
                    "client_id": client,
                    "client_assertion": assertion,
                    "client_assertion_type": ASSERTION_TYPE,
                },
                headers={"DPoP": proof("POST", path)},
            )

        pairing = check(
            protocol("/connected_apps/pairing/verify", installation_id=installation, protocol_version="1"),
            200,
        ).json()
        if local:
            assert pairing["connected_apps"] == discovered
        query = urlencode(
            {
                "response_type": "code",
                "client_id": client,
                "redirect_uri": CALLBACK,
                "resource": base,
                "scope": " ".join(scopes),
                "state": state,
                "code_challenge": sha256_b64(verifier.encode()),
                "code_challenge_method": "S256",
                "dpop_jkt": proof_jkt,
            }
        )
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(ignore_https_errors=True)
            page.route(CALLBACK + "**", lambda route: route.fulfill(status=200, body="Callback received"))
            page.goto(base + "/authorize?" + query)
            assert page.url.rstrip("/") == base + "/ui/login"
            username = page.locator('[name="username"]')
            username.wait_for()
            if screenshots:
                page.screenshot(path=screenshots / "login.png")
            username.fill(email)
            page.locator('[name="password"]').fill(password)
            page.locator("form").filter(has=page.locator('[name="password"]')).locator('button[type="submit"]').click()
            personal = page.get_by_role("button", name="Personal")
            personal.wait_for()
            if screenshots:
                page.screenshot(path=screenshots / "context.png")
            with page.expect_response(
                lambda r: r.url == base + "/connected_apps/authorize" and r.request.method == "POST",
            ) as response:
                personal.click()
            assert response.value.status == 303
            callback = httpx.URL(response.value.headers["location"])
            assert str(callback.copy_with(query=None)) == CALLBACK
            assert callback.params["iss"] == base and callback.params["state"] == state
            code = callback.params["code"]
            browser.close()

        token = check(
            protocol(
                "/token",
                grant_type="authorization_code",
                code=code,
                redirect_uri=CALLBACK,
                resource=base,
                code_verifier=verifier,
            ),
            200,
        ).json()
        access = token["access_token"]

        def headers(method, path, access_token):
            return {"Authorization": "DPoP " + access_token, "DPoP": proof(method, path, access_token)}

        me = "/connected_apps/me"
        denied = check(http.get(me, headers={"Authorization": "Bearer " + access}), 401)
        assert denied.headers["x-litellm-connected-app-admission"] == "denied"
        proof_headers = headers("GET", me, access)
        identity = check(http.get(me, headers=proof_headers), 200).json()
        replay = check(http.get(me, headers=proof_headers), 401)
        assert "invalid_dpop_proof" in replay.headers["www-authenticate"]
        assert identity["context_kind"] == "personal" and identity["team_id"] is None

        if model:
            listing = check(http.get("/v1/models", headers=headers("GET", "/v1/models", access)), 200).json()
            assert model in {entry["id"] for entry in listing["data"]}
            for path, payload, response_key in (
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hello."}]}, "choices"),
                ("/v1/responses", {"input": "Say hello.", "store": False}, "output"),
                ("/v1/responses/compact", {"input": [{"role": "user", "content": "Say hello."}]}, "output"),
            ):
                result = check(
                    http.post(path, json={"model": model, **payload}, headers=headers("POST", path, access)), 200
                )
                assert result.json()[response_key]

        refresh = check(
            protocol("/token", grant_type="refresh_token", refresh_token=token["refresh_token"], resource=base),
            200,
        ).json()
        assert refresh["refresh_token"] == token["refresh_token"]
        assert refresh["grant_expires_at"] == token["grant_expires_at"]
        access = refresh["access_token"]
        assert check(http.get(me, headers=headers("GET", me, access)), 200).json() == identity
        check(protocol("/revoke", token=refresh["refresh_token"]), 200)
        check(http.get(me, headers=headers("GET", me, access)), 401)
    logger.info("Connected-app protocol round trip passed")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Run against a disposable local connected-app Gateway and database")
    parser.add_argument("--base", default="https://localhost:45443")
    parser.add_argument("--certificate", required=True, type=Path)
    parser.add_argument("--screenshots", type=Path, help="Existing directory for optional browser evidence")
    parser.add_argument("--model", help="Also require all four connected model routes to work with this real model")
    args = parser.parse_args()
    base = urlsplit(args.base)
    if (
        base.scheme != "https"
        or base.hostname not in {"localhost", "127.0.0.1"}
        or base.path not in ("", "/")
        or base.query
        or base.fragment
        or base.username
        or base.password
    ):
        parser.error("Use an HTTPS loopback origin with no path, credentials, query, or fragment")
    run(args.base.rstrip("/"), args.certificate, args.screenshots, args.model)


if __name__ == "__main__":
    main()
