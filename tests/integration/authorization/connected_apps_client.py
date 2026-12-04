import argparse
import io
import json
import logging
import os
import secrets
import ssl
import time
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import httpx
import jwt
import psycopg
from psycopg import sql
from cryptography.hazmat.primitives.asymmetric import ec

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


def verify_mcp_permission_change(
    http: httpx.Client,
    team: str,
    admin_headers: Mapping[str, str],
    ordinary_headers: Mapping[str, str],
    connected_headers: Callable[[], Mapping[str, str]],
) -> None:
    check(
        http.post(
            "/team/update",
            headers=admin_headers,
            json={"team_id": team, "object_permission": {"mcp_servers": ["no-mcp-servers"]}},
        ),
        200,
    )
    deadline = time.monotonic() + 30
    while True:
        ordinary_status = http.get("/mcp-rest/tools/list", headers=ordinary_headers).status_code
        connected_status = http.get("/mcp-rest/tools/list", headers=connected_headers()).status_code
        if ordinary_status == connected_status == 403:
            return
        assert ordinary_status in (200, 403) and connected_status in (200, 403)
        assert time.monotonic() < deadline, (ordinary_status, connected_status)
        time.sleep(0.25)


def run(
    base, certificate, screenshots, model, *, peer=None, team_context=False, filesystem=None, skills=False, agent=False
):
    from playwright.sync_api import sync_playwright

    installation = str(uuid4())
    user = f"connected-qualification-{installation}"
    email = f"{user}@example.test"
    team = f"qualification-team-{installation}" if team_context else None
    password = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(32)
    state = secrets.token_urlsafe(32)
    scopes = ["identity:read"] + (["models:read", "models:invoke"] if model else [])
    if filesystem is not None:
        scopes += ["mcp:read", "mcp:invoke"]
    if skills:
        scopes += ["skills:read"]
    if agent:
        scopes += ["agents:read", "agents:invoke"]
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
        if team is not None:
            db.execute(
                """INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles, updated_at)
                   VALUES (%s, jsonb_build_array(jsonb_build_object('user_id', %s::text, 'role', 'user')), now())""",
                (team, user),
            )
            db.execute('UPDATE "LiteLLM_UserTable" SET teams = ARRAY[%s] WHERE user_id = %s', (team, user))
            if filesystem is not None:
                db.execute(
                    """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers)
                       VALUES (%s, ARRAY['qualification-filesystem'])""",
                    (installation,),
                )
                db.execute(
                    'UPDATE "LiteLLM_TeamTable" SET object_permission_id = %s WHERE team_id = %s',
                    (installation, team),
                )

    tls = ssl.create_default_context(cafile=certificate)
    with httpx.Client(base_url=base, verify=tls, timeout=60) as http:
        admin = {"Authorization": "Bearer " + os.environ["LITELLM_MASTER_KEY"]}
        skill_name = f"qualification-{installation}"
        skill_text = f"---\nname: {skill_name}\ndescription: Connected qualification\n---\n# Local qualification\n"
        if skills:
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as contents:
                contents.writestr("SKILL.md", skill_text)
            check(
                http.post(
                    "/skill-hub/skills/upload",
                    headers=admin,
                    files={"file": ("skill.zip", archive.getvalue(), "application/zip")},
                ),
                200,
            )
        registered_agent = None
        if agent:
            registered_agent = check(
                http.post(
                    "/v1/agents",
                    headers=admin,
                    json={
                        "agent_name": f"qualification-{installation}",
                        "agent_card_params": {
                            "protocolVersion": "0.3",
                            "name": "Qualification agent",
                            "description": "Real model-backed agent",
                            "version": "1.0.0",
                            "skills": [
                                {"id": "chat", "name": "Chat", "description": "Reply with text", "tags": ["chat"]}
                            ],
                        },
                        "litellm_params": {"custom_llm_provider": "openai", "model": "gpt-4.1-mini"},
                    },
                ),
                200,
            ).json()["agent_id"]
        if skills or registered_agent is not None:
            with psycopg.connect(os.environ["DATABASE_URL"]) as db:
                db.execute(
                    """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, skills, agents)
                       VALUES (%s, %s, %s)
                       ON CONFLICT (object_permission_id) DO UPDATE
                       SET skills = excluded.skills, agents = excluded.agents""",
                    (installation, [skill_name] if skills else [], [registered_agent] if registered_agent else []),
                )
                table, identity_field = ("LiteLLM_TeamTable", "team_id") if team else ("LiteLLM_UserTable", "user_id")
                db.execute(
                    sql.SQL("UPDATE {} SET object_permission_id = %s WHERE {} = %s").format(
                        sql.Identifier(table), sql.Identifier(identity_field)
                    ),
                    (installation, team or user),
                )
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
                    "allowed_team_ids": [team] if team is not None else None,
                    "allow_personal_context": team is None,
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
            context = page.get_by_role("button", name=team or "Personal")
            context.wait_for()
            if screenshots:
                page.screenshot(path=screenshots / "context.png")
            with page.expect_response(
                lambda r: r.url == base + "/connected_apps/authorize" and r.request.method == "POST",
            ) as response:
                context.click()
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
        assert identity["context_kind"] == ("team" if team else "personal") and identity["team_id"] == team

        if skills:
            path = "/skill-hub/skills"
            listing = check(http.get(path, headers=headers("GET", path, access)), 200).json()
            assert set(listing) == {"skills", "count", "next_offset", "tags"}
            assert skill_name in {skill["name"] for skill in listing["skills"]}
            detail = f"{path}/{skill_name}"
            assert check(http.get(detail, headers=headers("GET", detail, access)), 200).json()["name"] == skill_name
            archive_path = f"{detail}/archive"
            proof_headers = headers("GET", archive_path, access)
            response = check(http.get(archive_path, headers=proof_headers), 200)
            assert response.headers["content-type"] == "application/zip"
            assert response.headers["content-disposition"].startswith("attachment;") and response.headers["etag"]
            with zipfile.ZipFile(io.BytesIO(response.content)) as contents:
                assert b"# Local qualification" in contents.read("SKILL.md")
            replay = check(http.get(archive_path, headers=proof_headers), 401)
            assert "invalid_dpop_proof" in replay.headers["www-authenticate"]
            assert replay.headers["x-litellm-connected-app-admission"] == "denied"
            logger.info("Connected Skills Hub list, detail, ZIP, and proof replay denial passed")

        if agent:
            path = "/v1/agents"
            listing = check(http.get(path, headers=headers("GET", path, access)), 200).json()
            assert isinstance(listing, list)
            entry = next(item for item in listing if item["agent_id"] == registered_agent)
            assert set(entry) == {"agent_id", "name", "description", "card_url", "capabilities", "skills"}
            card_path = entry["card_url"]
            legacy_card_path = card_path.replace("agent-card.json", "agent.json")
            card = check(http.get(card_path, headers=headers("GET", card_path, access)), 200).json()
            assert (
                card == check(http.get(legacy_card_path, headers=headers("GET", legacy_card_path, access)), 200).json()
            )
            send_path = f"/a2a/{registered_agent}"
            assert card["url"] == base + send_path and card["protocolVersion"] == "0.3.0"
            assert not any(card["capabilities"].values())
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "message/send",
                "params": {
                    "message": {
                        "kind": "message",
                        "role": "user",
                        "messageId": installation,
                        "parts": [{"kind": "text", "text": "Reply with one word: hello."}],
                    }
                },
            }
            refusal = check(
                http.post(
                    send_path, headers=headers("POST", send_path, access), json={**payload, "method": "message/stream"}
                ),
                400,
            )
            assert refusal.headers["x-litellm-connected-app-admission"] == "denied"
            sent = check(http.post(send_path, headers=headers("POST", send_path, access), json=payload), 200).json()
            assert sent["jsonrpc"] == "2.0" and sent["id"] == 1 and sent["result"]["kind"] in {"task", "message"}
            logger.info("Connected A2A list, both cards, live model send, and stream denial passed")

        if filesystem is not None:
            list_path = "/mcp-rest/tools/list"
            call_path = "/mcp-rest/tools/call"
            listing = check(http.get(list_path, headers=headers("GET", list_path, access)), 200).json()
            assert set(listing) == {"tools", "error", "message"} and listing["error"] is None
            assert listing["tools"] and all(
                isinstance(tool["inputSchema"], dict)
                and tool["mcp_info"]["server_id"] == "qualification-filesystem"
                and set(tool["mcp_info"]) <= {"server_id", "server_name", "alias"}
                for tool in listing["tools"]
            )
            ordinary_key = check(
                http.post("/key/generate", headers=admin, json={"user_id": user, "team_id": team, "duration": "15m"}),
                200,
            ).json()["key"]
            ordinary_headers = {"Authorization": "Bearer " + ordinary_key}

            ordinary_tools = check(http.get(list_path, headers=ordinary_headers), 200).json()["tools"]
            assert {
                tool["name"] for tool in ordinary_tools if tool["mcp_info"]["server_id"] == "qualification-filesystem"
            } == {tool["name"] for tool in listing["tools"]}
            logger.info("Connected filesystem MCP tools with inputSchema: %d", len(listing["tools"]))
            tools = {tool["name"].rsplit("-", 1)[-1]: tool["name"] for tool in listing["tools"]}
            target = filesystem / f"{installation}.txt"
            marker = f"Connected Gateway filesystem qualification {installation}"

            def call(tool, arguments):
                return http.post(
                    call_path,
                    json={"server_id": "qualification-filesystem", "name": tools[tool], "arguments": arguments},
                    headers=headers("POST", call_path, access),
                )

            written = check(call("write_file", {"path": str(target), "content": marker}), 200).json()
            assert written.get("isError") is False and target.read_text() == marker
            read = check(call("read_text_file", {"path": str(target)}), 200).json()
            assert read.get("isError") is False and any(part.get("text") == marker for part in read["content"])
            assert team is not None
            verify_mcp_permission_change(http, team, admin, ordinary_headers, lambda: headers("GET", list_path, access))
            check(http.post("/key/delete", headers=admin, json={"keys": [ordinary_key]}), 200)
            target.unlink()
            logger.info(
                "MCP filesystem list, write, read, and ordinary/Connected catalog parity after grant removal passed"
            )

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

        if peer is not None:
            path = "/v1/models"
            peer_url = peer + path
            check(http.get(peer_url, headers=headers("GET", path, access)), 200)
            with psycopg.connect(os.environ["DATABASE_URL"]) as db:
                db.execute(
                    """INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ('router_settings', '{}')
                       ON CONFLICT (param_name) DO UPDATE
                       SET param_value = jsonb_set(COALESCE("LiteLLM_Config".param_value, '{}'), '{num_retries}',
                           CASE WHEN "LiteLLM_Config".param_value->>'num_retries' = '0' THEN '1' ELSE '0' END::jsonb)"""
                )
            denied = check(http.get(path, headers=headers("GET", path, access)), 503)
            assert denied.headers["x-litellm-connected-app-admission"] == "denied"
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                response = http.get(path, headers=headers("GET", path, access))
                if response.status_code == 200:
                    break
                assert response.status_code == 503 and response.headers["x-litellm-connected-app-admission"] == "denied"
            else:
                raise AssertionError("Primary proxy did not reload the changed registry")
            denied = check(http.get(peer_url, headers=headers("GET", path, access)), 503)
            assert denied.headers["x-litellm-connected-app-admission"] == "denied"
            logger.info("Stale peer denied after primary proxy reloaded")

        refresh = check(
            protocol("/token", grant_type="refresh_token", refresh_token=token["refresh_token"], resource=base),
            200,
        ).json()
        assert refresh["refresh_token"] == token["refresh_token"]
        assert refresh["grant_expires_at"] == token["grant_expires_at"]
        access = refresh["access_token"]
        assert check(http.get(me, headers=headers("GET", me, access)), 200).json() == identity
        if team is not None and model:
            path = "/v1/models"
            check(http.get(path, headers=headers("GET", path, access)), 200)
            with psycopg.connect(os.environ["DATABASE_URL"]) as db:
                db.execute('UPDATE "LiteLLM_UserTable" SET teams = ARRAY[]::text[] WHERE user_id = %s', (user,))
            denied = check(http.get(path, headers=headers("GET", path, access)), 401)
            assert denied.headers["x-litellm-connected-app-admission"] == "denied"
            logger.info("Warmed team model list denied after array-only removal without invalidation")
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
    parser.add_argument("--peer", help="Second HTTPS loopback listener configured with the first proxy's issuer")
    parser.add_argument("--team", action="store_true", help="Check team membership removal after warming model access")
    parser.add_argument("--filesystem", type=Path, help="Absolute directory shared with the official filesystem server")
    parser.add_argument(
        "--skills", action="store_true", help="Check upload, connected list, detail, archive and replay"
    )
    parser.add_argument("--agent", action="store_true", help="Register and invoke an actual OpenAI-backed agent")
    args = parser.parse_args()
    if args.filesystem is not None and (not args.filesystem.is_absolute() or not args.filesystem.is_dir()):
        parser.error("--filesystem must be an existing absolute directory")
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
    if args.peer:
        peer = urlsplit(args.peer)
        if (
            (peer.scheme, peer.hostname) != (base.scheme, base.hostname)
            or peer.port == base.port
            or (peer.path not in ("", "/") or peer.query or peer.fragment or peer.username or peer.password)
        ):
            parser.error("Use a second HTTPS listener on the same loopback hostname")
    if (args.peer or args.team) and not args.model:
        parser.error("--peer and --team require --model")
    run(
        args.base.rstrip("/"),
        args.certificate,
        args.screenshots,
        args.model,
        peer=args.peer.rstrip("/") if args.peer else None,
        team_context=args.team or args.filesystem is not None,
        filesystem=args.filesystem,
        skills=args.skills,
        agent=args.agent,
    )


if __name__ == "__main__":
    main()
