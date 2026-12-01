"""Local MCP server with its own OAuth authorization server, for scope-refusal proofs through a gateway.
Real HTTP and real JSON-RPC: nothing inside the gateway is replaced. usage: fake_scope_mcp.py <port> <jsonl-log>
- OAuth: RFC 9728 / RFC 8414 metadata, dynamic registration, /authorize approves at once and grants the requested
  scopes minus those listed in control["withhold"], /token serves authorization_code and refresh_token.
- MCP (/mcp, streamable HTTP, JSON responses): tools/list, tools/call, prompts/list, prompts/get, resources/list,
  resources/templates/list, resources/read.
- POST /_control {"refuse": {"<method>": "<scope>"}, "withhold": ["<scope>"]}: a refused method answers HTTP 403 with
  WWW-Authenticate: Bearer error="insufficient_scope", scope="<scope>" unless the presented token carries that scope.
Tokens are random, kept in memory, never logged (the log has method names, statuses and scope lists only)."""
import json, secrets, sys, time
from urllib.parse import urlencode
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Route

PORT = int(sys.argv[1]); LOG = open(sys.argv[2], "a", buffering=1); BASE = f"http://127.0.0.1:{PORT}"
CONTROL = {"refuse": {}, "withhold": []}
CODES, ACCESS, REFRESH = {}, {}, {}
SUPPORTED = ["read:base", "read:tools", "write:tools", "read:prompts", "read:resources", "offline_access"]
def log(**kw): LOG.write(json.dumps({"t": round(time.time(), 3), **kw}) + "\n")
def issue(scopes):
    a, r = "fx-a-" + secrets.token_urlsafe(24), "fx-r-" + secrets.token_urlsafe(24)
    ACCESS[a] = scopes; REFRESH[r] = scopes
    return {"access_token": a, "refresh_token": r, "token_type": "Bearer", "expires_in": 3600, "scope": " ".join(scopes)}
async def prm(req):
    return JSONResponse({"resource": f"{BASE}/mcp", "authorization_servers": [BASE], "scopes_supported": SUPPORTED, "bearer_methods_supported": ["header"]})
async def asm(req):
    return JSONResponse({"issuer": BASE, "authorization_endpoint": f"{BASE}/authorize", "token_endpoint": f"{BASE}/token",
                         "registration_endpoint": f"{BASE}/register", "response_types_supported": ["code"],
                         "grant_types_supported": ["authorization_code", "refresh_token"], "code_challenge_methods_supported": ["S256"],
                         "token_endpoint_auth_methods_supported": ["none", "client_secret_post", "client_secret_basic"], "scopes_supported": SUPPORTED})
async def register(req):
    body = await req.json(); log(ev="register", redirect_uris=len(body.get("redirect_uris", [])))
    return JSONResponse({**body, "client_id": "fx-client-" + secrets.token_hex(6), "client_id_issued_at": int(time.time())}, status_code=201)
async def authorize(req):
    q = req.query_params; asked = (q.get("scope") or "").split()
    granted = [s for s in asked if s not in CONTROL["withhold"]]
    code = secrets.token_urlsafe(16); CODES[code] = granted
    log(ev="authorize", requested=asked, granted=granted)
    return RedirectResponse(q["redirect_uri"] + ("&" if "?" in q["redirect_uri"] else "?") + urlencode({"code": code, "state": q.get("state", "")}), status_code=302)
async def token(req):
    f = await req.form(); gt = f.get("grant_type")
    scopes = CODES.pop(f.get("code"), None) if gt == "authorization_code" else REFRESH.pop(f.get("refresh_token"), None)
    log(ev="token", grant_type=gt, ok=scopes is not None, scopes=scopes)
    return JSONResponse(issue(scopes)) if scopes is not None else JSONResponse({"error": "invalid_grant"}, status_code=400)
async def control(req):
    CONTROL.update(await req.json()); log(ev="control", **CONTROL); return JSONResponse(CONTROL)
TOOLS = [{"name": "read_thing", "description": "read", "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True}},
         {"name": "write_thing", "description": "write", "inputSchema": {"type": "object", "properties": {}}}]
def result(method, params):
    return {"initialize": {"protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                           "serverInfo": {"name": "fake-scope-mcp", "version": "1"}},
            "ping": {}, "tools/list": {"tools": TOOLS}, "tools/call": {"content": [{"type": "text", "text": "ok " + str(params.get("name"))}], "isError": False},
            "prompts/list": {"prompts": [{"name": "greet"}]}, "prompts/get": {"messages": [{"role": "user", "content": {"type": "text", "text": "hi"}}]},
            "resources/list": {"resources": [{"name": "doc", "uri": "fx://doc"}]},
            "resources/templates/list": {"resourceTemplates": [{"name": "tpl", "uriTemplate": "fx://{item}"}]},
            "resources/read": {"contents": [{"uri": "fx://doc", "text": "body"}]}}.get(method)
async def mcp(req):
    if req.method != "POST":
        return Response(status_code=405)
    auth = req.headers.get("authorization", ""); tok = auth[7:] if auth.lower().startswith("bearer ") else None
    if tok not in ACCESS:
        log(ev="mcp", status=401, has_token=tok is not None)
        return Response(status_code=401, headers={"WWW-Authenticate": f'Bearer resource_metadata="{BASE}/.well-known/oauth-protected-resource/mcp"'})
    msg = await req.json(); method = msg.get("method"); params = msg.get("params") or {}
    key = f"tools/call:{params.get('name')}" if method == "tools/call" else method
    need = CONTROL["refuse"].get(key) or CONTROL["refuse"].get(method)
    if need and need not in ACCESS[tok]:
        log(ev="mcp", method=key, status=403, need=need, token_scopes=ACCESS[tok])
        return Response(status_code=403, headers={"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{need}"'})
    log(ev="mcp", method=key, status=200 if "id" in msg else 202, token_scopes=ACCESS[tok])
    if "id" not in msg:
        return Response(status_code=202)
    res = result(method, params)
    body = {"jsonrpc": "2.0", "id": msg["id"], **({"result": res} if res is not None else {"error": {"code": -32601, "message": "Method not found"}})}
    return JSONResponse(body)
app = Starlette(routes=[
    Route("/.well-known/oauth-protected-resource", prm), Route("/.well-known/oauth-protected-resource/mcp", prm),
    Route("/.well-known/oauth-authorization-server", asm), Route("/.well-known/oauth-authorization-server/mcp", asm),
    Route("/.well-known/openid-configuration", asm),
    Route("/register", register, methods=["POST"]), Route("/authorize", authorize), Route("/token", token, methods=["POST"]),
    Route("/_control", control, methods=["POST"]), Route("/mcp", mcp, methods=["GET", "POST", "DELETE"])])
uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
