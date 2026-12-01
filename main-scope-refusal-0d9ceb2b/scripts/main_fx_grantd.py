"""Main runs, task-owned DB only. One long-lived process with one database client, on 127.0.0.1:4431.
GET /users lists user ids holding a credential for the fixture server. ?user=<id> selects another user. GET /show prints needs_scopes, scope count, refresh presence of the fixture grant; GET /clear drops the note first. No secrets printed."""
import json, os
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
import uvicorn
USER, SERVER = os.environ["FX_USER"], os.environ["FX_SERVER"]
PC = []
async def client():
    if not PC:
        from litellm.proxy.utils import PrismaClient, ProxyLogging
        from litellm.caching.caching import DualCache
        pc = PrismaClient(database_url=os.environ["DATABASE_URL"], proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache())); await pc.connect(); PC.append(pc)
    return PC[0]
async def handle(req):
    from litellm.proxy.mcp_server import db
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
    pc = await client(); USER = req.query_params.get("user") or globals()["USER"]
    if req.url.path == "/users":
        rows = await pc.db.litellm_mcpusercredentials.find_many(where={"server_id": SERVER})
        return PlainTextResponse("\n".join(r.user_id for r in rows) + "\n")
    if req.url.path == "/clear":
        g = await db.get_user_oauth_credential(pc, USER, SERVER)
        await db._db_upsert_user_credential_row(pc, USER, SERVER, encrypt_value_helper(json.dumps({k: v for k, v in g.items() if k != "needs_scopes"})))
    g = await db.get_user_oauth_credential(pc, USER, SERVER)
    return PlainTextResponse("   stored grant: " + ("none" if g is None else f"scopes {sorted(g.get('scopes') or [])} | grant_id set {bool(g.get('grant_id'))} | refresh token {bool(g.get('refresh_token'))} | needs_scopes {g.get('needs_scopes')}") + "\n")
uvicorn.run(Starlette(routes=[Route("/show", handle), Route("/clear", handle), Route("/users", handle)]), host="127.0.0.1", port=4431, log_level="warning")
