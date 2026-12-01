"""External fixture, no product edits. Runs product functions of the checkout on PYTHONPATH against a task-owned DB with a
synthetic (user, server) row and a local fake token endpoint. usage: review_findings_repro.py <db module path>
Finding 2: refresh_user_oauth_token -> store_user_oauth_credential drops needs_scopes without new consent.
Finding 3: two concurrent record_oauth_scope_refusal calls for distinct scopes keep only one."""
import asyncio, importlib, json, os, sys, threading, subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
MOD = sys.argv[1]
USER, SERVER = "repro-user-findings", "repro-server-findings"
class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        b = json.dumps({"access_token": "fake-access-2", "refresh_token": "fake-refresh-2", "expires_in": 3600, "token_type": "Bearer"}).encode()
        self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
async def main():
    db = importlib.import_module(MOD)
    from litellm.proxy.utils import PrismaClient, ProxyLogging
    from litellm.caching.caching import DualCache
    from litellm.types.mcp_server.mcp_server_manager import MCPServer
    print("source_sha", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "module", MOD)
    pc = PrismaClient(database_url=os.environ["DATABASE_URL"], proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()))
    await pc.connect()
    async def note():
        g = await db.get_user_oauth_credential(pc, USER, SERVER)
        return None if g is None else g.get("needs_scopes")
    async def seed():
        await db.delete_user_credential(pc, USER, SERVER) if await db.has_user_credential(pc, USER, SERVER) else None
        await db.store_user_oauth_credential(pc, USER, SERVER, "fake-access-1", refresh_token="fake-refresh-1", expires_in=3600, scopes=["read:a"])
    try:
        # ---- finding 2
        srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
        await seed()
        await db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b")
        before = await note()
        server = MCPServer(server_id=SERVER, name="repro", server_name="repro", url="http://127.0.0.1:9/mcp", transport="http", auth_type="oauth2",
                           token_url=f"http://127.0.0.1:{srv.server_port}/token", client_id="fake-client", client_secret="fake-secret")
        cred = await db.get_user_oauth_credential(pc, USER, SERVER)
        refreshed = await db.refresh_user_oauth_token(pc, USER, server, cred)
        after = await note(); g = await db.get_user_oauth_credential(pc, USER, SERVER)
        print("FINDING2 note_before_refresh", before, "| refresh_succeeded", refreshed is not None, "| access_rotated", g.get("access_token") == "fake-access-2",
              "| note_after_refresh", after, "| REPRODUCED" if before and refreshed is not None and not after else "| NOT reproduced")
        srv.shutdown()
        # ---- finding 3: control (sequential) then concurrent, with both reads forced to happen before either write
        await seed()
        await db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b"); await db.record_oauth_scope_refusal(pc, USER, SERVER, "write:c")
        print("FINDING3 control sequential ->", await note())
        await seed()
        real_find = db._db_find_user_credential_row; reads = []; both = asyncio.Event()
        async def gated_find(p, u, s):
            row = await real_find(p, u, s); reads.append(1)
            if len(reads) >= 2: both.set()
            await both.wait(); return row
        db._db_find_user_credential_row = gated_find
        try:
            await asyncio.gather(db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b"), db.record_oauth_scope_refusal(pc, USER, SERVER, "write:c"))
        finally:
            db._db_find_user_credential_row = real_find
        got = await note()
        print("FINDING3 concurrent (both read the same row version) ->", got, "| REPRODUCED: one scope lost" if got and len(got) == 1 else "| NOT reproduced")
        # ungated concurrent, 20 rounds, to show how often it happens without forcing the interleaving
        lost = 0
        for _ in range(20):
            await seed()
            await asyncio.gather(db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b"), db.record_oauth_scope_refusal(pc, USER, SERVER, "write:c"))
            lost += len(await note() or ()) < 2
        print("FINDING3 ungated asyncio.gather, rounds losing a scope:", lost, "of 20")
    finally:
        await db.delete_user_credential(pc, USER, SERVER) if await db.has_user_credential(pc, USER, SERVER) else None
        print("cleanup synthetic row present:", await db.has_user_credential(pc, USER, SERVER))
        await pc.disconnect()
asyncio.run(main())
