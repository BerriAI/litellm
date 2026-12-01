"""External fixture, no product edits. Runs the product's own grant functions from the checkout on PYTHONPATH against a
task-owned database with one synthetic (user, server) row, and a local token endpoint that can be held open.
Interleavings are forced with explicit barriers, never left to timing. All token values are literals.
usage: review_boundary_checks.py <db module path>"""
import asyncio, importlib, json, os, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
MOD = sys.argv[1]
USER, SERVER = "repro-user-findings", "repro-server-findings"
HOLD = threading.Event(); HOLD.set(); ARRIVED = threading.Event(); COUNT = [0]
class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0))); COUNT[0] += 1; n = COUNT[0]; ARRIVED.set(); HOLD.wait(30)
        b = json.dumps({"access_token": f"refreshed-access-{n}", "refresh_token": f"refreshed-refresh-{n}", "expires_in": 3600, "token_type": "Bearer"}).encode()
        self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
def verdict(ok): return "PASS" if ok else "FAIL"
async def main():
    db = importlib.import_module(MOD)
    from litellm.proxy.utils import PrismaClient, ProxyLogging
    from litellm.caching.caching import DualCache
    from litellm.types.mcp_server.mcp_server_manager import MCPServer
    print("source_sha", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "module", MOD)
    pc = PrismaClient(database_url=os.environ["DATABASE_URL"], proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()))
    await pc.connect()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    server = MCPServer(server_id=SERVER, name="repro", server_name="repro", url="http://127.0.0.1:9/mcp", transport="http", auth_type="oauth2",
                       token_url=f"http://127.0.0.1:{srv.server_port}/token", client_id="fake-client", client_secret="fake-secret")
    async def grant(): return await db.get_user_oauth_credential(pc, USER, SERVER)
    async def state():
        g = await grant()
        return None if g is None else {"access": g.get("access_token"), "needs_scopes": g.get("needs_scopes")}
    async def seed():
        await db.delete_user_credential(pc, USER, SERVER) if await db.has_user_credential(pc, USER, SERVER) else None
        await db.store_user_oauth_credential(pc, USER, SERVER, "old-access", refresh_token="old-refresh", expires_in=3600, scopes=["read:a"])
    async def fresh_consent():
        await asyncio.sleep(1.1)
        await db.store_user_oauth_credential(pc, USER, SERVER, "fresh-access", refresh_token="fresh-refresh", expires_in=3600, scopes=["read:a", "write:b"])
    async def held_refresh(during):
        """Start a refresh, hold the token endpoint's answer, run `during`, release, return the refresh result."""
        cred = await grant(); HOLD.clear(); ARRIVED.clear()
        task = asyncio.create_task(db.refresh_user_oauth_token(pc, USER, server, cred))
        await asyncio.get_running_loop().run_in_executor(None, ARRIVED.wait, 30)
        await during(); HOLD.set()
        return await task
    def gate_reads(n):
        """Make the first n grant-row reads all complete before any of their callers continues."""
        real = db._db_find_user_credential_row; reads = []; ready = asyncio.Event()
        async def gated(*a, **k):
            row = await real(*a, **k); reads.append(1)
            if len(reads) >= n: ready.set()
            await ready.wait(); return row
        db._db_find_user_credential_row = gated
        return lambda: setattr(db, "_db_find_user_credential_row", real)
    try:
        await seed(); await db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b")
        cred = await grant(); r = await db.refresh_user_oauth_token(pc, USER, server, cred); s = await state()
        print("A refresh keeps the refusal note            ->", s, "| refresh ok", r is not None, "|", verdict(r is not None and s["access"].startswith("refreshed") and s["needs_scopes"] == ["write:b"]))

        await seed(); await db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b")
        await db.store_user_oauth_credential(pc, USER, SERVER, "fresh-access", refresh_token="fresh-refresh", expires_in=3600, scopes=["read:a", "write:b"]); s = await state()
        print("B fresh consent clears the refusal note      ->", s, "|", verdict(s == {"access": "fresh-access", "needs_scopes": None}))

        await seed(); undo = gate_reads(2)
        try: await asyncio.gather(db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b"), db.record_oauth_scope_refusal(pc, USER, SERVER, "write:c"))
        finally: undo()
        s = await state()
        print("C two refusals, both read the same row first ->", s, "|", verdict(sorted(s["needs_scopes"] or ()) == ["write:b", "write:c"]))

        await seed(); undo = gate_reads(3)
        try: await asyncio.gather(*(db.record_oauth_scope_refusal(pc, USER, SERVER, x) for x in ("write:b", "write:c", "write:d")))
        finally: undo()
        s = await state()
        print("D three refusals, all read the same row first ->", s, "|", verdict(sorted(s["needs_scopes"] or ()) == ["write:b", "write:c", "write:d"]))

        await seed(); real = db._db_find_user_credential_row; read_done = asyncio.Event(); go = asyncio.Event(); first = [True]
        async def gated(*a, **k):
            row = await real(*a, **k)
            if first[0]:
                first[0] = False; read_done.set(); await go.wait()
            return row
        db._db_find_user_credential_row = gated
        try:
            task = asyncio.create_task(db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b"))
            await read_done.wait(); await fresh_consent(); go.set(); await task
        finally: db._db_find_user_credential_row = real
        s = await state()
        print("E refusal read, fresh consent saved, refusal write ->", s, "|", verdict(s == {"access": "fresh-access", "needs_scopes": None}))

        await seed(); r = await held_refresh(fresh_consent); s = await state()
        print("F refresh in flight, fresh consent saved, refresh answer arrives ->", s, "| refresh returned", None if r is None else r.get("access_token"), "|", verdict(s == {"access": "fresh-access", "needs_scopes": None}))

        await seed()
        async def refuse(): await db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b")
        r = await held_refresh(refuse); s = await state()
        print("G refresh in flight, refusal noted, refresh answer arrives ->", s, "| refresh ok", r is not None, "|", verdict(s["access"].startswith("refreshed") and s["needs_scopes"] == ["write:b"]))
    finally:
        HOLD.set(); srv.shutdown()
        await db.delete_user_credential(pc, USER, SERVER) if await db.has_user_credential(pc, USER, SERVER) else None
        print("cleanup synthetic row present:", await db.has_user_credential(pc, USER, SERVER))
        await pc.disconnect()
asyncio.run(main())
