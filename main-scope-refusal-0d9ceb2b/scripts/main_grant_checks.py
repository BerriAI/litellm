"""Legacy-grant variant (grant saved before connected_at existed). External fixture, no product edits. Runs the product's own grant functions from the checkout on PYTHONPATH against a
task-owned database with one synthetic (user, server) row, and a local token endpoint that can be held open.
Interleavings are forced with explicit barriers, never left to timing. All token values are literals.
Main variant: three grant kinds and invalidation boundaries (I1-I5). usage: main_grant_checks.py <db module path>"""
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
    print("source_sha", (os.environ.get("SOURCE_SHA") or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), "module", MOD)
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
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
    async def raw():
        try: return await db.get_user_oauth_credential(pc, USER, SERVER, include_invalidated=True)
        except TypeError: return await grant()
    async def shape():
        g = await raw()
        return None if g is None else {"access": g.get("access_token"), "needs_scopes": g.get("needs_scopes"), "has_connected_at": "connected_at" in g, "has_grant_id": "grant_id" in g}
    async def seed_kind(legacy):
        await seed()
        if legacy:
            g = await grant(); await db._db_upsert_user_credential_row(pc, USER, SERVER, encrypt_value_helper(json.dumps({k: v for k, v in g.items() if k not in legacy})))
    async def refusal_read_then(action):
        """A refusal reads the row, `action` runs to completion, then the refusal continues to its write."""
        real = db._db_find_user_credential_row; read_done = asyncio.Event(); go = asyncio.Event(); first = [True]
        async def gated(*a, **k):
            row = await real(*a, **k)
            if first[0]:
                first[0] = False; read_done.set(); await go.wait()
            return row
        db._db_find_user_credential_row = gated
        try:
            task = asyncio.create_task(db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b"))
            await read_done.wait(); out = await action(); go.set(); await task; return out
        finally: db._db_find_user_credential_row = real
    async def refresh(): return await db.refresh_user_oauth_token(pc, USER, server, await grant())
    async def refuse(): await db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b")
    try:
        for legacy, kind in (((), "current grant (grant_id + connected_at)"), (("grant_id",), "legacy grant (connected_at only, no grant_id)"), (("grant_id", "connected_at"), "legacy grant (neither connected_at nor grant_id)")):
            await seed_kind(legacy); before = await shape(); print(f"== {kind}: seeded ->", before, "| decodes as OAuth grant", before is not None)
            await seed_kind(legacy); r = await refresh(); s = await shape()
            print("H0 plain refresh                                         ->", s, "| refresh ok", r is not None)
            await seed_kind(legacy); r = await refusal_read_then(refresh); s = await shape()
            print("H1 refusal read, refresh completes, refusal write        ->", s, "| refresh ok", r is not None, "|", verdict(s["access"].startswith("refreshed") and s["needs_scopes"] == ["write:b"]))
            await seed_kind(legacy); r = await held_refresh(refuse); s = await shape()
            print("H2 refresh in flight, refusal noted, refresh answer      ->", s, "| refresh ok", r is not None, "|", verdict(s["access"].startswith("refreshed") and s["needs_scopes"] == ["write:b"]))
            await seed_kind(legacy); await refusal_read_then(fresh_consent); s = await shape()
            print("H3 refusal read, fresh consent saved, refusal write      ->", s, "|", verdict(s["access"] == "fresh-access" and s["needs_scopes"] is None))
            await seed_kind(legacy); r = await held_refresh(fresh_consent); s = await shape()
            print("H4 refresh in flight, fresh consent saved, refresh answer ->", s, "|", verdict(s["access"] == "fresh-access" and s["needs_scopes"] is None))
            await seed_kind(legacy); undo = gate_reads(2)
            try: await asyncio.gather(db.record_oauth_scope_refusal(pc, USER, SERVER, "write:b"), db.record_oauth_scope_refusal(pc, USER, SERVER, "write:c"))
            finally: undo()
            s = await shape()
            print("H5 two refusals, both read the same row first            ->", s, "|", verdict(sorted(s["needs_scopes"] or ()) == ["write:b", "write:c"]))
            async def delete_row(): await db.delete_user_credential(pc, USER, SERVER)
            async def byok_replaces(): await db.delete_user_credential(pc, USER, SERVER); await db.store_user_credential(pc, USER, SERVER, "byok-secret-literal")
            async def row_state():
                if not await db.has_user_credential(pc, USER, SERVER): return "no row"
                return "byok row intact" if await db.get_user_credential(pc, USER, SERVER) == "byok-secret-literal" and await grant() is None else f"other: {await shape()}"
            await seed_kind(legacy); await refusal_read_then(delete_row); s = await row_state()
            print("H6 refusal read, row deleted, refusal write              ->", s, "|", verdict(s == "no row"))
            await seed_kind(legacy); r = await held_refresh(delete_row); s = await row_state()
            print("H7 refresh in flight, row deleted, refresh answer        ->", s, "| refresh returned", r is not None, "|", verdict(s == "no row"))
            await seed_kind(legacy); await refusal_read_then(byok_replaces); s = await row_state()
            print("H8 refusal read, BYOK credential saved, refusal write    ->", s, "|", verdict(s == "byok row intact"))
            await seed_kind(legacy); r = await held_refresh(byok_replaces); s = await row_state()
            print("H9 refresh in flight, BYOK credential saved, refresh answer ->", s, "| refresh returned", r is not None, "|", verdict(s == "byok row intact"))
            if hasattr(db, "invalidate_user_oauth_credential_if_grant_matches"):
                async def invalidate(): return await db.invalidate_user_oauth_credential_if_grant_matches(pc, USER, SERVER, "old-access", "old-refresh")
                await seed_kind(legacy); r = await invalidate(); await refuse(); s = await shape()
                print("I1 grant invalidated, then refusal                       ->", s, "| invalidated", r, "| visible to callers", await grant() is not None, "|", verdict(s["access"] == "" and await grant() is None))
                await seed_kind(legacy); r = await refusal_read_then(invalidate); s = await shape()
                print("I2 refusal read, grant invalidated, refusal write        ->", s, "| invalidated", r, "| visible to callers", await grant() is not None, "|", verdict(s["access"] == "" and await grant() is None))
                await seed_kind(legacy); await refuse(); r = await invalidate(); s = await shape()
                print("I3 refusal noted, then grant invalidated                 ->", s, "| invalidated", r, "|", verdict(s["access"] == "" and s["needs_scopes"] == ["write:b"]))
                await seed_kind(legacy); r = await held_refresh(invalidate); s = await shape()
                print("I4 refresh in flight, grant invalidated, refresh answer  ->", s, "| refresh returned", r is not None, "|", verdict(s["access"] == "" and await grant() is None))
                await seed_kind(legacy); await refuse(); await invalidate(); await fresh_consent(); s = await shape()
                print("I5 refusal noted, invalidated, fresh consent saved       ->", s, "|", verdict(s["access"] == "fresh-access" and s["needs_scopes"] is None and s["has_grant_id"]))
            await db.delete_user_credential(pc, USER, SERVER)
    finally:
        HOLD.set(); srv.shutdown()
        await db.delete_user_credential(pc, USER, SERVER) if await db.has_user_credential(pc, USER, SERVER) else None
        print("cleanup synthetic row present:", await db.has_user_credential(pc, USER, SERVER))
        await pc.disconnect()
asyncio.run(main())
