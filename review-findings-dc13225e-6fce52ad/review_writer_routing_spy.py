"""Which database do the grant compare-and-swap writes use when a read replica is configured?
Product code under test (from the checkout on PYTHONPATH, unmodified): RoutingPrismaWrapper, PrismaTableRepository via
db._user_credential_actions, record_oauth_scope_refusal and store_user_oauth_credential(refreshed_from=...).
External doubles: a writer and a reader, each exposing recording model actions for the credentials table. The reader is
enabled and holds a STALE copy of the row, so a write routed to it would be visible and a stale read would matter.
usage: review_writer_routing_spy.py <db module path>"""
import asyncio, importlib, json, subprocess, sys
from types import SimpleNamespace
MOD = sys.argv[1]
class Actions:
    def __init__(self, name, log, rows): self.name, self.log, self.rows = name, log, rows
    async def find_unique(self, where=None, **k):
        self.log.append((self.name, "find_unique")); key = where["user_id_server_id"]
        return self.rows.get((key["user_id"], key["server_id"]))
    async def find_many(self, **k): self.log.append((self.name, "find_many")); return list(self.rows.values())
    async def create(self, **k): self.log.append((self.name, "create"))
    async def upsert(self, where=None, data=None, **k):
        self.log.append((self.name, "upsert")); key = where["user_id_server_id"]; d = data["create"]
        self.rows[(key["user_id"], key["server_id"])] = SimpleNamespace(**d, updated_at=None)
    async def update_many(self, where=None, data=None, **k):
        self.log.append((self.name, "update_many")); row = self.rows.get((where["user_id"], where["server_id"]))
        if row is None or row.credential_b64 != where["credential_b64"]: return 0
        row.credential_b64 = data["credential_b64"]; return 1
async def main():
    db = importlib.import_module(MOD)
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper, _MODEL_READ_METHODS
    print("source_sha", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "module", MOD)
    print("update_many in _MODEL_READ_METHODS:", "update_many" in _MODEL_READ_METHODS, "| read methods:", sorted(_MODEL_READ_METHODS))
    log = []; wrows, rrows = {}, {}
    writer = SimpleNamespace(litellm_mcpusercredentials=Actions("writer", log, wrows))
    reader = SimpleNamespace(litellm_mcpusercredentials=Actions("reader", log, rrows))
    routing = RoutingPrismaWrapper(writer=writer, reader=reader)
    client = SimpleNamespace(db=routing, writer_db=routing.writer)
    print("reader enabled:", routing._should_use_reader())
    def decode(rows):
        row = rows.get(("u", "s")); g = None if row is None else db.decode_oauth_payload(row.credential_b64)
        return None if g is None else {"access": g.get("access_token"), "needs_scopes": g.get("needs_scopes")}
    def calls(): out = sorted(set(log)); log.clear(); return out
    await db.store_user_oauth_credential(client, "u", "s", "old-access", refresh_token="old-refresh", expires_in=3600, scopes=["read:a"], skip_byok_guard=True)
    print("1 fresh save                         calls", calls(), "| writer row", decode(wrows), "| reader row", decode(rrows))
    await db.record_oauth_scope_refusal(client, "u", "s", "write:b")
    c = calls(); print("2 record_oauth_scope_refusal         calls", c, "| writer row", decode(wrows), "| reader row", decode(rrows))
    ok2 = ("reader", "update_many") not in c and ("writer", "update_many") in c and decode(wrows)["needs_scopes"] == ["write:b"]
    stored = await db.store_user_oauth_credential(client, "u", "s", "new-access", refresh_token="new-refresh", expires_in=3600, scopes=["read:a"], skip_byok_guard=True, refreshed_from="old-refresh")
    c = calls(); print("3 refresh save (refreshed_from)      calls", c, "| stored", stored, "| writer row", decode(wrows), "| reader row", decode(rrows))
    ok3 = ("reader", "update_many") not in c and ("writer", "update_many") in c and stored is True and decode(wrows) == {"access": "new-access", "needs_scopes": ["write:b"]}
    reads_on_reader = any(n == "reader" for n, _ in c)
    print("compare-and-swap writes went to the writer only:", ok2 and ok3, "| CAS-path reads served by the stale reader:", reads_on_reader, "| reader was never written:", decode(rrows) is None)
    plain = db._user_credential_actions(client); pinned = db._user_credential_actions(client, use_writer=True)
    print("default actions object:", type(plain).__name__, "| update_many bound to:", getattr(plain.update_many, "__self__", plain).name if hasattr(getattr(plain.update_many, "__self__", None), "name") else type(plain.update_many).__name__, "| use_writer=True actions object:", type(pinned).__name__)
asyncio.run(main())
