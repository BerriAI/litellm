"""Task-owned DB only. refuse <scope>: call the product's own record_oauth_scope_refusal on the single stored grant.
clear: remove the note again (rig restore). Prints no secrets. Module path differs per line (argv[1] = module)."""
import asyncio, importlib, json, sys
MOD, MODE = sys.argv[1], sys.argv[2]
async def main():
    from prisma import Prisma
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
    raw = Prisma(); await raw.connect()
    rows = await raw.query_raw('select id, user_id, server_id, credential_b64 from "LiteLLM_MCPUserCredentials"')
    assert len(rows) == 1
    r = rows[0]
    if MODE == "refuse":
        from litellm.proxy.utils import PrismaClient, ProxyLogging
        from litellm.caching.caching import DualCache
        import os
        pc = PrismaClient(database_url=os.environ["DATABASE_URL"], proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()))
        await pc.connect()
        await importlib.import_module(MOD).record_oauth_scope_refusal(pc, r["user_id"], r["server_id"], sys.argv[3])
        await pc.disconnect()
    else:
        d = json.loads(decrypt_value_helper(r["credential_b64"], key="mcp_cred", exception_type="debug"))
        d.pop("needs_scopes", None)
        await raw.execute_raw('update "LiteLLM_MCPUserCredentials" set credential_b64=$1 where id=$2', encrypt_value_helper(json.dumps(d)), r["id"])
    after = await raw.query_raw('select credential_b64 from "LiteLLM_MCPUserCredentials"')
    d = json.loads(decrypt_value_helper(after[0]["credential_b64"], key="mcp_cred", exception_type="debug"))
    print("mode", MODE, "needs_scopes now", d.get("needs_scopes"), "scope_count", len(d.get("scopes") or []), "has_refresh", bool(d.get("refresh_token")))
    await raw.disconnect()
asyncio.run(main())
