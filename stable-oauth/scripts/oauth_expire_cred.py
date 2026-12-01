"""Task-owned DB only: mark the stored upstream grant as expired so the gateway must use its refresh token. Prints no secrets."""
import asyncio, json, os, sys
NEW_EXP=sys.argv[1] if len(sys.argv)>1 else "2026-11-29T00:00:00+00:00"
async def main():
    from prisma import Prisma
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
    db=Prisma(); await db.connect()
    rows=await db.query_raw('select id, credential_b64 from "LiteLLM_MCPUserCredentials"')
    assert len(rows)==1
    d=json.loads(decrypt_value_helper(rows[0]["credential_b64"], key="mcp_cred", exception_type="debug"))
    old=d["expires_at"]; d["expires_at"]=NEW_EXP
    n=await db.execute_raw('update "LiteLLM_MCPUserCredentials" set credential_b64=$1 where id=$2', encrypt_value_helper(json.dumps(d)), rows[0]["id"])
    print("rows updated",n,"expires_at",old,"->",d["expires_at"])
    await db.disconnect()
asyncio.run(main())
