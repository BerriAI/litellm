"""Read-only: summarise the stored upstream grant in the task-owned DB. Prints hashes and counts only, never token values."""
import asyncio, datetime, hashlib, json, subprocess
async def main():
    from prisma import Prisma
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper
    db=Prisma(); await db.connect()
    cols=[r["column_name"] for r in await db.query_raw("select column_name from information_schema.columns where table_name='LiteLLM_MCPUserCredentials'")]
    rows=await db.query_raw('select * from "LiteLLM_MCPUserCredentials"')
    out={"source_sha":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"read_utc":datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"rows":len(rows),"columns":sorted(cols)}
    for r in rows[:1]:
        d=json.loads(decrypt_value_helper(r["credential_b64"], key="mcp_cred", exception_type="debug"))
        sc=d.get("scopes") or (d.get("scope") or "").split()
        h=lambda v: hashlib.sha256(v.encode()).hexdigest()[:10] if v else None
        out.update(credential_updated_utc=str(r.get("updated_at")), credential_fields=sorted(d), has_access_token=bool(d.get("access_token")), has_refresh_token=bool(d.get("refresh_token")),
                   access_sha10=h(d.get("access_token")), refresh_sha10=h(d.get("refresh_token")), expires_at=d.get("expires_at"),
                   granted_scope_count=len(sc), offline_access_granted="offline_access" in sc, needs_scopes_field=d.get("needs_scopes"), granted_scopes=sorted(sc))
    print(json.dumps(out, indent=1)); await db.disconnect()
asyncio.run(main())
