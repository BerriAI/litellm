"""External fixture, no product edits. The upstream boundary (the MCP client) is replaced by a fake that fails every
operation with the same 403 insufficient_scope httpx error the repo's own tests use. The manager and the DB code are the
product's, against a task-owned DB and a synthetic grant. usage: review_finding4_repro.py <mcp_server package path>
Finding 4: a refusal on resources/prompts operations never records needs_scopes; the tools listing (control) does."""
import asyncio, importlib, os, sys, subprocess
from unittest.mock import AsyncMock
import httpx
PKG = sys.argv[1]
USER, SERVER = "repro-user-findings", "repro-server-findings"
CH = 'Bearer error="insufficient_scope", scope="read:x"'
def err():
    req = httpx.Request("POST", "https://up.example.com/mcp")
    return httpx.HTTPStatusError("HTTP 403", request=req, response=httpx.Response(403, headers={"www-authenticate": CH}, request=req))
async def main():
    db = importlib.import_module(PKG + ".db"); mgr_mod = importlib.import_module(PKG + ".mcp_server_manager")
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.utils import PrismaClient, ProxyLogging
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.mcp_server.mcp_server_manager import MCPServer
    from pydantic import AnyUrl
    print("source_sha", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "package", PKG)
    pc = PrismaClient(database_url=os.environ["DATABASE_URL"], proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()))
    await pc.connect(); ps.prisma_client = pc
    server = MCPServer(server_id=SERVER, name=SERVER, url="https://up.example.com/mcp", transport="http", auth_type="oauth2", oauth2_flow="authorization_code")
    auth = UserAPIKeyAuth(user_id=USER)
    ops = {
        "tools/list (control)": lambda m: m.get_tools_page(server, user_api_key_auth=auth, params=None),
        "prompts/list": lambda m: m.get_prompts_from_server(server, auth),
        "resources/list": lambda m: m.get_resources_from_server(server, auth),
        "resources/templates/list": lambda m: m.get_resource_templates_from_server(server, auth),
        "resources/read": lambda m: m.read_resource_from_server(server, auth, AnyUrl("https://up.example.com/r")),
        "prompts/get": lambda m: m.get_prompt_from_server(server, auth, "p"),
    }
    try:
        for name, op in ops.items():
            if await db.has_user_credential(pc, USER, SERVER): await db.delete_user_credential(pc, USER, SERVER)
            await db.store_user_oauth_credential(pc, USER, SERVER, "fake-access-1", scopes=["read:a"])
            client = AsyncMock()
            for meth in ("list_tools", "list_tools_page", "list_tools_result", "list_prompts_result", "list_resources_result",
                         "list_resource_templates_result", "read_resource", "get_prompt", "list_prompts", "list_resources", "list_resource_templates"):
                setattr(client, meth, AsyncMock(side_effect=err()))
            client.discovery_auth_fingerprint = AsyncMock(return_value="fp-" + name)
            m = mgr_mod.MCPServerManager(); m.create_mcp_client = AsyncMock(return_value=client)
            try:
                out = await op(m); outcome = f"returned {type(out).__name__} len={len(out) if hasattr(out, '__len__') else 'n/a'}"
            except Exception as e:
                outcome = f"raised {type(e).__name__} status={getattr(e, 'status_code', getattr(getattr(e, 'response', None), 'status_code', None))}"
            g = await db.get_user_oauth_credential(pc, USER, SERVER)
            print(f"FINDING4 {name:26s} upstream 403 insufficient_scope -> {outcome:44s} | needs_scopes {g.get('needs_scopes')}")
    finally:
        if await db.has_user_credential(pc, USER, SERVER): await db.delete_user_credential(pc, USER, SERVER)
        print("cleanup synthetic row present:", await db.has_user_credential(pc, USER, SERVER)); await pc.disconnect()
asyncio.run(main())
