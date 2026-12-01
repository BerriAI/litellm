"""Sanitized MCP calls through the gateway with a virtual key read from a file (never printed). usage: oauth_tools.py <keyfile> [--names] [tool json-args]"""
import json, os, sys, hashlib, httpx
KEYFILE=sys.argv.pop(1)
tok=open(KEYFILE).read().strip()
U="http://127.0.0.1:4412/atlassian_mcp/mcp"
H={"Authorization":"Bearer "+tok,"Accept":"application/json, text/event-stream","Content-Type":"application/json","MCP-Protocol-Version":"2025-06-18"}
def rpc(c,method,params=None,id_=None):
    body={"jsonrpc":"2.0","method":method}
    if params is not None: body["params"]=params
    if id_ is not None: body["id"]=id_
    r=c.post(U,json=body,headers=H)
    sid=r.headers.get("mcp-session-id")
    if sid: H["Mcp-Session-Id"]=sid
    if id_ is None: return r.status_code,None
    t=r.text
    if "text/event-stream" in r.headers.get("content-type",""):
        t=[l[5:].strip() for l in t.splitlines() if l.startswith("data:")][-1]
    try: return r.status_code,json.loads(t)
    except Exception: return r.status_code,{"raw_len":len(t)}
with httpx.Client(timeout=120) as c:
    s,j=rpc(c,"initialize",{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"mcp-backport-verifier","version":"0"}},1)
    print("initialize",s,(j or {}).get("result",{}).get("serverInfo",{}).get("name"), "error" in (j or {}))
    rpc(c,"notifications/initialized")
    s,j=rpc(c,"tools/list",{},2)
    tools=(j or {}).get("result",{}).get("tools",[])
    names=[t["name"] for t in tools]
    print("tools/list",s,"count",len(names), "error",(j or {}).get("error"))
    if "--names" in sys.argv:
        for t in tools: print("  ",t["name"],"| ro=",(t.get("annotations") or {}).get("readOnlyHint"),"| required=",(t.get("inputSchema") or {}).get("required"))
    call=[a for a in sys.argv[1:] if not a.startswith("--")]
    if call:
        s,j=rpc(c,"tools/call",{"name":call[0],"arguments":json.loads(call[1]) if len(call)>1 else {}},3)
        res=(j or {}).get("result") or {}
        txt="".join(x.get("text","") for x in res.get("content",[]) if x.get("type")=="text")
        try:
            p=json.loads(txt); shape=(f"list[{len(p)}] item_keys={sorted(p[0]) if p and isinstance(p[0],dict) else None}" if isinstance(p,list) else f"dict keys={sorted(p)}" if isinstance(p,dict) else type(p).__name__)
        except Exception: shape="non-json text"
        print("tools/call",call[0],s,"isError",res.get("isError"),"jsonrpc_error",(j or {}).get("error"),"content_items",len(res.get("content",[])),"text_len",len(txt),"shape",shape)
