"""mcp_stateful.py <port>: initialize, notifications/initialized, then tools/call with _meta trace context on the
same MCP session id when the proxy issues one."""
import json, os, sys, uuid, httpx
PORT=int(sys.argv[1]); KEY=os.environ["LITELLM_MASTER_KEY"]
h={"Authorization": f"Bearer {KEY}", "Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": "2025-11-25"}
c=httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=60, trust_env=False)
r=c.post("/mcp", headers=h, json={"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"qa","version":"1"}}})
sid=r.headers.get("mcp-session-id")
print("initialize", r.status_code, "session id issued:", sid is not None)
if sid: h["MCP-Session-Id"]=sid
r=c.post("/mcp", headers=h, json={"jsonrpc":"2.0","method":"notifications/initialized"})
print("initialized", r.status_code)
caller=uuid.uuid4().hex; meta=uuid.uuid4().hex
r=c.post("/mcp", headers={**h,"traceparent":f"00-{caller}-00f067aa0ba902b7-01"}, json={"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"qa_math-add","arguments":{"a":40,"b":2},"_meta":{"traceparent":f"00-{meta}-2222222222222222-01","baggage":"litellm.team.id=team-from-meta"}}})
print("tools/call", r.status_code, "result has 42:", '"42"' in r.text.replace(" ",""), "traceresponse:", r.headers.get("traceresponse"))
print(json.dumps({"caller":caller,"meta":meta,"tr":r.headers.get("traceresponse")}))
