"""Cross-worker continuation and identical-cursor replay through one multi-worker gateway.

Every exchange (initialize, notifications/initialized, one list call) runs on a single keep-alive TCP
connection (pool limited to 1 connection). The gateway worker that accepted that connection is read from
the kernel socket table (`ss -tnpH`), before and after the exchange, so each request is attributed to a
worker PID without touching gateway source. A connection is reopened until the wanted worker accepts it.
The client IP the gateway derives is the TCP source address.
Usage: python driver_xworker.py <gateway-base> <caller-key-file> <other-caller-key-file> <out.jsonl>
"""
import json, os, re, subprocess, sys
from pathlib import Path
from urllib.parse import urlparse

import httpx

BASE = sys.argv[1].rstrip("/")
KEY, OTHER = (Path(p).read_text().strip() for p in sys.argv[2:4])
OUT = open(sys.argv[4], "w")
PORT = urlparse(BASE).port
IP_A, IP_B, IP_C = "127.0.0.1", "127.0.0.2", "127.0.0.3"
METHODS = (("tools/list", "tools"), ("prompts/list", "prompts"), ("resources/list", "resources"), ("resources/templates/list", "resourceTemplates"))


def socket_table():
    return subprocess.run(["ss", "-tnpH", "state", "established"], capture_output=True, text=True, check=True).stdout.splitlines()


def worker_of(http):
    """PID of the gateway process holding the server end of this client's only connection."""
    mine = [l.split() for l in socket_table() if f"pid={os.getpid()}," in l and l.split()[3].endswith(f":{PORT}")]
    assert len(mine) == 1, f"expected exactly one client connection, saw {len(mine)}"
    local = mine[0][2]
    server = [l for l in socket_table() if l.split()[3] == local and l.split()[2].endswith(f":{PORT}")]
    assert len(server) == 1, server
    pids = set(re.findall(r"pid=(\d+)", server[0]))
    assert len(pids) == 1, pids
    return int(pids.pop()), local


def connect(ip, key, want_pid):
    for _ in range(200):
        http = httpx.Client(headers={"Authorization": "Bearer " + key, "Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": "2025-06-18"},
                            transport=httpx.HTTPTransport(local_address=ip, limits=httpx.Limits(max_connections=1, max_keepalive_connections=1)), timeout=60)
        http.get(BASE + "/health/liveliness")
        pid, local = worker_of(http)
        if want_pid is None or pid == want_pid:
            return http, pid, local
        http.close()
    raise SystemExit(f"worker {want_pid} never accepted a connection")


def rpc(http, method, params=None, id_=None):
    body = {"jsonrpc": "2.0", "method": method} | ({"params": params} if params is not None else {}) | ({"id": id_} if id_ is not None else {})
    r = http.post(BASE + "/mcp/", json=body)
    sid = r.headers.get("mcp-session-id")
    if sid:
        http.headers["Mcp-Session-Id"] = sid
    if id_ is None:
        return None
    text = r.text
    if "text/event-stream" in r.headers.get("content-type", ""):
        text = [l[5:].strip() for l in text.splitlines() if l.startswith("data:")][-1]
    return json.loads(text)


def page(ip, key, want_pid, method, field, cursor):
    http, pid, local = connect(ip, key, want_pid)
    try:
        rpc(http, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "mcp-backport-xworker", "version": "0"}}, 1)
        rpc(http, "notifications/initialized")
        reply = rpc(http, method, {"cursor": cursor} if cursor else {}, 2)
        pid_after, local_after = worker_of(http)
        assert (pid_after, local_after) == (pid, local), "connection changed during the exchange"
    finally:
        http.close()
    if "error" in reply:
        return {"worker_pid": pid, "client_ip": ip, "error": reply["error"]["code"], "items": None, "next": None}
    return {"worker_pid": pid, "client_ip": ip, "error": None, "items": [i["name"] for i in reply["result"][field]], "next": reply["result"].get("nextCursor")}


def record(method, scenario, steps, verdict):
    shown = [{"worker_pid": s["worker_pid"], "client_ip": s["client_ip"], "error": s["error"], "items": s["items"], "has_next_cursor": bool(s["next"])} for s in steps]
    OUT.write(json.dumps({"method": method, "scenario": scenario, "steps": shown, **verdict}) + "\n")
    print(method, "|", scenario, "|", " -> ".join(f'{s["worker_pid"]}@{s["client_ip"]}:{s["error"] or len(s["items"])}' for s in steps), "|", json.dumps(verdict))


def main():
    workers = set()
    for _ in range(200):
        http, pid, _local = connect(IP_A, KEY, None)
        http.close()
        workers.add(pid)
        if len(workers) == 2:
            break
    wa, wb = sorted(workers)
    print("workers", wa, wb)
    OUT.write(json.dumps({"worker_a": wa, "worker_b": wb}) + "\n")
    for method, field in METHODS:
        first = page(IP_A, KEY, wa, method, field, None)
        cursor = first["next"]

        cont = page(IP_A, KEY, wb, method, field, cursor)
        record(method, "page 1 on worker A, continuation on worker B, same IP", [first, cont], {"continued": cont["error"] is None})

        replay_b = page(IP_A, KEY, wb, method, field, cursor)
        replay_a = page(IP_A, KEY, wa, method, field, cursor)
        after_cont = page(IP_A, KEY, wa, method, field, cont["next"]) if cont["next"] else None
        after_replay = page(IP_A, KEY, wb, method, field, replay_b["next"]) if replay_b["next"] else None
        record(method, "identical cursor replayed on worker B then on worker A, same IP", [cont, replay_b, replay_a], {
            "same_ordered_items": cont["items"] == replay_b["items"] == replay_a["items"],
            "same_has_next": bool(cont["next"]) == bool(replay_b["next"]) == bool(replay_a["next"]),
            "next_cursor_strings_equal": cont["next"] == replay_b["next"] == replay_a["next"],
            "page_after_original_equals_page_after_replay": None if after_cont is None else (after_cont["items"] == after_replay["items"] and bool(after_cont["next"]) == bool(after_replay["next"])),
        })

        moved = page(IP_B, KEY, wb, method, field, cursor)
        record(method, "page 1 on worker A from IP A, continuation on worker B from IP B, same visible servers", [first, moved], {
            "continued": moved["error"] is None, "same_items_as_same_ip_continuation": moved["items"] == cont["items"]})
        moved_replay = page(IP_B, KEY, wa, method, field, cursor)
        record(method, "same cursor replayed from IP B on worker A", [moved, moved_replay], {
            "same_outcome": (moved["error"], moved["items"], bool(moved["next"])) == (moved_replay["error"], moved_replay["items"], bool(moved_replay["next"]))})

        for label, ips in (("same IP", (IP_A, IP_A)), ("IP alternates A/B per page", (IP_A, IP_B))):
            steps, cur, n = [], None, 0
            while True:
                step = page(ips[n % 2], KEY, (wa, wb)[n % 2], method, field, cur)
                steps.append(step)
                n += 1
                cur = step["next"]
                if step["error"] is not None or not cur:
                    break
            seen = [i for s in steps for i in (s["items"] or [])]
            record(method, f"full walk alternating workers A/B, {label}", steps, {"completed": steps[-1]["error"] is None, "pages": len(steps), "items": len(seen), "unique": len(set(seen))})

        other = page(IP_A, OTHER, wb, method, field, cursor)
        record(method, "another caller presents the cursor on worker B", [first, other], {"rejected": other["error"] is not None})
        removed = page(IP_C, KEY, wb, method, field, cursor)
        record(method, "continuation on worker B from an IP that hides a server", [first, removed], {"rejected": removed["error"] is not None})


main()
