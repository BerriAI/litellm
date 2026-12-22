"""repeat.py <variant> <n> <kind>: n alternating streamed chat requests per side; count served_output_texts in the probe rows."""
import json, os, sys, time, secrets, httpx
R = os.path.expanduser("~/rig-lpr93b")
variant, n, kind = sys.argv[1], int(sys.argv[2]), sys.argv[3]
port = {"a": 24720, "b": 24721}
mk = {s: open(f"{R}/mk-{s}").read().strip() for s in "ab"}
run = secrets.token_hex(3)
with httpx.Client(timeout=60) as c:
    for i in range(n):
        for s in "ab":
            tag = f"rep-{run}-{i}"
            body = {"model": "gpt-real", "max_tokens": 5, "stream": kind == "stream", "messages": [{"role": "user", "content": f"Reply ok. ref {tag}"}], "metadata": {"spend_logs_metadata": {"caller_tag": tag}}}
            r = c.post(f"http://127.0.0.1:{port[s]}/v1/chat/completions", headers={"Authorization": f"Bearer {mk[s]}"}, json=body)
            _ = r.text
time.sleep(8)
out = {}
for s in "ab":
    rows = [json.loads(l) for l in open(f"{R}/logs/probe-{variant}-{s}.jsonl") if run in l]
    out[s] = {"rows": len(rows), "with_served_output_texts": sum(1 for r in rows if "served_output_texts" in r["kw_keys"])}
print(variant, kind, n, json.dumps(out))
