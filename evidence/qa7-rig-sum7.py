"""One JSON line per case and leg from shadis7.sh output: the reply, then per call (primary or shadow) whether it has a
spend row (content-free or not), a Prometheus request sample, a Langfuse observation, an LLM span, and a callback
event, plus the prompt marker counts and, for the guardrail cases, the headers the guardrail service got per call.
Usage: sum7.py <shadis6 output>..."""

import json
import re
import sys


def blocks(text):
    """Split into (title, [(command, output)]) for each '## ' section."""
    out = []
    for sec in re.split(r"^## ", text, flags=re.M)[1:]:
        title, _, body = sec.partition("\n")
        pairs = []
        for part in re.split(r"^\$ ", body, flags=re.M)[1:]:
            cmd, _, res = part.partition("\n")
            pairs.append((cmd, res.strip()))
        out.append((title.strip(), pairs, body))
    return out


SHADOWS = frozenset({"resp-shadow", "msg-shadow", "xshadow-gpt", "shadow-badkey", "resp-g-shadow", "msg-g-shadow"})


def role(model_group):
    return "shadow" if model_group in SHADOWS else "primary"


def parse(path):
    text = open(path).read()
    leg = re.search(r"shadis7-(r-[a-z]+)", path).group(1)
    reqs, rows = {}, []
    for title, pairs, body in blocks(text):
        cid = title.split(":")[0]
        if "what the admin sees" not in title:
            req = [res for cmd, res in pairs if "/v1/" in cmd]
            reply = req[0].splitlines()[0] if req and req[0] else ""
            status = re.search(r"HTTP (\S+)", body)
            info = [res for cmd, res in pairs if "key/info" in cmd]
            reqs[cid] = {"reply": reply[:120], "http": status.group(1) if status else None,
                         **({"key_metadata": json.loads(info[0]).get("metadata")} if info and info[0] else {})}
            continue
        r = {"case": cid, "leg": leg, **reqs.get(cid, {})}
        for cmd, res in pairs:
            if "grep -c" in cmd:
                r["marker_hits_spend_langfuse_callback"] = [int(x) for x in res.splitlines() if x.strip().isdigit()]
            elif "spend/logs?api_key" in cmd and "jq -c" in cmd and "content_free" in cmd:
                spend = json.loads(res or "[]")
                r["spend"] = {role(x["model_group"]): f'{x["status"]}{"/content-free" if x["content_free"] else "/with-content"}' for x in spend}
            elif "litellm_requests_metric_total" in cmd:
                r["prometheus"] = sorted(role(line.split("requested_model=")[1].split()[0]) for line in res.splitlines() if line)
            elif "fail" in cmd and "metrics" in cmd:
                r["prom_fail"] = res.splitlines()
            elif "observations?name" in cmd and "jq -c" in cmd:
                lf = json.loads(res or "[]")
                r["langfuse"] = sorted("shadow" if o["is_silent_experiment"] else "primary" for o in lf)
                r["langfuse_inputs"] = sorted({o["input"] for o in lf})
            elif "api/traces" in cmd:
                spans = json.loads(res or "[]")
                r["spans"] = sorted(role(s.split(" ", 1)[1]) for s in spans)
            elif "CB_EVENTS | sort" in cmd and "slo_messages" in cmd:
                ev = [json.loads(line) for line in res.splitlines() if line]
                r["callback"] = sorted(f'{role(e["model_group"])}:{e["event"]}' for e in ev)
                r["callback_messages"] = sorted({e["slo_messages"] for e in ev})
            elif "GR_CALLS" in cmd:
                r["guardrail"] = [json.loads(line) for line in res.splitlines() if line]
        rows.append(r)
    return rows


for p in sys.argv[1:]:
    for row in parse(p):
        print(json.dumps(row, sort_keys=False))
