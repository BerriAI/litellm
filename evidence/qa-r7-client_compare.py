"""Compares what the client saw (status, x-litellm-* header names and normalized values, body key paths, normalized
body) for every case of a driver between the base and head JSON outputs. Answers written by a live model can differ
between runs, so for live text completions only status, headers, and body shape count, and the normalized text is shown.
x-litellm-model-id is a hash of the deployment's params, so it differs when the two legs' scripted upstreams listen on
different ports, and x-litellm-cache-key is a hash of the prompt, which holds each case's own marker, so only its
presence counts. Pass --upstream-port-differs to leave it out for those proxies.
usage: client_compare.py <base json> <head json> [--upstream-port-differs]"""
import json, sys

base = {r["case"]: r for r in json.load(open(sys.argv[1]))["runs"]}
head = {r["case"]: r for r in json.load(open(sys.argv[2]))["runs"]}
same = diff = 0
for case, b in base.items():
    h = head.get(case)
    if h is None:
        print(f"{case}: missing on head"); diff += 1; continue
    bc, hc = b.get("client") or {}, h.get("client") or {}
    out = []
    if bc.get("status") != hc.get("status"):
        out.append(f"status base {bc.get('status')} head {hc.get('status')}")
    bh, hh = bc.get("headers") or {}, hc.get("headers") or {}
    if sorted(bh) != sorted(hh):
        out.append(f"header names base-only {sorted(set(bh) - set(hh))} head-only {sorted(set(hh) - set(bh))}")
    vals = [k for k in bh if k in hh and bh[k] != hh[k] and k != "x-litellm-cache-key" and not (k == "x-litellm-model-id" and "--upstream-port-differs" in sys.argv)]
    if vals:
        out.append("header values " + "; ".join(f"{k}: base {bh[k]!r} head {hh[k]!r}" for k in vals))
    if bc.get("body_shape") != hc.get("body_shape"):
        bs, hs = set(bc.get("body_shape") or []), set(hc.get("body_shape") or [])
        out.append(f"body shape base-only {sorted(bs - hs)} head-only {sorted(hs - bs)}")
    live = b.get("model") is not None  # text completion cases hit a live model
    if not live and bc.get("body_norm") != hc.get("body_norm"):
        out.append(f"body base {bc.get('body_norm')[:300]!r} head {hc.get('body_norm')[:300]!r}")
    if out:
        diff += 1; print(f"{case}: " + " | ".join(out))
    else:
        same += 1
print(f"{same} cases match, {diff} differ ({'status, header names and values, and body shape' if any(r.get('model') for r in base.values()) else 'status, headers, body shape, and normalized body'})")
