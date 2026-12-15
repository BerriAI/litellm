"""jaeger_spans.py <trace id> [jaeger query port]: every span of the trace (datastore spans left out) with its parent and
the identity attributes litellm.team.id, litellm.metadata.user_api_key_alias and user.id, from Jaeger's query API."""

import json
import sys
import urllib.request

trace = sys.argv[1]
port = sys.argv[2] if len(sys.argv) > 2 else "15812"
t = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/traces/{trace}"))["data"][0]
names = {s["spanID"]: s["operationName"] for s in t["spans"]}


def tag(s, k):
    return next((x["value"] for x in s["tags"] if x["key"] == k), "-")


for s in sorted(t["spans"], key=lambda s: s["startTime"]):
    if s["operationName"].startswith("postgres"):
        continue
    ref = s["references"][0]["spanID"] if s["references"] else None
    parent = "none (root)" if ref is None else names.get(ref, f"caller span {ref}")
    print(f"{s['operationName']:30} parent={parent:28} litellm.team.id={tag(s, 'litellm.team.id'):38} alias={tag(s, 'litellm.metadata.user_api_key_alias'):18} user.id={tag(s, 'user.id')}")
