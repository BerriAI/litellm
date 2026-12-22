"""Count Langfuse observations per leg and key alias for a stress label, by the key hash each leg's database holds.
Langfuse is one project shared by both legs, so a count by trace name alone adds the legs together.
Usage: lfcount.py <label> <leg>=<database> ...   e.g. lfcount.py sload1 base=base_r head=head_r"""

import base64
import json
import subprocess
import sys

import httpx

S = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r"
LF = dict(line.strip().split("=", 1) for line in open(f"{S}/sec/lf.env") if "=" in line)
label, legs = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])

hash_to = {}
for leg, db in legs.items():
    out = subprocess.run(["docker", "exec", "qa5x58679-pg", "psql", "-U", "qa", "-d", db, "-Atc",
                          f"select key_alias, token from \"LiteLLM_VerificationToken\" where key_alias like '{label}-%'"],
                         capture_output=True, text=True, check=True).stdout
    for line in filter(None, out.splitlines()):
        alias, token = line.split("|")
        hash_to[token] = (leg, alias)

auth = base64.b64encode(f"{LF['LF_PK']}:{LF['LF_SK']}".encode()).decode()
counts, page = {}, 1
while True:
    data = httpx.get("http://127.0.0.1:25405/api/public/observations", params={"limit": 100, "page": page},
                     headers={"Authorization": f"Basic {auth}"}, timeout=60).json()
    for o in data.get("data") or []:
        who = hash_to.get((o.get("metadata") or {}).get("user_api_key_hash"))
        if who:
            counts[f"{who[0]}/{who[1]}"] = counts.get(f"{who[0]}/{who[1]}", 0) + 1
    if page >= (data.get("meta") or {}).get("totalPages", 1):
        break
    page += 1
for leg in legs:
    for alias in sorted({a for (l, a) in hash_to.values() if l == leg}):
        print(f"{leg}/{alias}", counts.get(f"{leg}/{alias}", 0))
