import json
P = "litellm.metadata.spend_logs_metadata."
print("F1: pass-through server span vs spend log for one request (a = base e67311043e9a, b = head b58253132473)")
for leg, names in [("L2-set", ["chat_header_body", "pt_header_body", "openai_pt"]), ("L6-extra-set", ["chat_header_body_extra", "pt_header_body_extra", "openai_pt_header_body"])]:
    r = json.load(open(f"out/{leg}/results.json")); c = json.load(open(f"out/{leg}/collected.json"))
    for n in names:
        print(f"\n[{leg}] {n} trace={r[n]['trace']} status a={r[n]['a'].get('status')} b={r[n]['b'].get('status')}")
        for s in "ab":
            for t, spans in c[s][n]["traces"].items():
                for sp in spans:
                    if sp["kind"] == 2:
                        v = {k[len(P):]: x for k, x in sp["attrs"].items() if k.startswith(P) and k[len(P):] in ("caller_tag", "long", "gr_decision")}
                        print(f"  {s} span {sp['name']!r}: {json.dumps(v)}")
            for row in c[s][n]["spend"]:
                v = {k: row["slm"].get(k) for k in ("caller_tag", "long", "gr_decision") if k in (row["slm"] or {})}
                print(f"  {s} spend {row['call_type']} {row['status']}: {json.dumps(v)}")
