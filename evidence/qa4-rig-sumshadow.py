"""Summarize shadow.py results: one line per case and leg, for the primary call and its shadow.
Usage: sumshadow.py <out json>..."""

import json
import sys


def row_text(rows):
    out = []
    for row in rows:
        content = "{}" if (row["messages"], row["response"], row["proxy_server_request"]) == ("{}", "{}", "{}") else "content"
        found = [k for k, v in row["needles"].items() if v]
        out.append(f"{row['status']} {content} tok={row['prompt_tokens']}/{row['completion_tokens']}"
                   f"{' REDACTED-OBJ' if row['redacted_marker_in_row'] else ''}{' needles=' + ','.join(found) if found else ''}")
    return "; ".join(out) or "no row"


for path in sys.argv[1:]:
    leg = path.rsplit("/", 1)[-1].split("-S")[0]
    for r in json.load(open(path)):
        rows = r["spend_rows"]
        prom = r["prometheus"]
        prom_req = {k.split("|")[0]: v for k, v in prom.items() if k.endswith("litellm_requests_metric_total")}
        prom_fail = {k.split("|")[0]: v for k, v in prom.items() if k.endswith("failed_requests_metric_total")}
        llm_spans = sorted({s for t in r["jaeger"] for s in t["span_names"]
                            if s.startswith(("chat ", "litellm_request", "raw_gen_ai_request", "responses ", "anthropic"))})
        cb = r["callback"]["events"]
        print(json.dumps({
            "leg": leg, "case": r["case"], "status": r["status"], "err": r["err"],
            "row_primary": row_text(rows.get("primary", [])),
            "row_shadow": row_text(rows.get("shadow", [])),
            "prom_requests": prom_req, "prom_failed": prom_fail,
            "llm_spans": llm_spans,
            "jaeger_needles": [k for k, v in r["jaeger_service_needles"].items() if v],
            "langfuse": [f"{o['name']}|{o['model']}|{o['level']}|in={o['input'][:45]}" for o in r["langfuse"]],
            "langfuse_needles": [k for k, v in r["langfuse_project_needles"].items() if v],
            "callback": [f"{e['event']}:{e['model_group']}:silent={e['is_silent']}:marks={len(e['prompt_marks'] or [])}:{e['slo_messages'][:40]}" for e in cb],
            "callback_needles": [k for k, v in r["callback"]["needles"].items() if v],
            "key_spend": r["key_spend"],
            **({"s3": r["s3"]} if "s3" in r else {}),
        }))
