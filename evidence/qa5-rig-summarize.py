"""One line per case and leg from the cases.py result files, for the proof's raw output block.
Usage: summarize.py [group-file-stem ...]   e.g. summarize.py r-%s-R r-%s-N   (%s is base or head)"""

import json
import os
import sys

OUT = "/Users/yucheng/rigs/lit11195/stamp/qa5/rig/out"


def line(leg, r):
    found = [name for name, hit in (
        ("trace", r["jaeger"]["prompt_in_trace"] or r["jaeger"]["answer_in_trace"]),
        ("langfuse", r["langfuse"]["prompt_in_langfuse"] or r["langfuse"]["answer_in_langfuse"]),
        ("spend_log", r["spend_logs"]["prompt_in_row"] or r["spend_logs"]["answer_in_row"]),
        ("callback", r["callback"]["prompt_in_callback"] or r["callback"]["answer_in_callback"]),
        ("s3", bool(r.get("s3")) and (r["s3"]["prompt_in_s3"] or r["s3"]["answer_in_s3"])),
    ) if hit]
    sl = r["spend_logs"]
    out = {
        "leg": leg, "case": r["case"], "http": r["status"],
        "prometheus_requests": r["prometheus"].get("litellm_requests_metric_total", 0),
        "llm_spans": [s for s in r["jaeger"]["span_names"]
                      if s.split(" ")[0] in ("chat", "embeddings", "litellm_request", "raw_gen_ai_request", "generate_content",
                                             "responses", "messages", "text_completion")],
        "span_input_tokens": r["jaeger"]["input_tokens"],
        "langfuse_observations": r["langfuse"]["observations"],
        "callback_events": r["callback"]["events"],
        "spend_rows": [f"{s}:{p}tok" for s, p in zip(sl["status"], sl["prompt_tokens"])],
        "spend_row_request_response_messages": [
            "{}" if (q, a, m) == ("{}", "{}", "{}") else "stored" for q, a, m in zip(sl["request"], sl["response"], sl["messages"])],
        "key_spend": r["key_spend"],
        "prompt_or_answer_found_in": found,
    }
    needles = (r.get("extra") or {}).get("needles")
    if needles:
        out["tool_or_caller_metadata_found_in"] = sorted({name for name, hits in (
            ("trace", r["jaeger"]["needles_in_trace"]), ("langfuse", r["langfuse"]["needles_in_langfuse"]),
            ("spend_log", sl["needles_in_row"]), ("callback", r["callback"]["needles_in_callback"])) if hits})
    if "turn2" in (r.get("extra") or {}):
        t2 = r["extra"]["turn2"]
        out["turn2"] = {"http": t2.get("status"), **({"error": t2["error"][:110]} if t2.get("error") else {})}
    if "s3" in r:
        out["s3_objects_for_call"] = r["s3"]["objects_for_call"]
        out["s3_redacted_objects_for_call"] = r["s3"]["redacted_objects_for_call"]
    if r["case"].endswith("guard"):
        out["row_guardrail_information"] = sl["guardrail_information"]
    if r["case"].startswith("router"):
        out["routing_decision_in_callback"] = [
            {k: d.get(k) for k in ("cause", "tier", "routed_model", "matched_keyword", "escalation_keyword")}
            for d in r["callback"]["routing_decision"] if isinstance(d, dict)]
        out["routing_decision_keys_in_spend_row"] = sl["routing_decision_keys"]
        out["router_keywords_found_in"] = [name for name, hits in (
            ("callback", r["callback"]["router_needles_in_callback"]), ("spend_log", sl["router_needles_in_row"]),
            ("langfuse", r["langfuse"]["router_needles_in_langfuse"]), ("trace", r["jaeger"]["router_needles_in_trace"])) if hits]
    if "fail" in r["case"] or "401" in r["case"] or "timeout" in r["case"]:
        out["spend"] = sl["spend"]
        out["prometheus_spend"] = r["prometheus"].get("litellm_spend_metric_total", 0)
    return out


for stem in sys.argv[1:]:
    for leg in ("base", "head"):
        path = os.path.join(OUT, (stem % leg) + ".json")
        if not os.path.exists(path):
            print(f"# missing {path}")
            continue
        for r in json.load(open(path)):
            print(json.dumps(line(leg, r), default=str))
