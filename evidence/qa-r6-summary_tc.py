"""Summarizes the text completion cases of every QA proxy, per case type over its two runs, from tc_cases.json.
A callback field counts as holding the answer when the answer code (the one asked for, or the one the client got) sits
in it. usage: summary_tc.py <raw dir>"""
import json, re, sys
from collections import defaultdict

RAW = sys.argv[1]
CODE = re.compile(r"^rq[a-z]{12}$")


def leaks(r, recs):
    """Callback kwargs fields holding the prompt marker or a detectable answer code."""
    codes = {r["u"]} | ({r["got"]} if r.get("got") and CODE.match(r["got"]) else set())
    prompt = sorted({f for x in recs for f, ms in x["prompt_in"].items() if r["p"] in ms})
    answer = sorted({f for x in recs for f, ms in x["answer_in"].items() if codes & set(ms)})
    return prompt, answer


for v in ("redact-main", "redact-raw", "unset-main"):
    print(f"## {v}")
    print("case | leg | 200s | detectable answers | callback events | callback fields with prompt | callback fields with answer | "
          "metadata.hidden_params.original_response | stored body hidden_params.original_response | top-level original_response | "
          "async_logging_hook fields with prompt or answer | sink events, with prompt, with answer | spend rows, with prompt, with answer, answer columns | "
          "spend row stored body hidden_params.original_response | trace with prompt or answer")
    data = {leg: json.load(open(f"{RAW}/{leg}-{v}-tc_cases.json")) for leg in ("b6", "h7")}
    cases = list(dict.fromkeys(re.sub(r"_r\d$", "", r["case"]) for r in data["b6"]["runs"]))
    for case in cases:
        for leg in ("b6", "h7"):
            runs = [r for r in data[leg]["runs"] if re.sub(r"_r\d$", "", r["case"]) == case]
            recs = data[leg]["records"]
            cb = {r["call_id"]: [x for x in recs if x["call_id"] == r["call_id"] and x["kind"] in ("success", "failure")] for r in runs}
            hk = {r["call_id"]: [x for x in recs if x["call_id"] == r["call_id"] and x["kind"] == "logging_hook"] for r in runs}
            pf, af, hf = set(), set(), set()
            for r in runs:
                p, a = leaks(r, cb[r["call_id"]])
                pf |= set(p); af |= set(a)
                hp, ha = leaks(r, hk[r["call_id"]])
                hf |= set(hp) | set(ha)
            det = sum(bool(r.get("got") and CODE.match(r["got"])) for r in runs)
            fmt = lambda key: sorted({str(x) for r in runs for x in r[key]}) or "-"
            print(" | ".join(str(x) for x in (
                case, leg, sum(r["status"] == 200 for r in runs), f"{det} of {len(runs)}", sum(r["events"] for r in runs), sorted(pf) or "-", sorted(af) or "-",
                fmt("md_hidden_original_response"), fmt("psr_hidden_original_response"), fmt("original_response"), sorted(hf) or "-",
                f"{sum(r['sink_events'] for r in runs)}, {sum(r['sink_prompt'] for r in runs)}, {sum(r['sink_answer'] for r in runs)}",
                f"{sum(r['spend_rows'] for r in runs)}, {sum(r['spend_prompt'] for r in runs)}, {sum(r['spend_answer'] for r in runs)}, {sorted({c for r in runs for c in r['spend_answer_columns']}) or '-'}",
                fmt("spend_psr_hidden_original_response"), f"{sum(r['trace_prompt'] for r in runs)}, {sum(r['trace_answer'] for r in runs)}")))
