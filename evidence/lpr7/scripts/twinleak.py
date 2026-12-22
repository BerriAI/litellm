"""Where does the prompt marker reach, per sink, for each no-log row and its header twin (both sides).

Reads compare.json of one cell. For each TWINS pair prints, per side, the sinks holding the prompt marker:
reporter callback hooks (with the exact prompt paths), sink (generic_api), spend row, Jaeger span tags, and
the wire count. A no-log row is "at parity" on a side when its prompt-holding set equals its twin's.
usage: twinleak.py <out/cell-dir>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
D = Path(sys.argv[1])
d = json.load(open(D / "compare.json"))
from compare_twins import TW  # noqa
REPORTERS = ("log_success_event", "log_failure_event", "async_log_success_event", "async_log_failure_event",
             "log_post_api_call", "log_pre_api_call", "async_logging_hook", "async_post_call_failure_hook",
             "async_post_call_success_hook")


def where(r):
    out = {}
    for h, v in sorted(r["cb"].items()):
        if h in REPORTERS and v.get("prompt"):
            out[f"cb.{h}"] = sorted(v["prompt"])
    for s in ("sink", "spend", "jaeger"):
        if r[s]["prompt"]:
            out[s] = sorted(r[s]["prompt"]) if s == "jaeger" else ["P"]
    if r["spend"].get("sys_marker"):
        out["spend.sys_marker"] = ["SYS"]
    return out


for a, b in TW.items():
    if a not in d or b not in d:
        continue
    print(f"== {a} (no-log) ~ {b} (header twin)")
    for side in ("base", "head"):
        wa, wb = where(d[a][side]), where(d[b][side])
        st = (d[a][side]["client"]["status"], d[b][side]["client"]["status"])
        sp = (d[a][side]["spend"]["prompt_tokens"], d[b][side]["spend"]["prompt_tokens"])
        print(f"  {side}: status={st} spend_pt={sp} parity={sorted(wa) == sorted(wb)}")
        for k in sorted(set(wa) | set(wb)):
            if wa.get(k) != wb.get(k):
                print(f"     {k}: nolog={wa.get(k)} twin={wb.get(k)}")
        if side == "head":
            print(f"     nolog sinks holding prompt: {sorted(wa) or '-'}")

