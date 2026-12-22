"""Decode the Langfuse OTLP exports and Datadog agent log posts the local sink recorded for the whole cell.

usage: whole_decode.py <out/cell-dir>. Per side, destination and scenario (key alias): payload count and which markers
(prompt, answer, system prompt, caller metadata, tool description) appear anywhere in the decoded payload.
Writes <dir>/whole-decoded.json and prints a table.
"""
import base64
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from google.protobuf.json_format import MessageToDict
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

D = Path(sys.argv[1])
TAG = D.name.replace("-", "")
ALIAS = re.compile(re.escape(TAG) + r"-([a-z]\d+)")
MARKS = {"P": re.compile(r"PRM_[A-Za-z0-9]+_END"), "R": re.compile(r"elp[a-z]{2,8}ip", re.I), "SYS": re.compile(r"SYS_[A-Za-z0-9]+_END"),
         "CALLERMD": re.compile(r"CALLERMD_[A-Za-z0-9]+_END"), "TOOLDESC": re.compile(r"TOOLDESC_[A-Za-z0-9]+_END")}
res = {}
for side in ("base", "head"):
    per = defaultdict(lambda: defaultdict(lambda: {"n": 0, "marks": set()}))
    for line in open(D / f"sink-{side}.jsonl"):
        e = json.loads(line)
        path, body = e["path"], e["body"]
        raw = base64.b64decode(body["raw_b64"]) if isinstance(body, dict) and "raw_b64" in body else json.dumps(body).encode()
        enc = {k.lower(): v for k, v in e["headers"].items()}.get("content-encoding", "")
        if enc == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        if "otel" in path or "traces" in path:
            dest = "langfuse"
            try:
                req = ExportTraceServiceRequest(); req.ParseFromString(raw)
                items = []
                for rs in MessageToDict(req).get("resourceSpans", []):
                    for ss in rs.get("scopeSpans", []):
                        items += ss.get("spans", [])
                texts = [json.dumps(s) for s in items]
            except Exception:
                texts = [raw.decode("utf-8", "replace")]
        elif "/api/v2/logs" in path:
            dest = "datadog"
            try:
                d = json.loads(raw)
                texts = [json.dumps(x) for x in (d if isinstance(d, list) else [d])]
            except Exception:
                texts = [raw.decode("utf-8", "replace")]
        else:
            continue
        for t in texts:
            # Datadog nests the payload as a JSON string in "message"; decode it so markers in it count once
            aliases = set(ALIAS.findall(t)) or {"?"}
            for a in aliases:
                cell = per[dest][a]
                cell["n"] += 1
                cell["marks"] |= {m for m, rx in MARKS.items() if rx.search(t)}
    res[side] = {dest: {a: {"n": v["n"], "marks": sorted(v["marks"])} for a, v in sorted(d.items())} for dest, d in per.items()}
(D / "whole-decoded.json").write_text(json.dumps(res, indent=1))
for side in res:
    for dest in sorted(res[side]):
        for a, v in res[side][dest].items():
            print(side, dest, a, v["n"], "".join(v["marks"]) or "-")
