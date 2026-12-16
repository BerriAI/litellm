"""make_transcripts.py <results_dir> <out_dir> <label>...: one text transcript per label with, for every relay, plugin,
preserve, MCP and A2A cell, the exact request headers the driver sent (credential values replaced by their length), the
status and traceresponse the proxy returned, every upstream request the recorders saw with its exact headers in arrival
order (credential values replaced by the recorder), and the Jaeger spans with trace and span IDs where the cell
looked them up."""
import json
import sys
from pathlib import Path

PREFIXES = ("r_", "p_", "m_", "a_", "x_", "t_relay", "q_relay")


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for label in sys.argv[3:]:
        path = src / f"result-{label}-drive_sess.json"
        if not path.exists():
            continue
        cells = json.loads(path.read_text())["cells"]
        lines = [f"# {label}: per-cell transcripts (driver drive_sess.py, recorders recorder.py / plugin_echo.py / a2a_agent.py)", ""]
        for tag in sorted(t for t in cells if t.startswith(PREFIXES)):
            c = cells[tag]
            lines.append(f"## {tag}  status={c.get('status')}  traceresponse={c.get('traceresponse')}  "
                         f"x-litellm-call-id={c.get('call_id')}  proxy_trace={c.get('proxy_trace')}")
            caller = c.get("caller") or {}
            if caller:
                lines.append(f"   caller context: {json.dumps(caller, sort_keys=True)}")
            req = c.get("request") or {}
            if req:
                lines.append(f"> {req.get('method')} {req.get('path')}")
                for k, v in req.get("headers") or []:
                    lines.append(f">   {k}: {v}")
                if req.get("body") is not None:
                    lines.append(f">   body: {json.dumps(req['body'])[:400]}")
            if c.get("mcp") is not None:
                lines.append(f"   mcp result: {json.dumps(c['mcp'])[:400]}")
            if c.get("error"):
                lines.append(f"   error: {c['error']}")
            for i, u in enumerate(c.get("upstream") or []):
                lines.append(f"< upstream #{i} {u.get('dest')} {u.get('method')} {u.get('path')}")
                pairs = u.get("raw_headers") or list((u.get("headers") or {}).items())
                for k, v in pairs:
                    lines.append(f"<   {k}: {v}")
            if not c.get("upstream"):
                lines.append("< no upstream request recorded")
            for kind, spans in (c.get("spans_full") or {}).items():
                for sp in spans:
                    lines.append(f"   span[{kind}] trace={sp['trace']} span={sp['span']} name={sp['name']!r} "
                                 f"service={sp['service']} refs={sp['refs']}")
            lines.append("")
        (out / f"transcript-{label}.txt").write_text("\n".join(lines) + "\n")
        print(label, len(lines))


main()
