"""Start the MCP upstream, blackhole, 500 listener, Datadog and Sentry intake sinks, the forwarding recorders and the two
A2A rig agents, each in its own session, and write their PIDs to rb4b9/helpers.pids."""
import subprocess
import sys
import time
from pathlib import Path

RIG = Path("/home/yucheng_berri_ai/w/wt-lit11969-lpr9-58ff91dd/.cvm-out/lpr")
R4 = RIG / "rb4b9"
PY = "/home/yucheng_berri_ai/w/wt-lit11969-lpr9-58ff91dd/.venv/bin/python"
REC = str(RIG / "recorder.py")
procs = {
    "mcp-upstream": [PY, "-I", str(RIG / "mcp_upstream.py"), "15931"],
    "blackhole": [sys.executable, "-I", str(RIG / "blackhole.py"), "15940"],
    "fail500": [sys.executable, "-I", str(R4 / "fail500.py"), "15942", str(R4 / "fail500.jsonl")],
    "ddsink": [sys.executable, "-I", str(R4 / "ddsink.py"), "15950", str(R4 / "ddsink.jsonl")],
    "sentrysink": [sys.executable, "-I", str(R4 / "ddsink.py"), "15951", str(R4 / "sentrysink.jsonl")],
    "rec-anthropic": [sys.executable, "-I", REC, "15910", "https://api.anthropic.com", str(R4 / "wire-anthropic.jsonl")],
    "rec-openai": [sys.executable, "-I", REC, "15911", "https://api.openai.com", str(R4 / "wire-openai.jsonl")],
    "rec-cursor": [sys.executable, "-I", REC, "15912", "https://api.cursor.com", str(R4 / "wire-cursor.jsonl")],
    "rec-mcp": [sys.executable, "-I", REC, "15913", "http://127.0.0.1:15931", str(R4 / "wire-mcp.jsonl")],
    "rec-openai2": [sys.executable, "-I", REC, "15914", "https://api.openai.com", str(R4 / "wire-openai2.jsonl")],
    "rec-mcp2": [sys.executable, "-I", REC, "15915", "http://127.0.0.1:15931", str(R4 / "wire-mcp2.jsonl")],
    "rec-mcp3": [sys.executable, "-I", REC, "15916", "http://127.0.0.1:15931", str(R4 / "wire-mcp3.jsonl")],
    "a2a1": [PY, "-I", str(R4 / "a2a_agent.py"), "15933", str(R4 / "wire-a2a1.jsonl")],
    "a2a2": [PY, "-I", str(R4 / "a2a_agent.py"), "15934", str(R4 / "wire-a2a2.jsonl")],
    "rec-mcp4": [sys.executable, "-I", REC, "15917", "http://127.0.0.1:15931", str(R4 / "wire-mcp4.jsonl")],
    "rec-mcp5": [sys.executable, "-I", REC, "15918", "http://127.0.0.1:15931", str(R4 / "wire-mcp5.jsonl")],
    "a2a3": [PY, "-I", str(R4 / "a2a_agent.py"), "15935", str(R4 / "wire-a2a3.jsonl")],
    "a2a4": [PY, "-I", str(R4 / "a2a_agent.py"), "15936", str(R4 / "wire-a2a4.jsonl")],
    "plugin-echo": [sys.executable, "-I", str(R4 / "plugin_echo.py"), "15937", str(R4 / "wire-plugin.jsonl")],
}
pids = []
for name, cmd in procs.items():
    out = open(R4 / f"{name}.out", "wb")
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd=R4)
    pids.append(f"{name} {p.pid}")
time.sleep(6)
for name in procs:
    text = (R4 / f"{name}.out").read_text(errors="replace")
    print(name, "OK" if "listening on" in text else "FAILED: " + text[-400:])
(R4 / "helpers.pids").write_text("\n".join(pids) + "\n")
print("\n".join(pids))
