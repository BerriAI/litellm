"""Stop QA proxies by run name, by PID only: the master boot.py started and its child processes (plain kill).
Usage: stop.py <name>..."""

import os
import signal
import subprocess
import sys
import time

RUN = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa6r/run"


def children(pid):
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    kids = [int(x) for x in out]
    return kids + [g for k in kids for g in children(k)]


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


for name in sys.argv[1:]:
    path = os.path.join(RUN, name, "pid")
    if not os.path.exists(path):
        continue
    master = int(open(path).read())
    pids = [master] + children(master)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            if alive(pid):
                os.kill(pid, sig)
        time.sleep(5)
        if not any(alive(p) for p in pids):
            break
    os.remove(path)
    print(f"stopped {name}: pids {pids}, alive after: {[p for p in pids if alive(p)]}")
