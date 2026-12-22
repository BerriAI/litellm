"""Stop QA proxies by run name: kill the process group boot.py started. Usage: stop.py <name>..."""

import os
import signal
import sys
import time

RUN = "$SCRATCH/qa4r/run"

for name in sys.argv[1:]:
    path = os.path.join(RUN, name, "pid")
    if not os.path.exists(path):
        continue
    pid = int(open(path).read())
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            break
        time.sleep(4)
    os.remove(path)
    print(f"stopped {name} (pgid {pid})")
