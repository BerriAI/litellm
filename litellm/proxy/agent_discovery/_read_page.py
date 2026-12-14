"""Reader subprocess entry point. Preserve the worker's credential file paths."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent_discovery.deadline import read_input

    sys.exit(read_input())
