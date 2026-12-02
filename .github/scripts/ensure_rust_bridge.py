#!/usr/bin/env python3
from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parent / "ci/ensure_rust_bridge.py"), run_name="__main__")
