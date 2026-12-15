#!/usr/bin/env python3
"""usage: q-setsid <cmd> [args]   Runs cmd in a new session (macOS has no setsid command)."""
import os, sys
os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])
