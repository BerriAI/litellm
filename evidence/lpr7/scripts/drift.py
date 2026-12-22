"""Merge-drift leg for PR 58679 round 4 (Mac run): current main d24e34f28fa (base) vs a local merge of PR head
5060c7f39d0 into it, 75de8247937 (head). GitHub's refs/pull/58679/merge is stale (cf7074f100f, parents 43cd4e2df07 and
e2e839645e8) and the PR is CONFLICTING, so the merge is local: its only conflict was the import block of
litellm/integrations/opentelemetry.py, resolved as the union of both import lines. Same rig, config, and order as the
redact cell. The Rust binary is the one built from the pinned base sources; main's Rust delta (spend-log policy for
realtime, the strip_base64_files_from_logs config key) is not in it, and no scenario here uses either.
usage: drift.py <scenarios>
"""

import sys
from pathlib import Path

import rig

rig.TREES = {"base": Path("~/wt/lit11195-lpr4-main"), "head": Path("~/wt/lit11195-lpr4-merge")}
rig.SHAS = {"base": "d24e34f28faddbf6de29eb74913eb5810353121e", "head": "75de82479376e0f1e123746fb4f71fe6ba6d1518"}
rig.CELL_SETTINGS["drift"] = dict(rig.CELL_SETTINGS["redact"])
rig.run_cell("drift", 1, 1, [x for x in sys.argv[1].split(",") if x])
