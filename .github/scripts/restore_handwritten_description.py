#!/usr/bin/env python3
"""Put a PR description back when a body edit resets it to the template placeholder.

Reads the `pull_request` `edited` event at $GITHUB_EVENT_PATH. When the body before the edit had real text
under the description heading and the body after it has only the placeholder there, patches the PR's live
body so it carries the earlier text again, keeping any edit made since the event. A section the author
emptied on purpose is left alone.

Usage
-----
    GH_TOKEN=... python3 restore_handwritten_description.py
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Final

HEADINGS: Final = ("## Description", "## Handwritten 1-3 sentence description")
PLACEHOLDERS: Final = ("[insert 2-3 sentence description here]", "[insert handwritten description here]")
SECTION: Final = re.compile(
    rf"^(?:{'|'.join(map(re.escape, HEADINGS))})[ \t]*\r?\n(?P<text>.*?)(?=^<details>|^##? |\Z)",
    re.DOTALL | re.MULTILINE,
)
HTML_COMMENT: Final = re.compile(r"<!--.*?-->", re.DOTALL)


def description_text(body: str) -> str | None:
    found: Final = SECTION.search(body)
    return None if found is None else HTML_COMMENT.sub("", found["text"]).strip()


def restored_body(before: str, after: str) -> str | None:
    written: Final = description_text(before)
    placeholder: Final = description_text(after)
    if not written or any(marker in written for marker in PLACEHOLDERS):
        return None
    if placeholder is None or placeholder not in PLACEHOLDERS:
        return None
    section: Final = SECTION.search(after)
    assert section is not None
    start: Final = section.start("text") + section["text"].index(placeholder)
    return after[:start] + written + after[start + len(placeholder) :]


def main() -> int:
    event: Final = json.loads(pathlib.Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    before: Final = event.get("changes", {}).get("body", {}).get("from")
    pull_request: Final = event["pull_request"]
    if restored_body(before or "", pull_request.get("body") or "") is None:
        sys.stdout.write("PR description is intact, nothing to restore\n")
        return 0
    live: Final = subprocess.run(
        ("gh", "api", pull_request["url"], "--jq", ".body"), capture_output=True, text=True, check=True
    ).stdout.removesuffix("\n")
    body: Final = restored_body(before or "", live)
    if body is None:
        sys.stdout.write("PR description is intact, nothing to restore\n")
        return 0
    subprocess.run(
        ("gh", "api", "--method", "PATCH", pull_request["url"], "--input", "-", "--silent"),
        input=json.dumps({"body": body}),
        text=True,
        check=True,
    )
    sys.stdout.write(f"Restored the description on #{pull_request['number']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
