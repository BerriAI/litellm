"""Replace any production assert on lines touched by the PR, even for comment edits."""

import argparse
import ast
import os
import re
import subprocess
from pathlib import PurePosixPath
from typing import Final

ROOTS: Final = ("litellm", "enterprise", "gateway", "litellm-proxy-extras/litellm_proxy_extras")
HUNK: Final = re.compile(rb"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def runtime_file(path: str) -> bool:
    file: Final = PurePosixPath(path)
    return (
        file.suffix == ".py"
        and not {"tests", "test", "dist"}.intersection(file.parts[:-1])
        and not file.name.startswith("test_")
        and not file.name.endswith("_test.py")
        and file.name != "conftest.py"
    )


def touches(node: ast.Assert, start: int, count: int) -> bool:
    end: Final = node.end_lineno or node.lineno
    if count == 0:
        # A deletion is anchored after the last surviving line before it.
        return node.lineno <= start < end
    return start <= end and start + count > node.lineno


def changed_asserts(source: bytes, patch: bytes) -> list[int]:
    hunks: Final = tuple((int(start), int(count or 1)) for start, count in HUNK.findall(patch))
    assertions: Final = (node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assert))
    return sorted(node.lineno for node in assertions if any(touches(node, *hunk) for hunk in hunks))


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "--literal-pathspecs", *args])


def check(base: str) -> int:
    diff: Final = ("diff", "--no-renames", "--no-ext-diff", "--no-textconv", "--no-color")
    names: Final = git(*diff, "--name-only", "-z", "--diff-filter=AMT", base, "HEAD", "--", *ROOTS)
    failed = False
    for raw in names.split(b"\0"):
        path: Final = os.fsdecode(raw)
        if not runtime_file(path):
            continue
        patch: Final = git(*diff, "--unified=0", base, "HEAD", "--", path)
        for line in changed_asserts(git("show", f"HEAD:{path}"), patch):
            print(f"{path}:{line}: Python -O removes assert. Replace this touched assert with an explicit check.")
            failed = True
    return int(failed)


if __name__ == "__main__":
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merge_base")
    raise SystemExit(check(parser.parse_args().merge_base))
