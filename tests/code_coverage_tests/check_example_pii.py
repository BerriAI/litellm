#!/usr/bin/env python3
"""Reject real-looking email addresses, phone numbers, and keys added to API examples.

Checks lines added since ``--base=<git ref>`` in ``litellm/proxy/`` Python files,
``litellm/proxy/_lazy_openapi_snapshot.json``, and
``litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts`` so real team emails, phone
numbers, and realistic ``sk-`` keys do not re-enter API docstrings or generated types.

Never prints the flagged value to stdout or stderr so a real key or address is never
copied into public CI logs.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Final, Literal, NamedTuple

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_ROOTS: Final[tuple[str, ...]] = (
    "litellm/proxy",
    "litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts",
)

Kind = Literal["email address", "phone number", "key"]

EXAMPLE_EMAIL_RE: Final = re.compile(
    r"(?<![\w.%+-])([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})(?![\w-])"
)
EXAMPLE_EMAIL_DOMAIN_RE: Final = re.compile(
    r"(?:^|\.)(?:example\.(?:com|org|net)|[a-z0-9-]+\.(?:example|test|invalid|localhost))$",
    re.IGNORECASE,
)
PUBLIC_CONTACT_EMAILS: Final[frozenset[str]] = frozenset(
    f"{inbox}@berri.ai" for inbox in ("support", "security", "sales", "product", "recruiting")
)
GITHUB_NOREPLY_DOMAINS: Final[frozenset[str]] = frozenset(
    ("noreply.github.com", "users.noreply.github.com")
)
EXAMPLE_PHONE_RE: Final = re.compile(
    r"(?<![\w.+-])(?:\+\d{1,3}[\s.-]?)?(?:\((\d{3})\)|(\d{3}))[\s.-](\d{3})[\s.-]\d{4}(?![\w-])"
)
EXAMPLE_KEY_RE: Final = re.compile(r"(?<![\w-])sk-([A-Za-z0-9_-]{16,})")
URL_USERINFO_RE: Final = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/?#]*")
PLACEHOLDER_KEY_RE: Final = re.compile(r"your|example|placeholder|(.)\1{3}", re.IGNORECASE)
DIFF_HUNK_RE: Final = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
PERCENT_AT_RE: Final = re.compile(r"%40", re.IGNORECASE)
OCTAL_DIGITS: Final[frozenset[str]] = frozenset("01234567")


class Finding(NamedTuple):
    path: str
    line_no: int
    kind: Kind
    message: str


class DiffError(NamedTuple):
    message: str


def is_checked_path(path: str) -> bool:
    normalized: Final = f"/{path}"
    if "/_experimental/out/" in normalized or "/node_modules/" in normalized:
        return False
    return path.endswith((".py", ".d.ts")) or path.endswith("_lazy_openapi_snapshot.json")


def is_real_email(match: re.Match[str], line: str) -> bool:
    local: Final = match.group(1)
    domain: Final = match.group(2).lower()
    if EXAMPLE_EMAIL_DOMAIN_RE.search(domain) or f"{local.lower()}@{domain}" in PUBLIC_CONTACT_EMAILS:
        return False
    if local == "git" or domain in GITHUB_NOREPLY_DOMAINS:
        return False
    token_start: Final = max(line.rfind(ch, 0, match.start()) for ch in " \t\"'`(<[") + 1
    return not URL_USERINFO_RE.fullmatch(line[token_start : match.start()])


def is_real_phone(match: re.Match[str]) -> bool:
    area: Final = match.group(1) or match.group(2)
    middle: Final = match.group(3)
    return "555" not in (area, middle)


def is_real_key(suffix: str) -> bool:
    mixed_case: Final = any(ch.isupper() for ch in suffix) and any(ch.islower() for ch in suffix)
    return mixed_case and not PLACEHOLDER_KEY_RE.search(suffix)


def example_pii_kinds(line: str) -> tuple[Kind, ...]:
    if "keep-example-pii" in line:
        return ()
    email_line: Final = PERCENT_AT_RE.sub("@", line)
    emails: Final[tuple[Kind, ...]] = tuple(
        "email address" for match in EXAMPLE_EMAIL_RE.finditer(email_line) if is_real_email(match, email_line)
    )
    phones: Final[tuple[Kind, ...]] = tuple(
        "phone number" for match in EXAMPLE_PHONE_RE.finditer(line) if is_real_phone(match)
    )
    keys: Final[tuple[Kind, ...]] = tuple(
        "key" for match in EXAMPLE_KEY_RE.finditer(line) if is_real_key(match.group(1))
    )
    return emails + phones + keys


def example_pii_message(kind: Kind) -> str:
    match kind:
        case "email address":
            replacement = "an address at example.com"
        case "phone number":
            replacement = "a 555 number such as +1 202-555-0123"
        case "key":
            replacement = "`sk-your-key` or an environment variable"
    return (
        f"real-looking {kind}; use {replacement} instead, "
        "or add `# keep-example-pii` when the real one is the point"
    )


def _git_escape_byte(ch: str) -> int:
    match ch:
        case "a":
            return 7
        case "b":
            return 8
        case "t":
            return 9
        case "n":
            return 10
        case "v":
            return 11
        case "f":
            return 12
        case "r":
            return 13
        case '"':
            return 34
        case "\\":
            return 92
        case _:
            return ord(ch)


def unquote_git_path(raw_path: str) -> str:
    if not raw_path.startswith('"'):
        return raw_path.rstrip("\t")
    closing: Final = raw_path.rindex('"')
    body: Final = raw_path[1:closing]
    out = bytearray()
    index = 0
    while index < len(body):
        octal_slice = body[index + 1 : index + 4]
        if body[index] == "\\" and len(octal_slice) == 3 and all(ch in OCTAL_DIGITS for ch in octal_slice):
            out.append(int(octal_slice, 8))
            index += 4
        elif body[index] == "\\" and index + 1 < len(body):
            out.append(_git_escape_byte(body[index + 1]))
            index += 2
        else:
            out.extend(body[index].encode("utf-8"))
            index += 1
    return out.decode("utf-8", errors="replace")


def _parse_diff_added_lines(stdout: str) -> Iterator[tuple[str, int, str]]:
    current_path: str | None = None
    line_no = 0
    remaining = 0
    for raw in stdout.splitlines():
        if remaining and raw.startswith("+"):
            if current_path is not None:
                yield current_path, line_no, raw[1:]
            line_no += 1
            remaining -= 1
            continue
        if raw.startswith("+++ "):
            new_path = unquote_git_path(raw[4:])
            current_path = new_path[2:] if new_path.startswith("b/") else None
            remaining = 0
            continue
        hunk_match = DIFF_HUNK_RE.match(raw)
        if hunk_match:
            line_no = int(hunk_match.group(1))
            count_text = hunk_match.group(2)
            remaining = int(count_text) if count_text is not None else 1


def _read_untracked_lines(stdout: bytes, repo_root: Path) -> Iterator[tuple[str, int, str]]:
    for raw_entry in stdout.split(b"\0"):
        if not raw_entry:
            continue
        rel_path = os.fsdecode(raw_entry)
        full_path = repo_root / rel_path
        if full_path.is_dir():
            continue
        try:
            contents = full_path.read_bytes()
        except FileNotFoundError:
            continue
        if b"\0" in contents:
            continue
        text = contents.decode("utf-8", errors="replace")
        for untracked_line_no, untracked_line in enumerate(text.splitlines(), start=1):
            yield rel_path, untracked_line_no, untracked_line


def added_lines(
    base_ref: str, roots: Sequence[str], repo_root: Path
) -> tuple[tuple[str, int, str], ...] | DiffError:
    diff: Final = subprocess.run(
        [
            "git",
            "diff",
            "--unified=0",
            "--no-color",
            "--no-ext-diff",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            base_ref,
            "--",
            *roots,
        ],
        cwd=os.fspath(repo_root),
        capture_output=True,
        text=True,
    )
    if diff.returncode != 0:
        return DiffError(diff.stderr.strip())

    untracked: Final = subprocess.run(
        ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", *roots],
        cwd=os.fspath(repo_root),
        capture_output=True,
    )
    if untracked.returncode != 0:
        return DiffError(untracked.stderr.decode("utf-8", errors="replace").strip())

    return tuple(_parse_diff_added_lines(diff.stdout)) + tuple(
        _read_untracked_lines(untracked.stdout, repo_root)
    )


def _iter_findings(lines: Sequence[tuple[str, int, str]]) -> Iterator[Finding]:
    for path, line_no, text in lines:
        if not is_checked_path(path):
            continue
        for kind in example_pii_kinds(text):
            yield Finding(path=path, line_no=line_no, kind=kind, message=example_pii_message(kind))


def example_pii_findings(
    base_ref: str,
    roots: Sequence[str] = DEFAULT_ROOTS,
    repo_root: Path = REPO_ROOT,
) -> tuple[Finding, ...] | DiffError:
    rel_roots: Final = tuple(os.path.relpath(repo_root / root, repo_root) for root in roots)
    lines_result: Final = added_lines(base_ref, rel_roots, repo_root)
    if isinstance(lines_result, DiffError):
        return lines_result
    return tuple(_iter_findings(lines_result))


def main(argv: Sequence[str] | None = None) -> int:
    parser: Final = argparse.ArgumentParser(
        description="Flag real-looking email addresses, phone numbers, and keys added since --base."
    )
    parser.add_argument("--base", required=True, help="Git ref to diff against.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=list(DEFAULT_ROOTS),
        help="Paths relative to the repo root to check.",
    )
    args: Final = parser.parse_args(argv)
    result: Final = example_pii_findings(args.base, args.paths, args.repo_root)
    if isinstance(result, DiffError):
        print(f"example-pii: cannot diff against `{args.base}`: {result.message}", file=sys.stderr)
        return 1

    if not result:
        print("No real-looking emails, phone numbers, or keys added in checked API examples.")
        return 0

    print(f"example-pii ({len(result)}):")
    for finding in result:
        print(f"  {finding.path}:{finding.line_no}  {finding.message}")
    print(f"{len(result)} error(s). See tests/code_coverage_tests/check_example_pii.py for details.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
