#!/usr/bin/env python3
"""Reject real-looking email addresses, phone numbers, and keys added to API examples.

Checks lines added since ``--base=<git ref>`` in every Python file under ``litellm/``,
since route models, docstrings, and field descriptions anywhere in the package can reach the
proxy's OpenAPI, plus ``litellm/proxy/_lazy_openapi_snapshot.json`` and the generated API
types under ``litellm/ui/litellm-dashboard/src/lib/http/``, so real team emails, phone
numbers, and realistic keys do not re-enter API docstrings or generated types. Other files
under ``litellm/`` never feed the API reference, so they are not checked. The rules follow
the litellm-docs example-pii check, including its JWT, Bearer, Basic auth, connection-string
and private key rules, plus Slack and Discord webhook URLs, this repo's public inboxes, ``%40`` decoding, more key prefixes,
a randomness test so placeholder keys, tokens and passwords pass, and a lower entropy floor
for hex keys. Each line the same diff removes from a checked file lets one added copy of its
exact text count as moved, not added. There is no per-line opt-out, because the line that
holds a value is the line FastAPI publishes.

Never prints the flagged value to stdout or stderr so a real key or address is never
copied into public CI logs.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import collections
import itertools
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, NamedTuple

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_ROOTS: Final[tuple[str, ...]] = ("litellm",)
GENERATED_TYPES_DIR: Final = "litellm/ui/litellm-dashboard/src/lib/http/"
ESCAPE_BOUNDARY: Final = r"(?<=\\[nrt])|(?<=\\u[0-9A-Fa-f]{4})"

Kind = Literal["email address", "phone number", "key", "credential"]

EXAMPLE_EMAIL_RE: Final = re.compile(
    rf"(?:(?<![\w.%+\\-])|{ESCAPE_BOUNDARY})"
    r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})(?![\w-])"
)
EXAMPLE_EMAIL_DOMAIN_RE: Final = re.compile(
    r"(?:^|\.)(?:example\.(?:com|org|net)|[a-z0-9-]+\.(?:example|test|invalid|localhost))$",
    re.IGNORECASE,
)
PUBLIC_CONTACT_EMAILS: Final[frozenset[str]] = frozenset(
    f"{inbox}@{domain}"
    for inbox, domain in itertools.product(
        ("support", "security", "sales", "product", "recruiting"), ("berri.ai", "litellm.ai")
    )
) | frozenset(("notifications@alerts.litellm.ai",))
GITHUB_NOREPLY_DOMAINS: Final[frozenset[str]] = frozenset(
    ("noreply.github.com", "users.noreply.github.com")
)
EXAMPLE_PHONE_RE: Final = re.compile(
    rf"(?:(?<![\w.+-])|{ESCAPE_BOUNDARY})(?<!\d[ \t])"
    r"(?:\+1(\d{3})(\d{3})\d{4}"
    r"|(?:(?:\+\d{1,3}|1)[\s.-]?)?(?:\((\d{3})\)[\s.-]?|(\d{3})[\s.-])(\d{3})[\s.-]\d{4})(?![\w-]|[ \t]+\d[\d.]*(?![\w/:]))"
)
EXAMPLE_KEY_RE: Final = re.compile(
    rf"(?:(?<![\w-])|{ESCAPE_BOUNDARY})"
    r"(?:(?:sk-|sk_live_|rk_live_|gh[pousr]_|github_pat_|AIza|glpat-)([A-Za-z0-9_-]{16,})"
    r"|(?:hf_|gsk_|pplx-|r8_|xai-)([A-Za-z0-9]{16,})(?![\w-])"
    r"|(?:xox[abprs]|xapp)-([A-Za-z0-9-]{16,})"
    r"|(?:AKIA|ASIA)([A-Z0-9]{16})(?![\w-])"
    r"|pypi-AgEIcHlwaS5vcmc([A-Za-z0-9_-]{30,})"
    r"|SG\.([A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43})(?![\w-]))"
)
CREDENTIAL_BOUNDARY: Final = rf"(?:(?<![\w-])|{ESCAPE_BOUNDARY})"
JWT_RE: Final = re.compile(
    rf"{CREDENTIAL_BOUNDARY}eyJ[A-Za-z0-9_-]{{8,}}\.eyJ[A-Za-z0-9_-]{{8,}}\.([A-Za-z0-9_-]{{8,}})"
)
BEARER_RE: Final = re.compile(rf"{CREDENTIAL_BOUNDARY}Bearer\s+([A-Za-z0-9._~+/-]{{26,}})")
BEARER_PLACEHOLDER_RE: Final = re.compile(
    r"^os\.environ/|\.\.\.|[*<${}]"
    r"|(?:^|[-_/.])(?:your|placeholder|example|token|key|secret|credential|replace|litellm|xxx)(?:$|[-_/.])",
    re.IGNORECASE,
)
BASIC_RE: Final = re.compile(rf"{CREDENTIAL_BOUNDARY}Basic\s+([A-Za-z0-9+/]{{8,}}={{0,2}})(?![A-Za-z0-9+/=])")
BASIC_CREDENTIALS_RE: Final = re.compile(r"[\x21-\x39\x3b-\x7e]*:([\x21-\x7e]+)")
CONNECTION_STRING_RE: Final = re.compile(
    r"(?<![\w+.-])(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|amqps?|mssql)://[^\s:@/]*:([^\s@/]+)@[^\s/]+",
    re.IGNORECASE,
)
PLACEHOLDER_PASSWORD_RE: Final = re.compile(
    r"os\.environ/[A-Za-z_][A-Za-z0-9_]*|<[^>]+>|\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|\{[^}]+\}|\[[^\]]+\]|\.\.\."
    r"|(?:your[-_]?|my[-_]?|replace[-_]?with[-_]?|example[-_]?|dummy[-_]?|test[-_]?|fake[-_]?|db)?"
    r"(?:pass(?:word)?|pwd|secret|token|auth|changeme|change[-_]?me)(?:9090)?",
    re.IGNORECASE,
)
SLACK_WEBHOOK_RE: Final = re.compile(r"hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/([A-Za-z0-9]{20,})")
DISCORD_WEBHOOK_RE: Final = re.compile(r"discord(?:app)?\.com/api/webhooks/\d+/([A-Za-z0-9_-]{60,})")
PEM_PRIVATE_KEY_RE: Final = re.compile(
    r"-----BEGIN [A-Z0-9 -]*PRIVATE KEY-----(?:\\n|\r?\n)[ \t]*([A-Za-z0-9+/=]{16,})"
)
URL_USERINFO_RE: Final = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/?#]*\Z")
PLACEHOLDER_KEY_RE: Final = re.compile(r"your|example|placeholder|test", re.IGNORECASE)
HEX_KEY_RE: Final = re.compile(r"[0-9a-f]+|[0-9A-F]+")
CHARS_PER_ALLOWED_RUN: Final = 64
MIN_KEY_BITS_PER_CHAR: Final = 3.5
MIN_HEX_KEY_BITS_PER_CHAR: Final = 3.0
MIN_PASSWORD_LENGTH: Final = 8
DIFF_FILE_RE: Final = re.compile(r"^diff --git .*$", re.MULTILINE)
DIFF_HUNK_RE: Final = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@.*$", re.MULTILINE)
DIFF_OLD_PATH_RE: Final = re.compile(r"^--- (.*)$", re.MULTILINE)
DIFF_NEW_PATH_RE: Final = re.compile(r"^\+\+\+ (.*)$", re.MULTILINE)
PERCENT_AT_RE: Final = re.compile(r"%40", re.IGNORECASE)

AddedLine = tuple[str, int, str]


class Finding(NamedTuple):
    path: str
    line_no: int
    kind: Kind
    message: str


class DiffError(NamedTuple):
    message: str


def is_checked_path(path: str) -> bool:
    return path.endswith((".py", "_lazy_openapi_snapshot.json")) or (
        path.startswith(GENERATED_TYPES_DIR) and path.endswith(".d.ts")
    )


def is_real_email(match: re.Match[str], line: str) -> bool:
    local: Final = match.group(1)
    domain: Final = match.group(2).lower()
    if EXAMPLE_EMAIL_DOMAIN_RE.search(domain) or f"{local.lower()}@{domain}" in PUBLIC_CONTACT_EMAILS:
        return False
    if local == "git" or domain in GITHUB_NOREPLY_DOMAINS:
        return False
    token_start: Final = max(line.rfind(ch, 0, match.start()) for ch in " \t\"'`(<[") + 1
    return not URL_USERINFO_RE.search(line[token_start : match.start()])


def is_real_phone(match: re.Match[str]) -> bool:
    area: Final = match.group(1) or match.group(3) or match.group(4)
    middle: Final = match.group(2) or match.group(5)
    return "555" not in (area, middle)


def bits_per_char(text: str) -> float:
    counts: Final = collections.Counter(text).values()
    return -sum(count / len(text) * math.log2(count / len(text)) for count in counts)


def patterned_run_count(text: str) -> int:
    return sum(
        ord(b) - ord(a) == ord(c) - ord(b) == ord(d) - ord(c) in (-1, 0, 1)
        for a, b, c, d in zip(text, text[1:], text[2:], text[3:])
    )


def is_hex_key(suffix: str) -> bool:
    return HEX_KEY_RE.fullmatch(suffix) is not None


def allowed_patterned_runs(suffix: str) -> int:
    return max(len(suffix) // CHARS_PER_ALLOWED_RUN, int(is_hex_key(suffix)))


def is_placeholder_key(suffix: str) -> bool:
    return bool(PLACEHOLDER_KEY_RE.search(suffix)) or patterned_run_count(suffix) > allowed_patterned_runs(suffix)


def has_key_alphabet(suffix: str) -> bool:
    mixed_case: Final = any(ch.isupper() for ch in suffix) and any(ch.islower() for ch in suffix)
    return any(ch.isalpha() for ch in suffix) and (mixed_case or any(ch.isdigit() for ch in suffix))


def is_real_key(suffix: str) -> bool:
    min_bits: Final = MIN_HEX_KEY_BITS_PER_CHAR if is_hex_key(suffix) else MIN_KEY_BITS_PER_CHAR
    return not is_placeholder_key(suffix) and has_key_alphabet(suffix) and bits_per_char(suffix) >= min_bits


def is_real_key_match(match: re.Match[str]) -> bool:
    prefixed_suffix, vendor_suffix, slack_suffix, aws_suffix, pypi_suffix, sendgrid_suffix = match.groups()
    key_suffix: Final = prefixed_suffix or vendor_suffix
    if key_suffix is not None:
        return is_real_key(key_suffix)
    if slack_suffix is not None:
        return is_real_key(slack_suffix.rsplit("-", 1)[-1])
    return not is_placeholder_key(aws_suffix or pypi_suffix or sendgrid_suffix)


def is_real_bearer(match: re.Match[str]) -> bool:
    token: Final = match.group(1)
    return (
        EXAMPLE_KEY_RE.match(token) is None
        and JWT_RE.match(token) is None
        and BEARER_PLACEHOLDER_RE.search(token) is None
        and is_real_key(token)
    )


def is_real_password(password: str) -> bool:
    return (
        len(password) >= MIN_PASSWORD_LENGTH
        and PLACEHOLDER_PASSWORD_RE.fullmatch(password) is None
        and not is_placeholder_key(password)
        and has_key_alphabet(password)
    )


def _decoded_basic_credentials(encoded: str) -> str | None:
    try:
        return base64.b64decode(encoded + "=" * (-len(encoded) % 4)).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return None


def is_real_basic(match: re.Match[str]) -> bool:
    credentials: Final = BASIC_CREDENTIALS_RE.fullmatch(_decoded_basic_credentials(match.group(1)) or "")
    return credentials is not None and is_real_password(credentials.group(1))


def credential_count(line: str, next_line: str, previous_line: str) -> int:
    return (
        sum(is_real_key(match.group(1)) for match in JWT_RE.finditer(line))
        + sum(is_real_bearer(match) for match in BEARER_RE.finditer(line))
        + sum(is_real_basic(match) for match in BASIC_RE.finditer(line))
        + sum(is_real_password(match.group(1)) for match in CONNECTION_STRING_RE.finditer(line))
        + sum(is_real_key(match.group(1)) for match in SLACK_WEBHOOK_RE.finditer(line))
        + sum(is_real_key(match.group(1)) for match in DISCORD_WEBHOOK_RE.finditer(line))
        + sum(
            match.start() < len(line) and not is_placeholder_key(match.group(1))
            for match in PEM_PRIVATE_KEY_RE.finditer(f"{line}\n{next_line}")
        )
        + sum(
            match.start() < len(previous_line) < match.start(1) and not is_placeholder_key(match.group(1))
            for match in PEM_PRIVATE_KEY_RE.finditer(f"{previous_line}\n{line}")
        )
    )


def example_pii_kinds(line: str, next_line: str = "", previous_line: str = "") -> tuple[Kind, ...]:
    email_line: Final = PERCENT_AT_RE.sub("@", line)
    emails: Final[tuple[Kind, ...]] = tuple(
        "email address" for match in EXAMPLE_EMAIL_RE.finditer(email_line) if is_real_email(match, email_line)
    )
    phones: Final[tuple[Kind, ...]] = tuple(
        "phone number" for match in EXAMPLE_PHONE_RE.finditer(line) if is_real_phone(match)
    )
    keys: Final[tuple[Kind, ...]] = tuple(
        "key" for match in EXAMPLE_KEY_RE.finditer(line) if is_real_key_match(match)
    )
    credentials: Final[tuple[Kind, ...]] = ("credential",) * credential_count(line, next_line, previous_line)
    return emails + phones + keys + credentials


def _example_replacement(kind: Kind) -> str:
    match kind:
        case "email address":
            return "an address at example.com"
        case "phone number":
            return "a 555 number such as +1 202-555-0123"
        case "key":
            return "`sk-your-key` or an environment variable"
        case "credential":
            return "a placeholder such as `<API_KEY>` or `<password>`, or an environment variable"


def example_pii_message(kind: Kind, path: str) -> str:
    where: Final = "" if path.endswith(".py") else " in the source this file is generated from"
    use: Final = f"real-looking {kind}; use {_example_replacement(kind)}{where} instead"
    match kind:
        case "email address":
            return f"{use}, or list a public inbox in PUBLIC_CONTACT_EMAILS"
        case _:
            return use


def unquote_git_path(raw_path: str) -> str:
    if not raw_path.startswith('"'):
        return raw_path.rstrip("\t")
    body: Final = raw_path[1 : raw_path.rindex('"')]
    return body.encode("utf-8").decode("unicode_escape").encode("latin-1").decode("utf-8", errors="replace")


def _header_path(file_header: str, path_re: re.Pattern[str], prefix: str) -> str | None:
    path_match: Final = path_re.search(file_header)
    if path_match is None:
        return None
    path: Final = unquote_git_path(path_match.group(1))
    return path.removeprefix(prefix) if path.startswith(prefix) else None


def _hunk_added_lines(path: str, start: str, body: str) -> Iterator[AddedLine]:
    added: Final = tuple(line[1:] for line in body.split("\n") if line.startswith("+"))
    return ((path, int(start) + offset, text) for offset, text in enumerate(added))


def _file_added_lines(file_diff: str) -> Iterator[AddedLine]:
    header, *hunks = DIFF_HUNK_RE.split(file_diff)
    path: Final = _header_path(header, DIFF_NEW_PATH_RE, "b/")
    if path is None:
        return iter(())
    return itertools.chain.from_iterable(
        _hunk_added_lines(path, start, body) for start, body in zip(hunks[0::2], hunks[1::2])
    )


def _parse_diff_added_lines(stdout: str) -> Iterator[AddedLine]:
    return itertools.chain.from_iterable(_file_added_lines(file_diff) for file_diff in DIFF_FILE_RE.split(stdout))


def _file_removed_texts(file_diff: str) -> Iterator[str]:
    header, *hunks = DIFF_HUNK_RE.split(file_diff)
    path: Final = _header_path(header, DIFF_OLD_PATH_RE, "a/")
    if path is None or not is_checked_path(path):
        return iter(())
    diff_lines: Final = itertools.chain.from_iterable(body.split("\n") for body in hunks[1::2])
    return (line[1:].strip() for line in diff_lines if line.startswith("-"))


def _removed_line_counts(stdout: str) -> Mapping[str, int]:
    return collections.Counter(
        itertools.chain.from_iterable(_file_removed_texts(file_diff) for file_diff in DIFF_FILE_RE.split(stdout))
    )


def _moved_line_indexes(texts: Sequence[str], removed_counts: Mapping[str, int]) -> frozenset[int]:
    indexes_by_text: Final = itertools.groupby(sorted(range(len(texts)), key=texts.__getitem__), key=texts.__getitem__)
    return frozenset(
        itertools.chain.from_iterable(
            itertools.islice(indexes, removed_counts.get(text, 0)) for text, indexes in indexes_by_text
        )
    )


def _untracked_file_lines(repo_root: Path, raw_entry: bytes) -> Iterator[AddedLine]:
    rel_path: Final = os.fsdecode(raw_entry)
    full_path: Final = repo_root / rel_path
    if not raw_entry or full_path.is_dir() or not full_path.exists():
        return iter(())
    contents: Final = full_path.read_bytes()
    if b"\0" in contents:
        return iter(())
    text: Final = contents.decode("utf-8", errors="replace")
    return ((rel_path, line_no, line) for line_no, line in enumerate(text.split("\n"), start=1))


def _read_untracked_lines(stdout: bytes, repo_root: Path) -> Iterator[AddedLine]:
    return itertools.chain.from_iterable(
        _untracked_file_lines(repo_root, raw_entry) for raw_entry in stdout.split(b"\0")
    )


def added_lines(base_ref: str, roots: Sequence[str], repo_root: Path) -> tuple[AddedLine, ...] | DiffError:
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
        encoding="utf-8",
        errors="replace",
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

    all_added: Final = itertools.chain(
        _parse_diff_added_lines(diff.stdout), _read_untracked_lines(untracked.stdout, repo_root)
    )
    candidates: Final = tuple(line for line in all_added if is_checked_path(line[0]))
    moved_indexes: Final = _moved_line_indexes(
        tuple(line[2].strip() for line in candidates), _removed_line_counts(diff.stdout)
    )
    return tuple(line for index, line in enumerate(candidates) if index not in moved_indexes)


def _source_file_lines(repo_root: Path, path: str) -> tuple[str, ...]:
    try:
        return tuple((repo_root / path).read_text(encoding="utf-8", errors="replace").split("\n"))
    except OSError:
        return ()


def _unchanged_previous_line(
    path: str, line_no: int, added: Mapping[tuple[str, int], str], source_lines: Mapping[str, Sequence[str]]
) -> str:
    if (path, line_no - 1) in added:
        return ""
    return "".join(source_lines.get(path, ())[line_no - 2 : line_no - 1])


def _following_line(path: str, line_no: int, source_lines: Mapping[str, Sequence[str]]) -> str:
    return "".join(source_lines.get(path, ())[line_no : line_no + 1])


def _iter_findings(lines: Sequence[AddedLine], source_lines: Mapping[str, Sequence[str]]) -> Iterator[Finding]:
    texts_by_location: Final = MappingProxyType({(path, line_no): text for path, line_no, text in lines})
    for path, line_no, text in lines:
        for kind in example_pii_kinds(
            text,
            _following_line(path, line_no, source_lines),
            _unchanged_previous_line(path, line_no, texts_by_location, source_lines),
        ):
            yield Finding(path=path, line_no=line_no, kind=kind, message=example_pii_message(kind, path))


def example_pii_findings(
    base_ref: str,
    roots: Sequence[str] = DEFAULT_ROOTS,
    repo_root: Path = REPO_ROOT,
) -> tuple[Finding, ...] | DiffError:
    rel_roots: Final = tuple(os.path.relpath(repo_root / root, repo_root) for root in roots)
    lines_result: Final = added_lines(base_ref, rel_roots, repo_root)
    if isinstance(lines_result, DiffError):
        return lines_result
    changed_paths: Final = frozenset(path for path, _, _ in lines_result)
    source_lines: Final = MappingProxyType({path: _source_file_lines(repo_root, path) for path in changed_paths})
    return tuple(_iter_findings(lines_result, source_lines))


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
