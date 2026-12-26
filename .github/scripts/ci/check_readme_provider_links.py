"""Check LiteLLM docs links in the root README's provider table."""

from __future__ import annotations

import argparse
import re
from itertools import takewhile
from pathlib import Path
from posixpath import normpath
from typing import Final
from urllib.parse import unquote, urlsplit

import yaml

PROVIDER_TABLE: Final = re.compile(
    r"^#{2,3} Supported Providers\b[^\n]*\n(.*?)(?=^#{1,3} |\Z)", re.MULTILINE | re.DOTALL
)
TABLE_HEADER: Final = re.compile(r"^ *\|? *Provider *\|[^\n]*\n *\|? *(?::?-+:? *\| *)+:?-+:? *\|? *$", re.MULTILINE)
ROW_LINK: Final = re.compile(r"^ *\|? *\[([^\]\n]+)\]\( *(?:<([^>]+)>|([^\s)]+))(?=\s|\))")
FRONT_MATTER: Final = re.compile(r"\A---\n(.*?)\n---(?:\n|\Z)", re.DOTALL)
NUMBER_PREFIX: Final = re.compile(r"^(?!\d+[-_.]\d+)\d+\s*[-_.]+\s*(?=[^-_.\s])")
JS_STRING_OR_COMMENT: Final = re.compile(
    r"""('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|`(?:[^`\\]|\\.)*`)|//[^\n]*|/\*[\s\S]*?\*/"""
)
REDIRECT_BLOCK: Final = re.compile(r"^\s*redirects:\s*\[\s*\n(.*?)^\s*\],", re.MULTILINE | re.DOTALL)
REDIRECT_ENTRY: Final = re.compile(
    r"""\{\s*from:\s*(\[[^\]]+\]|['"][^'"]+['"])\s*,\s*to:\s*['"](/[^'"]+)['"]\s*,?\s*\}"""
)
REDIRECT_SOURCE: Final = re.compile(r"""['"](/[^'"]+)['"]""")


def _path(url: str) -> str:
    return unquote(urlsplit(url).path).rstrip("/")


def _doc_route(source: Path, docs_root: Path) -> str | None:
    relative: Final = source.relative_to(docs_root)
    if any(part.startswith((".", "_")) for part in relative.parts):
        return None

    front_matter: Final = FRONT_MATTER.match(source.read_text(encoding="utf-8-sig"))
    metadata: Final = yaml.safe_load(front_matter[1]) if front_matter else None
    if isinstance(metadata, dict) and metadata.get("draft") is True:
        return None

    trim_number: Final = not isinstance(metadata, dict) or metadata.get("parse_number_prefixes") is not False
    parts: Final = (
        tuple(NUMBER_PREFIX.sub("", part) for part in relative.with_suffix("").parts)
        if trim_number
        else relative.with_suffix("").parts
    )
    parent: Final = "/" + "/".join(parts[:-1]) if len(parts) > 1 else ""
    filename: Final = parts[-1]
    slug: Final = metadata.get("slug") if isinstance(metadata, dict) else None
    doc_id: Final = metadata.get("id") if isinstance(metadata, dict) else None
    if isinstance(slug, str):
        return "/docs" + normpath(f"{parent}/{slug}" if not slug.startswith("/") else slug).rstrip("/")
    if filename.lower() in {"index", "readme", parts[-2].lower() if len(parts) > 1 else ""}:
        return "/docs" + parent.rstrip("/")
    name: Final = doc_id if isinstance(doc_id, str) else filename
    return "/docs" + normpath(f"{parent}/{name}")


def _has_redirect(config: str, route: str, pages: frozenset[str]) -> bool:
    # Read literal entries from the docs checkout's client-redirects config, without executing it.
    uncommented: Final = JS_STRING_OR_COMMENT.sub(lambda match: match[1] or "", config)
    block: Final = REDIRECT_BLOCK.search(uncommented)
    if block is None:
        return False
    return any(
        _path(destination) in pages and route in tuple(map(_path, REDIRECT_SOURCE.findall(sources)))
        for sources, destination in REDIRECT_ENTRY.findall(block[1])
    )


def check(readme: Path, docs_checkout: Path) -> tuple[str, ...]:
    docs_root: Final = docs_checkout / "docs"
    if not docs_root.is_dir():
        raise ValueError(f"Missing docs checkout: {docs_root}")

    table: Final = PROVIDER_TABLE.search(readme.read_text(encoding="utf-8"))
    if table is None:
        raise ValueError(f"Missing Supported Providers section in {readme}")
    header: Final = TABLE_HEADER.search(table[1])
    if header is None:
        raise ValueError(f"Missing provider table header in {readme}")

    rows: Final = takewhile(lambda line: bool(line.strip()), table[1][header.end() :].splitlines()[1:])
    destinations: Final = (
        (match[1], match[2] or match[3]) for row in rows if (match := ROW_LINK.match(row)) is not None
    )
    links: Final = tuple((name, url) for name, url in destinations if urlsplit(url).hostname == "docs.litellm.ai")
    if not links:
        raise ValueError(f"No LiteLLM docs links in the provider table in {readme}")

    sources: Final = (
        source for source in docs_root.rglob("*") if source.suffix in {".md", ".mdx"} and source.is_file()
    )
    pages: Final = frozenset(route for source in sources if (route := _doc_route(source, docs_root)) is not None)
    config: Final = (docs_checkout / "docusaurus.config.js").read_text(encoding="utf-8")
    return tuple(
        f"{name}: {url}"
        for name, url in links
        if (route := _path(url)) not in pages and not _has_redirect(config, route, pages)
    )


def main() -> int:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--docs-checkout", type=Path, default=Path("docs/my-website"))
    args: Final = parser.parse_args()
    try:
        broken: Final = check(args.readme, args.docs_checkout)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"{error}\n")
    if broken:
        parser.exit(1, "Update or remove these README provider links:\n" + "\n".join(broken) + "\n")
    print("README provider docs links match the docs checkout.")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
