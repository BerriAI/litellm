from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

CHECK: Final = Path(__file__).resolve().parents[2] / ".github/scripts/ci/check_readme_provider_links.py"
DOCS_HOST: Final = "https://docs.litellm.ai"


@pytest.fixture
def docs_checkout(tmp_path: Path) -> Path:
    checkout: Final = tmp_path / "litellm-docs"
    sources: Final = {
        "providers/index.mdx": "# Providers",
        "providers/anthropic.md": "# Anthropic",
        "providers/nested/README.mdx": "# Nested",
        "providers/folder/folder.md": "# Folder",
        "providers/original.md": "---\nslug: /providers/renamed\n---\n",
        "providers/relative.md": '---\nslug: "new-relative"\n---\n',
        "root.md": "---\nslug: new-root\n---\n",
        "providers/draft.md": "---\ndraft: true\n---\n",
    }
    for relative, content in sources.items():
        source: Final = checkout / "docs" / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(content, encoding="utf-8")
    (checkout / "docusaurus.config.js").write_text(
        """module.exports = { plugins: [['@docusaurus/plugin-client-redirects', {
        redirects: [
          {from: ['/docs/providers/old', '/docs/providers/legacy'], to: '/docs/providers/anthropic#setup'},
          {from: '/docs/providers/stale', to: '/docs/providers/draft'},
          // {from: '/docs/providers/disabled', to: '/docs/providers/anthropic'},
          /* {from: '/docs/providers/also-disabled', to: '/docs/providers/anthropic'}, */
        ],
    }]] };
""",
        encoding="utf-8",
    )
    return checkout


def _run(tmp_path: Path, docs_checkout: Path, extra_rows: str = "") -> subprocess.CompletedProcess[str]:
    readme: Final = tmp_path / "README.md"
    readme.write_text(
        f"""# LiteLLM

### Supported Providers ([Docs]({DOCS_HOST}/docs/providers))

| Provider | Completion |
| --- | --- |
| [Overview]({DOCS_HOST}/docs/providers/) | Yes |
| [Anthropic]({DOCS_HOST}/docs/providers/anthropic?ref=readme#setup) | Yes |
| [Nested]({DOCS_HOST}/docs/providers/nested) | Yes |
| [Folder]({DOCS_HOST}/docs/providers/folder) | Yes |
| [Renamed]({DOCS_HOST}/docs/providers/renamed) | Yes |
| [Relative]({DOCS_HOST}/docs/providers/new-relative) | Yes |
| [Root]({DOCS_HOST}/docs/new-root) | Yes |
| [Redirect]({DOCS_HOST}/docs/providers/legacy) | Yes |
| Unlinked (`not_documented`) | Yes |
| [External](https://example.com/docs/provider) | Yes |
{extra_rows}

| [Unrelated]({DOCS_HOST}/docs/does-not-exist) | Yes |
""",
        encoding="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-I", str(CHECK), "--readme", str(readme), "--docs-checkout", str(docs_checkout)],
        capture_output=True,
        check=False,
        text=True,
    )


def test_accepts_routes_and_redirects_from_the_docs_checkout(tmp_path: Path, docs_checkout: Path) -> None:
    result: Final = _run(tmp_path, docs_checkout)
    assert (result.returncode, result.stderr) == (0, "")


@pytest.mark.parametrize("route", ["typo", "original", "draft", "stale", "disabled", "also-disabled"])
def test_rejects_unpublished_provider_routes(tmp_path: Path, docs_checkout: Path, route: str) -> None:
    url: Final = f"{DOCS_HOST}/docs/providers/{route}"
    result: Final = _run(tmp_path, docs_checkout, f"| [Bad Provider]({url}) | Yes |")
    assert (result.returncode, result.stderr.splitlines()) == (
        1,
        ["Update or remove these README provider links:", f"Bad Provider: {url}"],
    )


@pytest.mark.parametrize("row", ["  | [Bad Provider]({url}) | Yes |", "[Bad Provider](<{url}>) | Yes"])
def test_rejects_broken_links_in_alternative_table_syntax(tmp_path: Path, docs_checkout: Path, row: str) -> None:
    url: Final = f"{DOCS_HOST}/docs/providers/misspelled"
    result: Final = _run(tmp_path, docs_checkout, row.format(url=url))
    assert (result.returncode, result.stderr.splitlines()) == (
        1,
        ["Update or remove these README provider links:", f"Bad Provider: {url}"],
    )
