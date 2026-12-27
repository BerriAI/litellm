import re
import sys
import zipfile
from pathlib import Path
from typing import Final, cast

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from tests.windows_tests.check_windows_wheel_install import (
    MAX_DIRECTORY_PATH,
    MAX_PATH,
    WORST_CASE_PREFIX,
    main,
    overlong_install_paths,
)

FILE_BUDGET = MAX_PATH - WORST_CASE_PREFIX - 1
DIRECTORY_BUDGET = MAX_DIRECTORY_PATH - WORST_CASE_PREFIX - 1


def _wheel(tmp_path, *entry_names):
    path = tmp_path / "pkg.whl"
    with zipfile.ZipFile(path, "w") as zf:
        for name in entry_names:
            zf.writestr(name, "{}")
    return str(path)


def test_flags_entry_one_char_over_budget(tmp_path):
    busts = "a" * (FILE_BUDGET + 1)
    assert overlong_install_paths(_wheel(tmp_path, busts)) == [busts]


def test_allows_entry_exactly_at_budget(tmp_path):
    at_limit = "a" * FILE_BUDGET
    assert overlong_install_paths(_wheel(tmp_path, at_limit, "litellm/__init__.py")) == []


def test_flags_directory_one_char_over_create_directory_limit(tmp_path):
    busts = "d" * (DIRECTORY_BUDGET + 1) + "/f"
    assert overlong_install_paths(_wheel(tmp_path, busts)) == [busts]


def test_allows_directory_exactly_at_create_directory_limit(tmp_path):
    at_limit = "d" * DIRECTORY_BUDGET + "/f"
    assert overlong_install_paths(_wheel(tmp_path, at_limit)) == []


@pytest.mark.parametrize(
    "entry",
    [
        "litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/guardrail_benchmarks/evals/block_disability_discrimination.jsonl",
        "litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/policy_templates/sg_pdpa_profiling_automated_decisions.yaml",
    ],
)
def test_flags_the_paths_that_overflowed_store_python(tmp_path, entry):
    """Both shipped in v1.103.1 and broke pip install under Microsoft Store Python (#43851)."""
    assert overlong_install_paths(_wheel(tmp_path, entry)) == [entry]


def test_orders_offenders_longest_first(tmp_path):
    longer = "a" * (FILE_BUDGET + 5)
    shorter = "b" * (FILE_BUDGET + 1)
    assert overlong_install_paths(_wheel(tmp_path, shorter, longer)) == [
        longer,
        shorter,
    ]


def _dist_with(tmp_path, *entry_names):
    dist = tmp_path / "dist"
    dist.mkdir()
    with zipfile.ZipFile(dist / "litellm-0-py3-none-any.whl", "w") as zf:
        for name in entry_names:
            zf.writestr(name, "{}")


def test_lengths_only_passes_without_installing(tmp_path, monkeypatch):
    _dist_with(tmp_path, "litellm/__init__.py")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "")
    assert main(["--lengths-only"]) == 0


def test_lengths_only_fails_on_an_overlong_path(tmp_path, monkeypatch):
    _dist_with(tmp_path, "a" * (FILE_BUDGET + 1))
    monkeypatch.chdir(tmp_path)
    assert main(["--lengths-only"]) == 1


def _excluded_from_the_wheel(entry: str) -> bool:
    pyproject: Final[dict[str, object]] = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    excludes: Final = cast(
        "list[object]", cast("dict[str, dict[str, object]]", pyproject["tool"])["maturin"]["exclude"]
    )
    globs: Final = [e for e in excludes if isinstance(e, str)]
    as_regex: Final = (re.escape(g).replace(r"\*\*", ".*").replace(r"\*", "[^/]*") for g in globs)
    return any(re.fullmatch(pattern, entry) for pattern in as_regex)


@pytest.mark.parametrize("section", ["fleet-models", "fleet-teams", "fleet-usage", "dataplanes", "roles", "audit"])
def test_wheel_leaves_out_the_admin_ui_prefetch_files_that_overflowed_store_python(
    tmp_path: Path, section: str
) -> None:
    """All six shipped in v1.115.1, when #60755 put the Admin UI export back in the wheel."""
    out: Final = "litellm/proxy/_experimental/out/control-plane"
    prefetch: Final = f"{out}/{section}/__next.!KGRhc2hib2FyZCk.control-plane.$d$section.__PAGE__.txt"
    page: Final = [f"{out}/{section}/index.html", f"{out}/{section}/index.txt", f"{out}/{section}/__next._tree.txt"]
    shipped: Final = [entry for entry in [prefetch, *page] if not _excluded_from_the_wheel(entry)]

    assert shipped == page, "the wheel must keep the page and drop only its overlong prefetch file"
    assert overlong_install_paths(_wheel(tmp_path, *shipped)) == []
    assert overlong_install_paths(_wheel(tmp_path, prefetch)) == [prefetch]
