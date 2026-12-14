import os
import zipfile
from pathlib import Path
from typing import Final

import pytest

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


def _package(
    dist: Path,
    name: str,
    entry: str = "module.py",
    *,
    version: str = "1.2.3",
    requires: str = "",
    modified: int = 1000,
) -> None:
    wheel: Final = dist / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(entry, "")
        archive.writestr(
            f"{name}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n{requires}",
        )
    os.utime(wheel, (modified, modified))


@pytest.fixture
def dist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    directory: Final = tmp_path / "dist"
    directory.mkdir()
    return directory


def test_lengths_only_passes_without_installing(dist: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _package(dist, "litellm", "litellm/__init__.py")
    monkeypatch.setenv("PATH", "")
    assert main(["--lengths-only"]) == 0


def test_lengths_only_fails_on_an_overlong_path(dist: Path) -> None:
    _package(dist, "litellm", "a" * (FILE_BUDGET + 1))
    assert main(["--lengths-only"]) == 1


@pytest.mark.parametrize("offender", ["litellm", "litellm_runtime"])
def test_newer_wheel_does_not_hide_an_overlong_path_in_its_companion(
    dist: Path, offender: str, capsys: pytest.CaptureFixture[str]
) -> None:
    long_path: Final = "a" * (FILE_BUDGET + 1)
    for name in ("litellm", "litellm_runtime"):
        _package(
            dist,
            name,
            long_path if name == offender else "module.py",
            requires="Requires-Dist: litellm-runtime==1.2.3\n" if name == "litellm" else "",
            modified=1000 if name == offender else 2000,
        )

    assert main(["--lengths-only"]) == 1
    assert long_path in capsys.readouterr().out


def test_embedded_sdk_ignores_newer_unrelated_wheels(dist: Path) -> None:
    _package(dist, "litellm")
    for name in ("litellm_runtime", "litellm_core", "litellm_proxy"):
        _package(dist, name, "x" * (FILE_BUDGET + 1), modified=2000)

    assert main(["--lengths-only"]) == 0


def test_split_sdk_selects_the_pinned_prerelease_even_if_another_version_is_newer(dist: Path) -> None:
    _package(dist, "litellm", version="1.2.3rc1", requires="Requires-Dist: litellm_runtime == 1.2.3rc1\n")
    _package(dist, "litellm_runtime", version="1.2.3rc1")
    _package(dist, "litellm_runtime", "x" * (FILE_BUDGET + 1), modified=2000)
    assert main(["--lengths-only"]) == 0


@pytest.mark.parametrize("version", [None, "1.2.2", "1.2.3+local"])
def test_split_sdk_requires_the_exact_local_runtime(dist: Path, version: str | None) -> None:
    _package(dist, "litellm", requires="Requires-Dist: litellm-runtime==1.2.3\n")
    if version is not None:
        _package(dist, "litellm_runtime", version=version)
    assert main(["--lengths-only"]) == 1


def test_runtime_alone_cannot_pass_the_sdk_check(dist: Path) -> None:
    _package(dist, "litellm_runtime")
    assert main(["--lengths-only"]) == 1


def test_multiple_sdk_versions_require_a_clean_build_directory(dist: Path) -> None:
    _package(dist, "litellm", version="1.2.2")
    _package(dist, "litellm", version="1.2.3")
    assert main(["--lengths-only"]) == 1


@pytest.mark.parametrize(
    "requirement",
    [
        ">=1.2.3",
        "==1.2.2",
        "==1.2.*",
        "[proxy]==1.2.3",
        " @ file:///dist/litellm_runtime-1.2.3-py3-none-any.whl",
        '==1.2.3; sys_platform != "win32"',
        '==1.2.3; extra == "proxy"',
        "==1.2.3\nRequires-Dist: litellm_runtime==1.2.3",
    ],
)
def test_runtime_pin_must_be_unconditional_and_match_the_sdk_release(dist: Path, requirement: str) -> None:
    _package(dist, "litellm", requires=f"Requires-Dist: litellm-runtime{requirement}\n")
    _package(dist, "litellm_runtime")
    assert main(["--lengths-only"]) == 1


def test_renaming_a_stale_runtime_does_not_make_it_a_match(dist: Path) -> None:
    _package(dist, "litellm", requires="Requires-Dist: litellm-runtime==1.2.3\n")
    _package(dist, "litellm_runtime", version="1.2.2")
    (dist / "litellm_runtime-1.2.2-py3-none-any.whl").rename(dist / "litellm_runtime-1.2.3-py3-none-any.whl")
    assert main(["--lengths-only"]) == 1


def test_ambiguous_runtime_builds_require_a_clean_directory(dist: Path) -> None:
    _package(dist, "litellm", requires="Requires-Dist: litellm-runtime==1.2.3\n")
    _package(dist, "litellm_runtime")
    wheel: Final = dist / "litellm_runtime-1.2.3-py3-none-any.whl"
    (dist / "litellm_runtime-1.2.3-1-py3-none-any.whl").write_bytes(wheel.read_bytes())
    assert main(["--lengths-only"]) == 1
