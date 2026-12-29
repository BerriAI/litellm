import os
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import pytest
from packaging.requirements import Requirement

from tests.windows_tests.check_windows_wheel_install import (
    MAX_DIRECTORY_PATH,
    MAX_PATH,
    WORST_CASE_PREFIX,
    Checked,
    LoosePin,
    MetadataMismatch,
    NotOneWheel,
    Overlong,
    Rejection,
    Unreadable,
    check,
    main,
    overlong_install_paths,
)

FILE_BUDGET: Final = MAX_PATH - WORST_CASE_PREFIX - 1
DIRECTORY_BUDGET: Final = MAX_DIRECTORY_PATH - WORST_CASE_PREFIX - 1
LONG: Final = "a" * (FILE_BUDGET + 1)
CONTENT_FILTER: Final = "litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter"


def _wheel(tmp_path: Path, *entry_names: str) -> str:
    path: Final = tmp_path / "pkg.whl"
    with zipfile.ZipFile(path, "w") as zf:
        for name in entry_names:
            zf.writestr(name, "{}")
    return str(path)


@pytest.mark.parametrize(
    ("entry", "busts"),
    [
        pytest.param(LONG, True, id="file one character over the budget"),
        pytest.param("a" * FILE_BUDGET, False, id="file exactly at the budget"),
        pytest.param("d" * (DIRECTORY_BUDGET + 1) + "/f", True, id="directory one character over the limit"),
        pytest.param("d" * DIRECTORY_BUDGET + "/f", False, id="directory exactly at the limit"),
        pytest.param(
            f"{CONTENT_FILTER}/guardrail_benchmarks/evals/block_disability_discrimination.jsonl",
            True,
            id="benchmark that broke Store Python installs in v1.103.1 (#43851)",
        ),
        pytest.param(
            f"{CONTENT_FILTER}/policy_templates/sg_pdpa_profiling_automated_decisions.yaml",
            True,
            id="policy template that broke Store Python installs in v1.103.1 (#43851)",
        ),
    ],
)
def test_flags_only_entries_that_bust_a_windows_limit(tmp_path: Path, entry: str, busts: bool) -> None:
    assert overlong_install_paths(_wheel(tmp_path, entry)) == ([entry] if busts else [])


def test_orders_offenders_longest_first(tmp_path: Path) -> None:
    longer: Final = "a" * (FILE_BUDGET + 5)
    assert overlong_install_paths(_wheel(tmp_path, LONG, longer)) == [longer, LONG]


@dataclass(frozen=True, slots=True)
class Built:
    name: str
    version: str = "1.2.3"
    requires: tuple[str, ...] = ()
    entry: str = "module.py"
    newer: bool = False
    renamed: str | None = None
    metadata_version: str | None = None

    @property
    def wheel(self) -> str:
        return self.renamed or f"{self.name}-{self.version}-py3-none-any.whl"


def build(dist: Path, wheels: tuple[Built, ...]) -> Path:
    for built in wheels:
        path: Final = dist / built.wheel
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(built.entry, "")
            archive.writestr(
                f"{built.name}-{built.version}.dist-info/METADATA",
                "".join(
                    (
                        "Metadata-Version: 2.4\n",
                        f"Name: {built.name}\n",
                        f"Version: {built.metadata_version or built.version}\n",
                        *(f"Requires-Dist: {requirement}\n" for requirement in built.requires),
                    )
                ),
            )
        modified: Final = 2000 if built.newer else 1000
        os.utime(path, (modified, modified))
    return dist


PIN: Final = "litellm-runtime==1.2.3"
SDK: Final = Built("litellm")
SPLIT_SDK: Final = replace(SDK, requires=(PIN,))
RUNTIME: Final = Built("litellm_runtime")
PRERELEASE_SDK: Final = Built("litellm", "1.2.3rc1", requires=("litellm_runtime == 1.2.3rc1",))
PRERELEASE_RUNTIME: Final = Built("litellm_runtime", "1.2.3rc1")
ANY_SDK: Final = "litellm-*.whl"
PINNED_RUNTIME: Final = "litellm_runtime-1.2.3-*.whl"


@pytest.mark.parametrize(
    ("dist", "expected"),
    [
        pytest.param((SDK,), Checked((SDK.wheel,)), id="sdk that declares no runtime"),
        pytest.param(
            (SDK, *(Built(name, entry=LONG, newer=True) for name in ("litellm_runtime", "litellm_core", "litellm_proxy"))),
            Checked((SDK.wheel,)),
            id="sdk that declares no runtime ignores newer wheels beside it",
        ),
        pytest.param(
            (PRERELEASE_SDK, PRERELEASE_RUNTIME, replace(RUNTIME, entry=LONG, newer=True)),
            Checked((PRERELEASE_SDK.wheel, PRERELEASE_RUNTIME.wheel)),
            id="sdk takes the prerelease runtime it pins over a newer release",
        ),
        pytest.param(
            (replace(SPLIT_SDK, entry=LONG), replace(RUNTIME, newer=True)),
            Overlong(SDK.wheel, (LONG,)),
            id="newer runtime does not hide an overlong sdk path",
        ),
        pytest.param(
            (replace(SPLIT_SDK, newer=True), replace(RUNTIME, entry=LONG)),
            Overlong(RUNTIME.wheel, (LONG,)),
            id="newer sdk does not hide an overlong runtime path",
        ),
        pytest.param((RUNTIME,), NotOneWheel(ANY_SDK, 0), id="runtime without an sdk"),
        pytest.param((replace(SDK, version="1.2.2"), SDK), NotOneWheel(ANY_SDK, 2), id="two sdk versions"),
        pytest.param((SPLIT_SDK,), NotOneWheel(PINNED_RUNTIME, 0), id="pinned runtime is missing"),
        pytest.param(
            (SPLIT_SDK, replace(RUNTIME, version="1.2.2")),
            NotOneWheel(PINNED_RUNTIME, 0),
            id="only an older runtime is present",
        ),
        pytest.param(
            (SPLIT_SDK, replace(RUNTIME, version="1.2.3+local")),
            NotOneWheel(PINNED_RUNTIME, 0),
            id="only a locally labelled runtime is present",
        ),
        pytest.param(
            (SPLIT_SDK, RUNTIME, replace(RUNTIME, renamed="litellm_runtime-1.2.3-1-py3-none-any.whl")),
            NotOneWheel(PINNED_RUNTIME, 2),
            id="two builds of the pinned runtime",
        ),
        pytest.param(
            (SPLIT_SDK, replace(RUNTIME, metadata_version="1.2.2")),
            MetadataMismatch(RUNTIME.wheel),
            id="runtime metadata names another version than its file",
        ),
        pytest.param(
            (SPLIT_SDK, replace(RUNTIME, version="1.2.2", renamed=RUNTIME.wheel)),
            Unreadable(reason=""),
            id="older runtime renamed to the pinned version",
        ),
    ],
)
def test_check_reports_what_it_found_in_the_build_directory(
    tmp_path: Path, dist: tuple[Built, ...], expected: Checked | Rejection
) -> None:
    assert check(build(tmp_path, dist)) == expected


@pytest.mark.parametrize(
    "requires",
    [
        ("litellm-runtime>=1.2.3",),
        ("litellm-runtime==1.2.2",),
        ("litellm-runtime==1.2.*",),
        ("litellm-runtime[proxy]==1.2.3",),
        ("litellm-runtime @ file:///dist/litellm_runtime-1.2.3-py3-none-any.whl",),
        ('litellm-runtime==1.2.3; sys_platform != "win32"',),
        ('litellm-runtime==1.2.3; extra == "proxy"',),
        (PIN, "litellm_runtime==1.2.3"),
    ],
)
def test_runtime_pin_must_be_unconditional_and_match_the_sdk_release(tmp_path: Path, requires: tuple[str, ...]) -> None:
    dist: Final = build(tmp_path, (replace(SDK, requires=requires), RUNTIME))
    assert check(dist) == LoosePin(SDK.wheel, Requirement(PIN), tuple(map(Requirement, requires)))


def test_lengths_only_passes_without_installing(tmp_path: Path) -> None:
    assert main(["--lengths-only"], build(tmp_path, (SDK,))) == 0


def test_rejected_build_exits_nonzero_and_prints_the_reason(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--lengths-only"], build(tmp_path, (replace(SDK, entry=LONG),))) == 1
    assert LONG in capsys.readouterr().out
