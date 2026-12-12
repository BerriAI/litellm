from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
from _pytest.mark.structures import Mark, ParameterSet
from cli_harness.rate_limiter import RateBucket
from codex.setups import SETUPS, SecondModel, SetupId, switching_to
from e2e_metadata import Provider, Subject
from models import LiteLLMParamsBody

pytest_plugins = ("pytester",)

SETUP_IDS: Final[tuple[SetupId, ...]] = (
    "bedrock_mantle",
    "bedrock_runtime",
    "azure_openai",
    "openai",
    "claude_bedrock",
    "vertex_ai",
    "claude_azure_ai",
)
E2E_DIR: Final = Path(__file__).resolve().parents[2] / "e2e"

CONFTEST: Final = """
import pytest


@pytest.fixture
def setup(request, deployment):
    match request.node.callspec.id:
        case "vertex_ai":
            raise RuntimeError("could not register the model")
        case "azure_openai":
            raise AssertionError("the model never became servable")
    return deployment
"""
ROW: Final = """
import pytest
from codex.setups import require_feature, with_expected_failures

GAPS = {setup_id: "drops the tool" for setup_id in ("openai", "vertex_ai", "azure_openai", "claude_bedrock")}


@pytest.mark.parametrize("deployment", with_expected_failures(GAPS))
class TestCodexRow:
    def test_cell(self, request, setup):
        match request.node.callspec.id:
            case "openai":
                require_feature(False, "no web_search item")
            case "claude_bedrock":
                raise AssertionError("codex exited 101")
"""


def test_an_expected_failure_swallows_only_the_missing_feature(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(E2E_DIR))
    _ = pytester.makeconftest(CONFTEST)
    _ = (pytester.path / "test_row_e2e.py").write_text(ROW)

    run: Final = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-p", "no:asyncio", "-rA")

    run.assert_outcomes(passed=2, failed=1, errors=2, skipped=1, xfailed=1)
    run.stdout.fnmatch_lines_random(
        [
            "XFAIL *test_cell?openai? - drops the tool",
            "FAILED *test_cell?claude_bedrock? - Assertion*",
            "ERROR *test_cell?azure_openai? - AssertionError*",
            "ERROR *test_cell?vertex_ai? - RuntimeError*",
        ]
    )


def test_switching_adds_the_second_model_to_every_setup_and_hands_it_to_the_row() -> None:
    second: Final = SecondModel(LiteLLMParamsBody(model="openai/second-model"), RateBucket.OPENAI, Provider.OPENAI)
    rows: Final = switching_to(MappingProxyType({setup_id: second for setup_id in SETUP_IDS}))

    assert tuple(row.id for row in rows) == tuple(setup.id for setup in SETUPS)
    assert all(row.values == (*setup.values, second) for row, setup in zip(rows, SETUPS, strict=True))
    assert all(
        set(_subject(row).models) == {*_subject(setup).models, "openai/second-model"}
        and set(_subject(row).providers) == {*_subject(setup).providers, Provider.OPENAI}
        for row, setup in zip(rows, SETUPS, strict=True)
    )


def _subject(setup: ParameterSet) -> Subject:
    (subject,) = tuple(found for mark in setup.marks if (found := _meta_subject(mark)) is not None)
    return subject


def _meta_subject(mark: Mark | pytest.MarkDecorator) -> Subject | None:
    subject: Final[object] = mark.args[0] if mark.name == "meta" and mark.args else None
    return subject if isinstance(subject, Subject) else None
