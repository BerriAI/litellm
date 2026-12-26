import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
from mcp.types import ListToolsResult, PaginatedRequestParams, Tool
from mcp_native_read import DiscoveryError, ToolRequest, discover, hosted_mcp_enabled, unique_name

pytest_plugins = ("pytester",)
SCHEDULED: Final = {
    "CI": "true",
    "BUILDKITE": "true",
    "BUILDKITE_SOURCE": "schedule",
    "BUILDKITE_PIPELINE_SLUG": "litellm-e2e",
    "BUILDKITE_BRANCH": "main",
    "BUILDKITE_PULL_REQUEST": "false",
    "BUILDKITE_STEP_KEY": "e2e-atlassian",
    "BUILDKITE_RETRY_COUNT": "0",
    "E2E_ATLASSIAN_V1": "1",
    "E2E_MCP_HOSTED": "1",
    "E2E_FIXTURE_MODE": "live",
}


@pytest.mark.parametrize("flag", ["CI", "BUILDKITE", "GITHUB_ACTIONS"])
def test_manual_opt_in_does_not_enable_hosted_reads_in_ci(flag: str) -> None:
    manual: Final = {"E2E_MCP_HOSTED": "1", "E2E_FIXTURE_MODE": "live", "E2E_MCP_ATLASSIAN_TOOL_PAGES": "stub"}
    assert not hosted_mcp_enabled({})
    assert not hosted_mcp_enabled({"E2E_MCP_HOSTED": "0"})
    assert hosted_mcp_enabled(manual)
    assert not hosted_mcp_enabled({**manual, flag: "true"})


def test_schedule_collects_only_the_ordinary_read_even_with_a_catalog(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in SCHEDULED.items():
        monkeypatch.setenv(name, value)
    for name in ("GITHUB_ACTIONS", "BUILDKITE_TAG", "E2E_PERF_TESTS", "PYTEST_ADDOPTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LITELLM_MASTER_KEY", "")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("E2E_MCP_ATLASSIAN_TOOL_PAGES", "stub")
    suite: Final = Path(__file__).resolve().parents[2] / "e2e"
    run: Final = pytester.runpytest_subprocess(
        "--collect-only", "-q", "--color=no", "-m", "mcp_hosted", str(suite / "mcp")
    )
    assert run.ret == pytest.ExitCode.OK
    assert [line.split("::")[-1] for line in run.stdout.lines if "::" in line] == ["test_atlassian_native_read"]
    assert not hosted_mcp_enabled(SCHEDULED)


@pytest.mark.parametrize(
    "name,value",
    [
        ("BUILDKITE", ""),
        ("BUILDKITE_PIPELINE_SLUG", "litellm-e2e-pr"),
        ("BUILDKITE_SOURCE", "trigger_job"),
        ("BUILDKITE_SOURCE", "ui"),
        ("BUILDKITE_SOURCE", "api"),
        ("BUILDKITE_PULL_REQUEST", "42"),
        ("BUILDKITE_BRANCH", "rc/test"),
        ("BUILDKITE_BRANCH", "stable/test"),
        ("BUILDKITE_BRANCH", "lts/test"),
        ("BUILDKITE_TAG", "release"),
        ("BUILDKITE_STEP_KEY", "e2e-attempt-0"),
        ("BUILDKITE_RETRY_COUNT", "1"),
        ("E2E_MCP_HOSTED", "0"),
        ("E2E_ATLASSIAN_V1", ""),
        ("E2E_PERF_TESTS", "1"),
        ("GITHUB_ACTIONS", "true"),
    ],
)
def test_other_jobs_cannot_enable_the_atlassian_read(name: str, value: str) -> None:
    assert not hosted_mcp_enabled({**SCHEDULED, name: value}, atlassian_read=True)


@pytest.mark.parametrize("names", [("a-read",), ("b-read", "a-read-more", "a-read")])
def test_exact_export(names: tuple[str, ...]) -> None:
    assert unique_name("a-read", iter(names)) == "a-read"


@pytest.mark.parametrize("names", [(), ("b-read", "a-read-more")])
def test_missing_export(names: tuple[str, ...]) -> None:
    with pytest.raises(DiscoveryError, match="missing tool"):
        unique_name("a-read", names)


def test_rejects_a_second_exact_name() -> None:
    with pytest.raises(DiscoveryError, match="ambiguous tool"):
        unique_name("a-read", iter(("a-read", "b-read", "a-read")))


def test_incomplete_listing() -> None:
    def names() -> Iterator[str]:
        yield "a-read"
        raise TimeoutError("second page")

    with pytest.raises(TimeoutError, match="second page"):
        unique_name("a-read", names())


class Pages:
    def __init__(self, pages: Iterator[ListToolsResult]) -> None:
        self.pages = pages

    async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult:
        return next(self.pages)


def page(cursor: str | None, required: tuple[str, ...] = ("id",), kind: str = "string") -> ListToolsResult:
    return ListToolsResult(
        next_cursor=cursor,
        tools=[
            Tool(
                name="a-read",
                input_schema={
                    "type": "object",
                    "properties": {"id": {"type": kind}},
                    "required": list(required),
                },
            )
        ],
    )


@pytest.mark.parametrize("cursor", ["", "repeat"])
def test_invalid_cursor_after_match(cursor: str) -> None:
    with pytest.raises(DiscoveryError, match="invalid cursor"):
        asyncio.run(
            discover(Pages(iter([page("repeat"), page(cursor)])), "a-read", ToolRequest("read", {"id": "issue"}))
        )


@pytest.mark.parametrize("required,kind", [(("other",), "string"), (("id", "extra"), "string"), (("id",), "integer")])
def test_argument_drift(required: tuple[str, ...], kind: str) -> None:
    with pytest.raises(DiscoveryError, match="changed"):
        asyncio.run(discover(Pages(iter([page(None, required, kind)])), "a-read", ToolRequest("read", {"id": "issue"})))


def test_last_allowed_page_must_be_terminal() -> None:
    prefix: Final = tuple(ListToolsResult(tools=[], next_cursor=str(index)) for index in range(31))
    assert (
        asyncio.run(discover(Pages(iter((*prefix, page(None)))), "a-read", ToolRequest("read", {"id": "issue"})))
        == "a-read"
    )
    with pytest.raises(DiscoveryError, match="incomplete listing"):
        asyncio.run(discover(Pages(iter((*prefix, page("another")))), "a-read", ToolRequest("read", {"id": "issue"})))


def test_incomplete_result_after_the_last_expected_tool_blocks_the_read() -> None:
    first: Final = ListToolsResult(tools=[Tool(name="a-guide", input_schema={})], next_cursor="next")
    last: Final = ListToolsResult(tools=[], result_type="input_required")
    request: Final = ToolRequest("read", {"id": "issue"}, later_page_catalog=frozenset(("a-guide", "a-read")))
    with pytest.raises(DiscoveryError, match="incomplete listing"):
        asyncio.run(discover(Pages(iter((first, page("last"), last))), "a-read", request))
