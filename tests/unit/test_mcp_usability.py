import asyncio
import json

import httpx2
import pytest
from mcp import types
from mcp_usability.agent import TaskRun, ToolCall, _record, answers
from mcp_usability.catalogs import PLANETSCALE_INSIGHTS, STATSIG
from mcp_usability.connections import ClientTool, client_tool_name, match_upstream
from mcp_usability.presets import _check, preset_report
from mcp_usability.score import agent_stats, components, efficiency, usability_score
from mcp_usability.surface import flat_schema_share, name_stats
from mcp_usability.tasks import TASKS
from mcp_usability.upstream import call, mcp_tool


def _client_tool(connection: str, mcp_name: str, server: str) -> ClientTool:
    upstream = match_upstream(mcp_name, None)
    assert upstream is not None and upstream[0] == server, mcp_name
    return ClientTool(connection, client_tool_name(connection, mcp_name), mcp_name, mcp_tool(upstream[1]), upstream)


def _run(arm: str, *, success: bool, calls: tuple[ToolCall, ...], tokens: int) -> TaskRun:
    return TaskRun("t", arm, "m", "eager", success, calls, tokens, 1.0, "statsig/Get_Gate_Details_by_ID")


def test_gateway_names_reproduce_the_reports_hash_collisions():
    gateway = [
        _client_tool("litellm", f"planetscale_insights-{tool.name}", "planetscale_insights")
        for tool in PLANETSCALE_INSIGHTS.tools
    ]
    direct = [
        _client_tool("planetscale_insights", tool.name, "planetscale_insights") for tool in PLANETSCALE_INSIGHTS.tools
    ]

    gateway_stats, direct_stats = name_stats(gateway), name_stats(direct)

    collided = [
        tool.visible_name
        for tool in gateway
        if tool.visible_name.startswith("mcp__litellm__planetscale_insights-planetscale_list_que_")
    ]
    assert len(collided) == 4 and all(len(name) == 64 for name in collided), collided
    assert gateway_stats.truncated > direct_stats.truncated
    assert gateway_stats.stem_collisions > direct_stats.stem_collisions
    assert gateway_stats.score < direct_stats.score


def test_prefix_mapping_picks_the_server_named_in_the_gateway_prefix():
    assert match_upstream("pganalyze-list_alerts", None)[0] == "pganalyze"
    assert match_upstream("resolve-list_alerts", None)[0] == "resolve"
    assert match_upstream("planetscale_insights-planetscale_list_databases", None)[0] == "planetscale_insights"
    assert match_upstream("list_databases", "pganalyze")[0] == "pganalyze"


def test_deduplicated_product_prefix_maps_to_the_prefixed_server():
    server, tool = match_upstream("planetscale_insights-list_databases", None)
    assert (server, tool.name) == ("planetscale_insights", "planetscale_list_databases")
    assert match_upstream("pganalyze-list_databases", None)[0] == "pganalyze"


def test_wrapper_arguments_count_against_flat_schemas():
    statsig = [_client_tool("statsig", tool.name, "statsig") for tool in STATSIG.tools]
    planetscale = [_client_tool("ps", tool.name, "planetscale_insights") for tool in PLANETSCALE_INSIGHTS.tools]

    assert flat_schema_share(statsig) == 0.0
    assert flat_schema_share(planetscale) == 1.0


def test_upstream_reports_where_arguments_are_invalid():
    bad = call(STATSIG, "Get_Gate_Details_by_ID", {"id": "checkout_v2"})
    good = call(STATSIG, "Get_Gate_Details_by_ID", {"pathParameters": {"id": "checkout_v2"}})

    assert bad.is_error and "pathParameters" in bad.content[0].text
    assert not good.is_error
    assert good.structured_content == json.loads(good.content[0].text)
    assert good.structured_content["rules"][0]["passPercentage"] == 37


def test_wrong_entity_is_an_upstream_error_not_the_answer():
    result = call(STATSIG, "Get_Gate_Details_by_ID", {"pathParameters": {"id": "checkout"}})

    assert result.is_error
    assert "37" not in result.content[0].text


def test_first_call_metrics_only_credit_the_first_call():
    right = ToolCall("a", "statsig/Get_Gate_Details_by_ID", True, False)
    wrong = ToolCall("b", "statsig/List_Gates", False, True)

    stats = agent_stats(
        [
            _run("litellm", success=True, calls=(wrong, right), tokens=200),
            _run("litellm", success=True, calls=(right,), tokens=100),
        ]
    )

    assert stats.first_tool_correct == 0.5
    assert stats.first_args_valid == 0.5
    assert stats.mean_retries == 0.5
    assert stats.mean_tool_calls == 1.5


def test_efficiency_is_relative_to_direct_and_capped():
    call_ = ToolCall("a", "statsig/Get_Gate_Details_by_ID", True, False)
    direct = agent_stats([_run("direct", success=True, calls=(call_,), tokens=1000)])
    slower = agent_stats([_run("litellm", success=True, calls=(call_, call_), tokens=4000)])
    faster = agent_stats([_run("litellm", success=True, calls=(call_,), tokens=500)])

    assert efficiency(slower, direct) == pytest.approx(0.5 * 0.5 + 0.5 * 0.25)
    assert efficiency(faster, direct) == 1.0


@pytest.mark.parametrize(
    ("parts", "expected"),
    (
        ({"task_success": 1, "first_tool_correct": 1, "first_args_valid": 1, "efficiency": 1, "surface": 1}, 100.0),
        ({"task_success": 0, "first_tool_correct": 1, "first_args_valid": 1, "efficiency": 1, "surface": 1}, 70.0),
        ({"task_success": 1, "first_tool_correct": 1, "first_args_valid": 1, "efficiency": 1, "surface": 0.5}, 87.5),
        ({"surface": 0.5}, 50.0),
    ),
)
def test_score_weights(parts, expected):
    assert usability_score(parts) == expected


def test_surface_only_score_without_agent_runs():
    assert components(None, None, surface=type("S", (), {"score": 0.8})()) == {"surface": 0.8}


def test_mcp_tool_keeps_annotations_and_output_schema():
    tool = mcp_tool(next(spec for spec in STATSIG.tools if spec.name == "Get_Gate_Details_by_ID"))

    assert isinstance(tool, types.Tool)
    assert tool.annotations.read_only_hint is True
    assert tool.output_schema is not None


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        ("The worst p99 latency is 4,312 ms.", True),
        ("The worst p99 latency is 4312ms.", True),
        ("The worst p99 latency is 96 ms.", False),
        ("The worst p99 latency is 14,312 ms.", False),
    ),
)
def test_answer_matching_accepts_thousands_separators(text, expected):
    task = next(task for task in TASKS if task.task_id == "planetscale_p99")

    assert answers(task, text) is expected


def _proxy_tool(name: str) -> ClientTool:
    return ClientTool("litellm", f"mcp__litellm__{name}", name, types.Tool(name=name, input_schema={}), None)


def test_proxy_calls_resolve_to_the_upstream_tool_the_search_returned():
    proxied = {}
    search = _record(
        _proxy_tool("search_tools"),
        {"query": "feature gate details"},
        json.dumps([{"tool_id": "abc", "name": "statsig-Get_Gate_Details_by_ID", "description": ""}]),
        False,
        proxied,
    )
    valid = _record(
        _proxy_tool("call_tool"),
        {"tool_id": "abc", "arguments": {"pathParameters": {"id": "checkout_v2"}}},
        "{}",
        False,
        proxied,
    )
    flat = _record(_proxy_tool("call_tool"), {"tool_id": "abc", "arguments": {"id": "checkout_v2"}}, "", True, proxied)
    unknown = _record(_proxy_tool("call_tool"), {"tool_id": "nope", "arguments": {}}, "", True, proxied)

    assert search.discovery and search.upstream is None
    assert (valid.upstream, valid.schema_valid, valid.discovery) == ("statsig/Get_Gate_Details_by_ID", True, False)
    assert (flat.upstream, flat.schema_valid) == ("statsig/Get_Gate_Details_by_ID", False)
    assert (unknown.upstream, unknown.schema_valid) == (None, False)


def test_first_call_metrics_skip_discovery_calls():
    search = ToolCall("search_tools", None, True, False, discovery=True)
    right = ToolCall("call_tool", "statsig/Get_Gate_Details_by_ID", True, False)

    stats = agent_stats([_run("litellm_proxy", success=True, calls=(search, search, right), tokens=100)])

    assert stats.first_tool_correct == 1.0
    assert stats.first_args_valid == 1.0
    assert stats.mean_tool_calls == 3.0


def _executor_tool(name: str) -> ClientTool:
    return ClientTool("executor", f"mcp__executor__{name}", name, types.Tool(name=name, input_schema={}), None)


@pytest.mark.parametrize(
    "calls, valid",
    [
        ({"path": "tools.statsig.Get_Gate_Details_by_ID", "input": {"pathParameters": {"id": "checkout_v2"}}}, True),
        ([{"path": "tools.statsig.Get_Gate_Details_by_ID", "input": '{"pathParameters": {"id": "x"}}'}], True),
        ({"path": "tools.statsig.Get_Gate_Details_by_ID", "input": {"id": "checkout_v2"}}, False),
    ],
)
def test_executor_call_resolves_its_path_and_checks_the_upstream_schema(calls, valid):
    recorded = _record(_executor_tool("call"), {"calls": calls}, '{"status":"completed"}', False, {})

    assert (recorded.upstream, recorded.schema_valid, recorded.discovery) == (
        "statsig/Get_Gate_Details_by_ID",
        valid,
        False,
    )


def test_executor_call_resolves_a_bracketed_app_slug():
    path = 'tools["planetscale-insights"].planetscale_get_branch'
    arguments = {"org": "acme", "database": "shop", "branch": "main"}

    recorded = _record(_executor_tool("call"), {"calls": {"path": path, "input": arguments}}, "{}", False, {})

    assert (recorded.upstream, recorded.schema_valid) == ("planetscale_insights/planetscale_get_branch", True)


def test_executor_call_counts_a_failed_inner_call_as_an_error():
    recorded = _record(
        _executor_tool("call"),
        {"calls": {"path": "tools.statsig.Get_Gate_Details_by_ID", "input": {}}},
        '{"status":"completed","execution":{"ok": false}}',
        False,
        {},
    )

    assert recorded.is_error


def test_executor_execute_credits_the_first_app_tool_its_program_calls():
    code = (
        'const hits = await tools.search({ query: "query latency" });\n'
        'return await tools["planetscale-insights"].planetscale_list_query_insights_for_branch({ org: "acme" });'
    )

    recorded = _record(_executor_tool("execute"), {"code": code}, '{"status":"completed"}', False, {})
    search = _record(_executor_tool("search"), {"query": "gate"}, "{}", False, {})

    assert recorded.upstream == "planetscale_insights/planetscale_list_query_insights_for_branch"
    assert search.discovery and search.upstream is None


_NPM_LATEST = {
    "@scope/live": {"dist-tags": {"latest": "2.0.0"}, "versions": {"2.0.0": {}}},
    "@scope/archived": {"dist-tags": {"latest": "0.6.2"}, "versions": {"0.6.2": {"deprecated": "Archived"}}},
}


def _registry(request: httpx2.Request) -> httpx2.Response:
    if request.url.host == "registry.npmjs.org":
        name = request.url.path.lstrip("/").replace("%2F", "/")
        return httpx2.Response(200, json=_NPM_LATEST[name]) if name in _NPM_LATEST else httpx2.Response(404)
    if request.url.host == "pypi.org":
        return httpx2.Response(200, json={"info": {"classifiers": ["Development Status :: 7 - Inactive"]}})
    return httpx2.Response(401 if request.url.host == "mcp.example.com" else 404)


def _stdio(package: str, command: str = "npx") -> dict[str, object]:
    return {"name": package, "transport": "stdio", "command": command, "args": ["-y", package]}


def _http(url: str) -> dict[str, object]:
    return {"name": url, "transport": "http", "url": url}


async def _checked(presets: list[dict[str, object]], stdio_enabled: bool):
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(_registry)) as client:
        return [await _check(client, preset, stdio_enabled) for preset in presets]


@pytest.mark.parametrize(
    "preset, stdio_enabled, problems",
    [
        (_stdio("@scope/live"), True, ()),
        (_stdio("@scope/live"), False, ("stdio disabled by default",)),
        (_stdio("@scope/gone"), True, ("package not published",)),
        (_stdio("@scope/archived"), True, ("package deprecated",)),
        (_stdio("inactive-mcp", "uvx"), True, ("package deprecated",)),
        (_http("https://mcp.example.com/mcp"), False, ()),
        (_http("https://moved.example.com/mcp"), False, ("url unreachable",)),
        (_http("http://localhost:3000/mcp"), False, ("url unreachable",)),
    ],
)
def test_presets_flag_what_breaks_when_an_admin_adds_them(preset, stdio_enabled, problems):
    (check,) = asyncio.run(_checked([preset], stdio_enabled))

    assert check.problems == problems


def test_preset_score_is_the_share_of_presets_that_work():
    checks = asyncio.run(
        _checked([_stdio("@scope/live"), _stdio("@scope/gone"), _http("https://mcp.example.com/mcp")], False)
    )

    assert preset_report(checks, False) == {
        "score": 0.33,
        "presets": 3,
        "usable": 1,
        "stdio_enabled": False,
        "problems": {"stdio disabled by default": 2, "package not published": 1},
        "broken": {
            "@scope/live": ["stdio disabled by default"],
            "@scope/gone": ["stdio disabled by default", "package not published"],
        },
    }
