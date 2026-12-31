import json
import re
from pathlib import Path
from typing import Final

import pytest

from backend.routes.allowlist import BACKEND_EXACT_PATHS, BACKEND_MOUNT_PATHS, BACKEND_PATH_PREFIXES
from gateway.routes.allowlist import GATEWAY_EXACT_PATHS, GATEWAY_PATH_PREFIXES
from litellm.proxy._types import LiteLLMRoutes

_INGRESS_TEMPLATE: Final = (
    Path(__file__).parents[4] / "litellm" / "deploy" / "helm" / "litellm" / "templates" / "ingress.yaml"
)

# A route template whose first segment is any provider name (/{provider}/v1/files). An Ingress Prefix cannot
# express it, so those requests reach the backend unless the provider has its own prefix above.
_PREFIXES_AN_INGRESS_CANNOT_ROUTE: Final = frozenset({"/{provider}/"})


def _template_block(name: str) -> str:
    match: Final = re.search(rf"\${name} := list(.*?)-}}}}", _INGRESS_TEMPLATE.read_text(), re.S)
    assert match is not None, f"${name} not found in {_INGRESS_TEMPLATE}"
    return match.group(1)


def _quoted_paths(block: str) -> frozenset[str]:
    return frozenset(re.findall(r'"(/[^"]*)"', block))


_CHART_PREFIX_GROUPS: Final = tuple(
    tuple(re.findall(r'"(/[^"]*)"', group))
    for group in re.findall(r"\(list ([^)]*)\)", _template_block("gatewayPrefixGroups"))
)
_CHART_PREFIXES: Final = _quoted_paths(_template_block("gatewayPrefixGroups"))
_CHART_EXACT_PATHS: Final = _quoted_paths(_template_block("gatewayExactPaths"))


def _backend_keeps(path: str) -> bool:
    return path in BACKEND_EXACT_PATHS or any(path.startswith(prefix) for prefix in BACKEND_PATH_PREFIXES)


_GATEWAY_ONLY_PREFIXES: Final = sorted(
    frozenset(prefix for prefix in GATEWAY_PATH_PREFIXES if not _backend_keeps(prefix))
    - _PREFIXES_AN_INGRESS_CANNOT_ROUTE
)
_GATEWAY_ONLY_EXACT_PATHS: Final = sorted(GATEWAY_EXACT_PATHS - BACKEND_EXACT_PATHS)


def _gateway_keeps(path: str) -> bool:
    return path in GATEWAY_EXACT_PATHS or any(path.startswith(prefix) for prefix in GATEWAY_PATH_PREFIXES)


def _routed_to_gateway_by_chart_prefix(path: str) -> bool:
    trimmed: Final = path.rstrip("/")
    return any(trimmed == prefix or trimmed.startswith(f"{prefix}/") for prefix in _CHART_PREFIXES)


def _gateway_serves_something_under(chart_prefix: str) -> bool:
    under: Final = f"{chart_prefix}/"
    by_prefix: Final = any(
        chart_prefix.startswith(prefix) or prefix.rstrip("/") == chart_prefix or prefix.startswith(under)
        for prefix in GATEWAY_PATH_PREFIXES
    )
    return by_prefix or any(path == chart_prefix or path.startswith(under) for path in GATEWAY_EXACT_PATHS)


@pytest.mark.parametrize("prefix", _GATEWAY_ONLY_PREFIXES)
def test_ingress_sends_every_gateway_only_prefix_to_the_gateway(prefix: str) -> None:
    assert _routed_to_gateway_by_chart_prefix(prefix)


@pytest.mark.parametrize("path", _GATEWAY_ONLY_EXACT_PATHS)
def test_ingress_sends_every_gateway_only_exact_path_to_the_gateway(path: str) -> None:
    assert path in _CHART_EXACT_PATHS or _routed_to_gateway_by_chart_prefix(path)


@pytest.mark.parametrize("chart_prefix", sorted(_CHART_PREFIXES))
def test_ingress_sends_no_prefix_to_the_gateway_that_the_gateway_dropped(chart_prefix: str) -> None:
    assert _gateway_serves_something_under(chart_prefix)


@pytest.mark.parametrize("chart_path", sorted(_CHART_EXACT_PATHS))
def test_ingress_sends_no_exact_path_to_the_gateway_that_the_gateway_dropped(chart_path: str) -> None:
    assert chart_path in GATEWAY_EXACT_PATHS


@pytest.mark.parametrize("group", _CHART_PREFIX_GROUPS, ids=lambda group: " ".join(group))
def test_each_gateway_prefix_group_fits_one_alb_rule(group: tuple[str, ...]) -> None:
    assert 1 <= len(group) <= 2, f"{group} needs {2 * len(group)} path-pattern values, an ALB rule takes 5"


def test_gateway_prefix_groups_list_each_prefix_once() -> None:
    flattened: Final = [prefix for group in _CHART_PREFIX_GROUPS for prefix in group]
    assert len(flattened) == len(set(flattened)), sorted(p for p in set(flattened) if flattened.count(p) > 1)


@pytest.mark.parametrize("group", _CHART_PREFIX_GROUPS, ids=lambda group: " ".join(group))
def test_each_gateway_prefix_group_lists_its_shorter_prefix_first(group: tuple[str, ...]) -> None:
    assert len(group[0]) <= len(group[-1]), f"{group} would order its ALB rule by the longer prefix"


# Azure Application Gateway (ingress.controller: appgw) serves a Prefix path as the string pattern
# <path>* and an Exact path as itself, and Azure allows 100 path rules per URL map (azure-docs
# application-gateway-limits.md, checked 2026-12-23). These tests mirror the template's appgw render:
# the exact paths, the stems, and <prefix>/ for every chart prefix neither of them covers.
_APPGW_EXACT_PATHS: Final = _quoted_paths(_template_block("appgwExactPaths"))
_APPGW_STEMS: Final = _quoted_paths(_template_block("appgwStemPatterns"))
_APPGW_PATTERNS: Final = _APPGW_STEMS | frozenset(
    f"{prefix}/"
    for prefix in _CHART_PREFIXES - _APPGW_EXACT_PATHS
    if not any(prefix.startswith(stem) for stem in _APPGW_STEMS)
)
_APPGW_UI_PATH_COUNT: Final = _template_block("uiPaths").count('"path"')
_MCP_REGISTRY: Final = Path(__file__).parents[4] / "litellm" / "proxy" / "mcp_registry.json"
_MCP_PRESET_NAMES: Final = tuple(server["name"] for server in json.loads(_MCP_REGISTRY.read_text())["servers"])
_GATEWAY_LLM_API_ROUTES: Final = sorted(
    route
    for route in frozenset(LiteLLMRoutes.llm_api_routes_without_mcp.value)
    if _gateway_keeps(route) and not _backend_keeps(route)
)


def _routed_to_gateway_by_appgw(path: str) -> bool:
    return path in _APPGW_EXACT_PATHS | _CHART_EXACT_PATHS or any(path.startswith(p) for p in _APPGW_PATTERNS)


def _string_prefix_overlap(a: str, b: str) -> str | None:
    if a.startswith(b):
        return a
    if b.startswith(a):
        return b
    return None


@pytest.mark.parametrize("prefix", _GATEWAY_ONLY_PREFIXES)
def test_appgw_sends_every_gateway_only_prefix_to_the_gateway(prefix: str) -> None:
    assert _routed_to_gateway_by_appgw(prefix)


@pytest.mark.parametrize("path", _GATEWAY_ONLY_EXACT_PATHS)
def test_appgw_sends_every_gateway_only_exact_path_to_the_gateway(path: str) -> None:
    assert _routed_to_gateway_by_appgw(path)


@pytest.mark.parametrize("route", _GATEWAY_LLM_API_ROUTES)
def test_appgw_sends_every_gateway_only_llm_api_route_to_the_gateway(route: str) -> None:
    assert _routed_to_gateway_by_appgw(route)


@pytest.mark.parametrize("endpoint", ("mcp", "authorize", "token", "register"))
@pytest.mark.parametrize("name", (*_MCP_PRESET_NAMES, "openai_docs", "vertex_search", "watsonx_tools", "chat_history"))
def test_appgw_routes_every_mcp_server_like_the_other_controllers(name: str, endpoint: str) -> None:
    path: Final = f"/{name}/{endpoint}"
    assert _routed_to_gateway_by_appgw(path) == _routed_to_gateway_by_chart_prefix(path)


@pytest.mark.parametrize("pattern", sorted(_APPGW_PATTERNS))
def test_appgw_pattern_captures_no_backend_prefix_the_gateway_dropped(pattern: str) -> None:
    for backend_prefix in (*BACKEND_PATH_PREFIXES, *BACKEND_MOUNT_PATHS):
        overlap: Final = _string_prefix_overlap(pattern, backend_prefix)
        if overlap is None:
            continue
        assert any(
            overlap.startswith(gateway_prefix) for gateway_prefix in GATEWAY_PATH_PREFIXES
        ), f"{pattern}* would send backend traffic under {overlap} to the gateway, which drops it"


@pytest.mark.parametrize("pattern", sorted(_APPGW_PATTERNS))
def test_appgw_pattern_captures_no_backend_exact_path_the_gateway_dropped(pattern: str) -> None:
    for path in sorted(BACKEND_EXACT_PATHS):
        if path.startswith(pattern):
            assert _gateway_keeps(path), f"{pattern}* would send backend-only {path} to the gateway"


def test_appgw_render_leaves_headroom_under_azure_path_rule_limit() -> None:
    catch_all: Final = 1
    exact: Final = len(_APPGW_EXACT_PATHS) + len(_CHART_EXACT_PATHS)
    rendered: Final = len(_APPGW_PATTERNS) + _APPGW_UI_PATH_COUNT + exact + catch_all
    assert rendered <= 95, (
        f"appgw would render {rendered} path rules on one host, Azure allows 100 per URL map and "
        "operators still need room for ingress.extraPaths, so merge new gateway prefixes into a stem "
        "in $appgwStemPatterns in deploy/helm/litellm/templates/ingress.yaml"
    )


_GOOGLE_GENAI_SDK_ROUTES: Final = tuple(
    route for route in LiteLLMRoutes.google_routes.value if not route.startswith("/antigravity/")
)


@pytest.mark.parametrize("route", _GOOGLE_GENAI_SDK_ROUTES)
def test_gateway_keeps_every_google_genai_route(route: str) -> None:
    assert _gateway_keeps(route)


# The Terraform modules route by path pattern (an AWS ALB path-pattern, a GCP URL map path): a
# trailing * matches any remainder and every other character is literal. A request that matches no
# pattern goes to the backend, which answers 404 for a gateway-only route.
_TERRAFORM_ROOT: Final = Path(__file__).parents[4] / "litellm" / "deploy" / "terraform" / "litellm"


def _terraform_gateway_patterns(cloud: str) -> frozenset[str]:
    match: Final = re.search(r"gateway_path_prefixes = \[(.*?)\n  \]", (_TERRAFORM_ROOT / cloud / "locals.tf").read_text(), re.S)
    assert match is not None, f"gateway_path_prefixes not found for {cloud}"
    return _quoted_paths(match.group(1))


def _routed_to_gateway_by_terraform(cloud: str, path: str) -> bool:
    return any(
        path.startswith(pattern[:-1]) if pattern.endswith("*") else path == pattern
        for pattern in _terraform_gateway_patterns(cloud)
    )


@pytest.mark.parametrize("cloud", ("aws", "gcp"))
@pytest.mark.parametrize("prefix", _GATEWAY_ONLY_PREFIXES)
def test_terraform_sends_every_gateway_only_prefix_to_the_gateway(cloud: str, prefix: str) -> None:
    served: Final = (f"{prefix}child",) if prefix.endswith("/") else (prefix, f"{prefix}/child")
    assert [path for path in served if not _routed_to_gateway_by_terraform(cloud, path)] == []


@pytest.mark.parametrize("cloud", ("aws", "gcp"))
@pytest.mark.parametrize("path", _GATEWAY_ONLY_EXACT_PATHS)
def test_terraform_sends_every_gateway_only_exact_path_to_the_gateway(cloud: str, path: str) -> None:
    assert _routed_to_gateway_by_terraform(cloud, path)
