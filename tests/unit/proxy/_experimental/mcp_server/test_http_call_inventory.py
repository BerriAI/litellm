import ast
from pathlib import Path
from typing import Final

import pytest

PACKAGE: Final = Path(__file__).resolve().parents[5] / "litellm/proxy/_experimental/mcp_server"
METHODS: Final = frozenset(("get", "post", "put", "patch", "delete", "request", "send"))
FACTORIES: Final = frozenset(
    (
        "AsyncClient",
        "Client",
        "ClientSession",
        "AsyncHTTPHandler",
        "HTTPHandler",
        "get_async_httpx_client",
        "_upstream_client",
    )
)
ALLOWED: Final = {
    (
        "server.py",
        "_probe_upstream_auth",
    ): "Administrator-configured URL; redirects followed only on its origin while URL checks are on",
    ("openapi_to_mcp_generator.py", "create_tool_function.tool_function"): (
        "Destination checked before sending; a request hook keeps redirects on the starting origin"
    ),
    ("oauth_utils.py", "post_mcp_oauth_endpoint"): "Callers validate the token endpoint and pass its pinned addresses",
    (
        "outbound_credentials/sso_assertion_refresher.py",
        "post_form",
    ): "Token endpoint comes from the administrator's saved configuration",
}


def _factory(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in FACTORIES


def _http_receivers(tree: ast.AST) -> set[str]:
    clients: Final = {"client", "async_client", "http_client", "httpx", "requests", "aiohttp"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _factory(node.value):
            clients.update(ast.unparse(target) for target in node.targets)
        if isinstance(node, ast.AnnAssign) and node.value is not None and _factory(node.value):
            clients.add(ast.unparse(node.target))
        if isinstance(node, ast.withitem) and _factory(node.context_expr) and node.optional_vars is not None:
            clients.add(ast.unparse(node.optional_vars))
        if (
            isinstance(node, ast.arg)
            and node.annotation is not None
            and any(name in ast.unparse(node.annotation) for name in FACTORIES)
        ):
            clients.add(node.arg)
    return clients


def _http_calls(tree: ast.AST, clients: set[str], scope: tuple[str, ...] = ()) -> tuple[tuple[str, int], ...]:
    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        scope = (*scope, tree.name)
    own: Final = (
        ((".".join(scope), tree.lineno),)
        if isinstance(tree, ast.Call)
        and isinstance(tree.func, ast.Attribute)
        and tree.func.attr in METHODS
        and (ast.unparse(tree.func.value).removesuffix(".client") in clients or _factory(tree.func.value))
        else ()
    )
    return own + tuple(hit for child in ast.iter_child_nodes(tree) for hit in _http_calls(child, clients, scope))


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("receiver", ["client", "httpx", "http_client"])
def test_inventory_recognizes_http_methods(method: str, receiver: str) -> None:
    source: Final = f"async def fetch():\n    await {receiver}.{method}('https://example.com')\n"
    tree: Final = ast.parse(source)
    assert _http_calls(tree, _http_receivers(tree)) == (("fetch", 2),)


@pytest.mark.parametrize(
    "source,expected",
    [
        ("async def f():\n    outbound = httpx.AsyncClient()\n    await outbound.get(url)", (("f", 3),)),
        (
            "async def f():\n    async with aiohttp.ClientSession() as session:\n        await session.get(url)",
            (("f", 3),),
        ),
        ("async def f():\n    return await AsyncHTTPHandler().post(url)", (("f", 2),)),
        ("def f(options):\n    return options.get('url')", ()),
    ],
)
def test_inventory_distinguishes_clients_from_mappings(source: str, expected: tuple[tuple[str, int], ...]) -> None:
    tree: Final = ast.parse(source)
    assert _http_calls(tree, _http_receivers(tree)) == expected


def test_mcp_http_calls_have_documented_destinations() -> None:
    paths: Final = sorted(PACKAGE.rglob("*.py"))
    assert paths
    unexpected: Final[list[str]] = []
    for path in paths:
        relative: Final = path.relative_to(PACKAGE).as_posix()
        tree: Final = ast.parse(path.read_text(encoding="utf-8"))
        for function, line in _http_calls(tree, _http_receivers(tree)):
            if (relative, function) not in ALLOWED:
                unexpected.append(f"{relative}:{line} {function}")
    assert unexpected == [], "HTTP calls require a documented destination rule\n" + "\n".join(unexpected)
