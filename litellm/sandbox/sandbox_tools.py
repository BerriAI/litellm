"""
Registry for sandbox tools configured via the proxy's top-level `sandbox_tools`.

A sandbox tool maps a name to a sandbox provider plus its credentials, so the
code interpreter interceptor can resolve a tool by name to provider/key/base.
"""

from collections.abc import Iterable, Iterator
from typing import Final

from litellm._logging import verbose_logger

_SANDBOX_TOOL_REGISTRY: dict[str, dict[str, object]] = {}
_DB_SANDBOX_TOOL_REGISTRY: dict[str, dict[str, object]] = {}


def _resolve_secret_value(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    if value.startswith("os.environ/"):
        from litellm.secret_managers.main import get_secret_str

        return get_secret_str(value)
    return value


def _iter_valid_tools(tools: Iterable[object]) -> Iterator[tuple[str, dict[str, object]]]:
    for tool in tools:
        if not isinstance(tool, dict):
            verbose_logger.warning("sandbox_tools: skipping non-dict entry %r", tool)
            continue
        name = tool.get("sandbox_tool_name")
        if not name:
            verbose_logger.warning("sandbox_tools: skipping entry missing 'sandbox_tool_name': %r", tool)
            continue
        params = tool.get("litellm_params") or {}
        provider = params.get("sandbox_provider")
        if not provider:
            verbose_logger.warning("sandbox_tools: skipping entry missing 'sandbox_provider': %r", tool)
            continue
        yield (
            name,
            {
                "sandbox_provider": provider,
                "api_key": _resolve_secret_value(params.get("api_key")),
                "api_base": _resolve_secret_value(params.get("api_base")),
                "fallbacks": tuple(f for f in (params.get("fallbacks") or ()) if isinstance(f, str)),
            },
        )


def register_sandbox_tools(tools: Iterable[object]) -> None:
    global _SANDBOX_TOOL_REGISTRY
    _SANDBOX_TOOL_REGISTRY = dict(_iter_valid_tools(tools))


def register_db_sandbox_tools(tools: Iterable[object]) -> None:
    global _DB_SANDBOX_TOOL_REGISTRY
    _DB_SANDBOX_TOOL_REGISTRY = dict(_iter_valid_tools(tools))


def resolve_sandbox_tool(name: str) -> dict[str, object] | None:
    return _DB_SANDBOX_TOOL_REGISTRY.get(name) or _SANDBOX_TOOL_REGISTRY.get(name)


def sandbox_tool_with_fallbacks(name: str) -> tuple[tuple[str, dict[str, object]], ...]:
    """The named tool followed by each of its fallbacks that is registered, in order, without repeats."""
    primary: Final = resolve_sandbox_tool(name)
    if primary is None:
        return ()
    fallbacks: Final = primary.get("fallbacks")
    names: Final = dict.fromkeys((name, *(fallbacks if isinstance(fallbacks, tuple) else ())))
    resolved: Final = ((n, resolve_sandbox_tool(n)) for n in names)
    return tuple((n, tool) for n, tool in resolved if tool is not None)


def list_sandbox_tools() -> dict[str, dict[str, object]]:
    return {**_SANDBOX_TOOL_REGISTRY, **_DB_SANDBOX_TOOL_REGISTRY}


def clear_sandbox_tools() -> None:
    register_sandbox_tools([])
    register_db_sandbox_tools([])
