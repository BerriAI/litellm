"""
Registry for sandbox tools configured via the proxy's top-level `sandbox_tools`.

A sandbox tool maps a name to a sandbox provider plus its credentials, so the
code interpreter interceptor can resolve a tool by name to provider/key/base.
"""

from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger

_ENTRY: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_FALLBACKS: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])


class ResolvedSandboxTool(TypedDict):
    sandbox_provider: ReadOnly[str]
    api_key: ReadOnly[str | None]
    api_base: ReadOnly[str | None]
    fallbacks: ReadOnly[tuple[str, ...]]


_SANDBOX_TOOL_REGISTRY: dict[str, ResolvedSandboxTool] = {}


class _DbSandboxTools:
    """Tools connected through the proxy DB. They take precedence over a config.yaml tool of the same name."""

    def __init__(self) -> None:
        self.tools: Mapping[str, ResolvedSandboxTool] = MappingProxyType({})

    def replace(self, tools: Iterable[object]) -> None:
        self.tools = MappingProxyType(dict(_iter_valid_tools(tools)))


_DB_SANDBOX_TOOLS: Final = _DbSandboxTools()


def _resolve_secret_value(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if value.startswith("os.environ/"):
        from litellm.secret_managers.main import get_secret_str

        return get_secret_str(value)
    return value


def _fallback_names(value: object) -> tuple[str, ...]:
    try:
        return tuple(_FALLBACKS.validate_python(value or ()))
    except ValidationError:
        return ()


def _iter_valid_tools(tools: Iterable[object]) -> Iterator[tuple[str, ResolvedSandboxTool]]:
    for tool in tools:
        try:
            entry = _ENTRY.validate_python(tool)
            params = _ENTRY.validate_python(entry.get("litellm_params") or {})
        except ValidationError:
            verbose_logger.warning("sandbox_tools: skipping non-dict entry %r", tool)
            continue
        name = entry.get("sandbox_tool_name")
        if not isinstance(name, str) or not name:
            verbose_logger.warning("sandbox_tools: skipping entry missing 'sandbox_tool_name': %r", tool)
            continue
        provider = params.get("sandbox_provider")
        if not isinstance(provider, str) or not provider:
            verbose_logger.warning("sandbox_tools: skipping entry missing 'sandbox_provider': %r", tool)
            continue
        yield (
            name,
            {
                "sandbox_provider": provider,
                "api_key": _resolve_secret_value(params.get("api_key")),
                "api_base": _resolve_secret_value(params.get("api_base")),
                "fallbacks": _fallback_names(params.get("fallbacks")),
            },
        )


def register_sandbox_tools(tools: Iterable[object]) -> None:
    global _SANDBOX_TOOL_REGISTRY
    _SANDBOX_TOOL_REGISTRY = dict(_iter_valid_tools(tools))


def register_db_sandbox_tools(tools: Iterable[object]) -> None:
    _DB_SANDBOX_TOOLS.replace(tools)


def resolve_sandbox_tool(name: str) -> ResolvedSandboxTool | None:
    return _DB_SANDBOX_TOOLS.tools.get(name) or _SANDBOX_TOOL_REGISTRY.get(name)


def sandbox_tool_with_fallbacks(name: str) -> tuple[tuple[str, ResolvedSandboxTool], ...]:
    """The named tool followed by each of its fallbacks that is registered, in order, without repeats."""
    primary: Final = resolve_sandbox_tool(name)
    if primary is None:
        return ()
    names: Final = dict.fromkeys((name, *primary["fallbacks"]))
    resolved: Final = ((n, resolve_sandbox_tool(n)) for n in names)
    return tuple((n, tool) for n, tool in resolved if tool is not None)


def list_sandbox_tools() -> Mapping[str, ResolvedSandboxTool]:
    return {**_SANDBOX_TOOL_REGISTRY, **_DB_SANDBOX_TOOLS.tools}


def clear_sandbox_tools() -> None:
    register_sandbox_tools([])
    register_db_sandbox_tools([])
