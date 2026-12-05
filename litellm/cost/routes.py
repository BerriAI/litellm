from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypeAlias

from litellm.cost.shared.constants import A2A_CALL_TYPES, MCP_CALL_TYPE


@dataclass(frozen=True, slots=True)
class A2ARoute:
    pass


@dataclass(frozen=True, slots=True)
class McpRoute:
    pass


@dataclass(frozen=True, slots=True)
class UnroutedCall:
    """A call type that has no route of its own yet, priced by the shared flow in ``completion_cost``."""


CostRoute: TypeAlias = A2ARoute | McpRoute | UnroutedCall

_A2A: Final = A2ARoute()
_MCP: Final = McpRoute()
_UNROUTED: Final = UnroutedCall()


def cost_route(call_type: str) -> CostRoute:
    if call_type in A2A_CALL_TYPES:
        return _A2A
    if call_type == MCP_CALL_TYPE:
        return _MCP
    return _UNROUTED
