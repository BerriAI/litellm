from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias

from litellm.cost.shared.constants import A2A_CALL_TYPES, MCP_CALL_TYPE

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


@dataclass(frozen=True, slots=True)
class CostRequest:
    call_type: str
    litellm_logging_obj: LitellmLoggingObject | None


@dataclass(frozen=True, slots=True)
class A2ARoute:
    pass


@dataclass(frozen=True, slots=True)
class McpRoute:
    pass


@dataclass(frozen=True, slots=True)
class UnroutedCall:
    """A call type that has no route of its own yet and is still priced by the shared body of `completion_cost`"""


CostRoute: TypeAlias = A2ARoute | McpRoute | UnroutedCall

_A2A_ROUTE: Final = A2ARoute()
_MCP_ROUTE: Final = McpRoute()
_UNROUTED_CALL: Final = UnroutedCall()


def cost_route(request: CostRequest) -> CostRoute:
    if request.call_type in A2A_CALL_TYPES:
        return _A2A_ROUTE
    if request.call_type == MCP_CALL_TYPE:
        return _MCP_ROUTE
    return _UNROUTED_CALL
