"""One MCP invocation can discover additional quota scopes when the tool is resolved."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final, TypeAlias

from typing_extensions import NotRequired, ReadOnly, TypedDict


class RpmCharge(TypedDict):
    key: ReadOnly[str]
    value: ReadOnly[str]
    used: ReadOnly[int]
    legacy_bucket: NotRequired[ReadOnly[str]]


@dataclass(slots=True)
class McpRpmAdmission:
    """Only the envelope records charges. The resolved dispatch consumes them once."""

    charges: tuple[RpmCharge, ...] = ()

    def take(self) -> tuple[RpmCharge, ...]:
        charges: Final = self.charges
        self.charges = ()
        return charges


McpRpmStep: TypeAlias = McpRpmAdmission | tuple[RpmCharge, ...] | None
_mcp_rpm_step: Final[ContextVar[tuple[Mapping[str, object] | None, McpRpmStep] | None]] = ContextVar(
    "mcp_rpm_step", default=None
)


def current_mcp_rpm_step(request: Mapping[str, object] | None = None) -> McpRpmStep:
    binding: Final = _mcp_rpm_step.get()
    return binding[1] if binding is not None and binding[0] is request else None


@contextmanager
def mcp_rpm_step(step: McpRpmStep, request: Mapping[str, object] | None = None) -> Generator[None]:
    """Bind to the incoming dict, then to its subscribers after hooks may have replaced the dict."""
    token: Final = _mcp_rpm_step.set((request, step) if step is not None else None)
    try:
        yield
    finally:
        _mcp_rpm_step.reset(token)
