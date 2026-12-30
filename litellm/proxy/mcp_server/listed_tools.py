"""What tools/call hooks are told about a tool: the description and input schema its caller was last shown."""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Final

from mcp.types import Tool as MCPTool
from pydantic import TypeAdapter

_FRESH_SECONDS: Final = 600.0
_PAUSE_AFTER_FAILURE_SECONDS: Final = 60.0
_CALLERS_PER_SERVER: Final = 256
_MAX_BYTES: Final = 32 * 1024 * 1024
_CALLER_BYTES: Final = 1024
_ENTRY_BYTES: Final = 256
_STORED_TOOL: Final = TypeAdapter(dict[str, object])


@dataclass(frozen=True, slots=True)
class _Definitions:
    key: bytes
    by_name: Mapping[str, bytes]
    size: int


@dataclass(frozen=True, slots=True)
class _Shown:
    definitions: _Definitions
    refresh_at: float


@dataclass(frozen=True, slots=True)
class _Caller:
    listings: tuple[_Shown, ...] = ()
    refreshed: Mapping[str, _Shown] = field(default_factory=lambda: MappingProxyType({}))

    def find(self, name: str) -> _Shown | None:
        """A refused tool sits in ``refreshed`` with no definition, which hides the one in the listing."""
        listed: Final = (shown for shown in self.listings if name in shown.definitions.by_name)
        shown: Final = self.refreshed.get(name) or next(listed, None)
        return shown if shown is not None and name in shown.definitions.by_name else None

    def entries(self) -> tuple[_Shown, ...]:
        return (*self.listings, *self.refreshed.values())

    def overhead(self) -> int:
        return _CALLER_BYTES + _ENTRY_BYTES * len(self.entries())

    def fits(self, max_bytes: int) -> bool:
        stored: Final = {shown.definitions.key: shown.definitions.size for shown in self.entries()}
        return self.overhead() + sum(stored.values()) <= max_bytes


class ListedToolsCache:
    """Remembers tool definitions per server and caller, within fixed bounds.

    Callers shown the same tools share one stored copy. At most ``callers_per_server`` callers are kept for each
    server, plus the shared ``None`` caller, and everything kept counts toward ``max_bytes``. The callers unused for
    longest go first. A definition that is due for a refresh is still returned, so a failed refresh loses nothing.
    """

    def __init__(
        self,
        clock: Callable[[], float],
        *,
        max_bytes: int = _MAX_BYTES,
        callers_per_server: int = _CALLERS_PER_SERVER,
    ) -> None:
        self._clock: Final = clock
        self._max_bytes: Final = max_bytes
        self._callers_per_server: Final = callers_per_server
        self._callers: Final[OrderedDict[tuple[str, str | None], _Caller]] = OrderedDict()  # mutable-ok: bounded cache
        self._by_server: Final[dict[str, OrderedDict[str | None, None]]] = {}  # mutable-ok: same callers, by server
        self._users: Final[dict[bytes, int]] = {}  # mutable-ok: how many entries share each stored copy
        self._stored: Final[dict[bytes, _Definitions]] = {}  # mutable-ok: the stored copies
        self._generations: Final[dict[str, int]] = {}  # mutable-ok: one counter per server
        self._paused_until: Final[dict[str, float]] = {}  # mutable-ok: one time per server
        self._bytes = 0

    def generation(self, server_id: str) -> int:
        """Changes when definitions are dropped on purpose. A listing saved with an older generation is ignored."""
        return self._generations.get(server_id, 0)

    def drop_server(self, server_id: str) -> None:
        for caller in tuple(self._by_server.get(server_id, ())):
            self._forget(server_id, caller)
        self._paused_until.pop(server_id, None)
        self._generations[server_id] = self.generation(server_id) + 1

    def save_listing(
        self,
        server_id: str,
        caller: str | None,
        tools: Sequence[MCPTool],
        *,
        next_page: bool = False,
        generation: int | None = None,
    ) -> None:
        """Replace what ``caller`` was shown, or add a later page of the same listing to it."""
        if generation is not None and generation != self.generation(server_id):
            return
        page: Final = self._shown(tools)
        names: Final = page.definitions.by_name.keys()
        earlier: Final = self._callers.get((server_id, caller), _Caller()) if next_page else _Caller()
        self._put(
            server_id,
            caller,
            _Caller(
                (page, *(shown for shown in earlier.listings if not shown.definitions.by_name.keys() <= names)),
                MappingProxyType({name: shown for name, shown in earlier.refreshed.items() if name not in names}),
            ),
        )

    def get(self, server_id: str, caller: str | None, name: str) -> MCPTool | None:
        shown: Final = self._find(server_id, caller, name)
        if shown is None:
            return None
        self._callers.move_to_end((server_id, caller))
        self._by_server[server_id].move_to_end(caller)
        return MCPTool.model_validate(_STORED_TOOL.validate_python(json.loads(shown.definitions.by_name[name])))

    def was_refused(self, server_id: str, caller: str | None, name: str) -> bool:
        """Whether a refresh refused this tool and the caller has not been shown it again since."""
        known: Final = self._callers.get((server_id, caller), _Caller())
        return name in known.refreshed and known.find(name) is None

    def refresh_due(self, server_id: str, caller: str | None, name: str) -> bool:
        shown: Final = self._find(server_id, caller, name)
        return shown is not None and shown.refresh_at <= self._clock() and not self.paused(server_id)

    def paused(self, server_id: str) -> bool:
        now: Final = self._clock()
        return self._paused_until.get(server_id, now) > now

    def refresh_started(self, server_id: str, caller: str | None, name: str) -> None:
        """Claim the refresh, so the caller's other calls use the saved copy instead of fetching it too."""
        shown: Final = self._find(server_id, caller, name)
        if shown is not None:
            self._set_tool(server_id, caller, name, replace(shown, refresh_at=self._clock() + _FRESH_SECONDS))

    def refresh_finished(self, server_id: str, caller: str | None, tool: MCPTool) -> None:
        """Save the refreshed tool, unless the claim is gone because the caller listed again or was forgotten."""
        if self._claim(server_id, caller, tool.name) is not None:
            self._set_tool(server_id, caller, tool.name, self._shown((tool,)))

    def refresh_refused(self, server_id: str, caller: str | None, name: str) -> None:
        """Forget this tool only. Listings already under way are ignored, since they may still carry it."""
        if (server_id, caller) in self._callers:
            self._set_tool(server_id, caller, name, self._shown(()))
        self._generations[server_id] = self.generation(server_id) + 1

    def refresh_failed(self, server_id: str, caller: str | None, name: str, *, pause: bool) -> None:
        """Make the tool due again. ``pause`` holds off every refresh of the server for a minute first."""
        if pause:
            self._paused_until[server_id] = self._clock() + _PAUSE_AFTER_FAILURE_SECONDS
        claim: Final = self._claim(server_id, caller, name)
        if claim is not None:
            self._set_tool(server_id, caller, name, replace(claim, refresh_at=self._clock()))

    def _find(self, server_id: str, caller: str | None, name: str) -> _Shown | None:
        known: Final = self._callers.get((server_id, caller))
        return None if known is None else known.find(name)

    def _claim(self, server_id: str, caller: str | None, name: str) -> _Shown | None:
        """A refresh keeps its tool apart from the listing, and a new listing of that tool removes it."""
        known: Final = self._callers.get((server_id, caller), _Caller())
        return known.find(name) if name in known.refreshed else None

    def _set_tool(self, server_id: str, caller: str | None, name: str, shown: _Shown) -> None:
        known: Final = self._callers.get((server_id, caller), _Caller())
        self._put(server_id, caller, replace(known, refreshed=MappingProxyType({**known.refreshed, name: shown})))

    def _shown(self, tools: Sequence[MCPTool]) -> _Shown:
        by_name: Final = MappingProxyType({tool.name: _encoded(tool) for tool in tools})
        key: Final = hashlib.sha256(b"\n".join(by_name.values())).digest()
        size: Final = sum(len(encoded) + _ENTRY_BYTES for encoded in by_name.values())
        return _Shown(self._stored.get(key) or _Definitions(key, by_name, size), self._clock() + _FRESH_SECONDS)

    def _put(self, server_id: str, caller: str | None, known: _Caller) -> None:
        before: Final = self._remove(server_id, caller)
        if known.fits(self._max_bytes):
            callers: Final = self._by_server.setdefault(server_id, OrderedDict())
            self._callers[(server_id, caller)] = known
            callers[caller] = None
            self._count(known, 1)
            if len(callers) - (None in callers) > self._callers_per_server:
                self._forget(server_id, next(oldest for oldest in callers if oldest is not None))
        if before is not None:
            self._count(before, -1)
        while self._bytes > self._max_bytes:
            self._forget(*next(iter(self._callers)))

    def _forget(self, server_id: str, caller: str | None) -> None:
        known: Final = self._remove(server_id, caller)
        if known is not None:
            self._count(known, -1)

    def _remove(self, server_id: str, caller: str | None) -> _Caller | None:
        """Take the caller out. Its stored copies stay until ``_count`` lets go of them, so a new listing can share them."""
        known: Final = self._callers.pop((server_id, caller), None)
        callers: Final = self._by_server.get(server_id)
        if callers is not None:
            callers.pop(caller, None)
            if not callers:
                del self._by_server[server_id]
        return known

    def _count(self, known: _Caller, change: int) -> None:
        self._bytes += change * known.overhead()
        for definitions in (shown.definitions for shown in known.entries()):
            users = self._users.get(definitions.key, 0) + change
            if users == 0:
                del self._users[definitions.key], self._stored[definitions.key]
                self._bytes -= definitions.size
                continue
            if definitions.key not in self._stored:
                self._stored[definitions.key] = definitions
                self._bytes += definitions.size
            self._users[definitions.key] = users


def _encoded(tool: MCPTool) -> bytes:
    shown: Final = {"name": tool.name, "description": tool.description, "inputSchema": tool.input_schema}
    return json.dumps(shown, default=str, skipkeys=True, separators=(",", ":")).encode()
