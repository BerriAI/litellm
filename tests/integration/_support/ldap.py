import asyncio
import threading
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Final, TypeAlias, TypeVar

from ldap3.core.exceptions import LDAPInvalidDnError
from ldap3.core.results import (
    RESULT_INVALID_CREDENTIALS,
    RESULT_INVALID_DN_SYNTAX,
    RESULT_NO_SUCH_OBJECT,
    RESULT_OPERATIONS_ERROR,
    RESULT_SUCCESS,
    RESULT_UNWILLING_TO_PERFORM,
)
from ldap3.operation.bind import bind_request_to_dict, bind_response_operation
from ldap3.operation.search import search_request_to_dict
from ldap3.protocol.convert import build_controls_list
from ldap3.protocol.rfc2696 import RealSearchControlValue, paged_search_control
from ldap3.protocol.rfc4511 import (
    LDAPDN,
    And,
    AttributeDescription,
    AttributeValue,
    Filter,
    LDAPMessage,
    LDAPString,
    MessageID,
    Not,
    Or,
    PartialAttribute,
    PartialAttributeList,
    ProtocolOp,
    ResultCode,
    SearchRequest,
    SearchResultDone,
    SearchResultEntry,
    Vals,
)
from ldap3.utils.asn1 import decoder, encode
from ldap3.utils.dn import parse_dn
from pyasn1.type.namedtype import NamedType, NamedTypes

from tests.integration._support.async_server import LoopbackServer
from tests.integration._support.ports import allocate_port
from tests.integration._support.tls import server_context, write_self_signed_cert

PAGED_RESULTS: Final = "1.2.840.113556.1.4.319"
SCOPES: Final = MappingProxyType({0: "base", 1: "one", 2: "subtree"})
FILTER_DEPTH: Final = 8
NO_DELAYS: Final[Mapping[str, float]] = MappingProxyType({})
NO_ALIASES: Final[Mapping[str, str]] = MappingProxyType({})

NormalizedDN: TypeAlias = tuple[tuple[str, str], ...]
Key = TypeVar("Key")


def _replaced(types: NamedTypes, name: str, replacement: object) -> NamedTypes:
    return NamedTypes(*(NamedType(name, replacement) if named.name == name else named for named in types.namedTypes))


# ldap3's Filter holds And()/Or() instances built before their componentType was set, so it cannot decode a nested
# filter; this rebuilds the recursion to a fixed depth from the same types.
def _filter_spec(depth: int) -> Filter:
    if depth == 0:
        return Filter()
    inner: Final = _filter_spec(depth - 1)
    combined: Final = _replaced(
        _replaced(Filter.componentType, "and", And(componentType=inner)), "or", Or(componentType=inner)
    )
    negated: Final = Not(componentType=NamedTypes(NamedType("innerNotFilter", inner)))
    return Filter(componentType=_replaced(combined, "notFilter", negated))


def _request_spec() -> LDAPMessage:
    search: Final = SearchRequest(
        componentType=_replaced(SearchRequest.componentType, "filter", _filter_spec(FILTER_DEPTH))
    )
    operation: Final = ProtocolOp(componentType=_replaced(ProtocolOp.componentType, "searchRequest", search))
    return LDAPMessage(componentType=_replaced(LDAPMessage.componentType, "protocolOp", operation))


REQUEST_SPEC: Final = _request_spec()


@dataclass(frozen=True, slots=True)
class DirectoryEntry:
    dn: str
    attributes: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class LDAPRequest:
    operation: str
    base: str
    scope: str
    filter: str
    attributes: tuple[str, ...]

    def mentions(self, text: str) -> bool:
        return text.casefold() in self.base.casefold() or text.casefold() in self.filter.casefold()


def _folded(value: str) -> str:
    return "".join(char.lower() for char in unicodedata.normalize("NFKC", value))


def normalized_dn(dn: str) -> NormalizedDN:
    if not dn.strip():
        return ()
    return tuple((kind.strip().lower(), _folded(value.strip())) for kind, value, _ in parse_dn(dn))


def _grouped(pairs: Iterable[tuple[Key, int]]) -> Mapping[Key, frozenset[int]]:
    grouped: Final[dict[Key, set[int]]] = {}
    for key, position in pairs:
        grouped.setdefault(key, set()).add(position)
    return MappingProxyType({key: frozenset(positions) for key, positions in grouped.items()})


@dataclass(frozen=True, slots=True)
class _Index:
    entries: tuple[DirectoryEntry, ...]
    by_dn: Mapping[NormalizedDN, int]
    subtree: Mapping[NormalizedDN, frozenset[int]]
    equality: Mapping[tuple[str, str], frozenset[int]]
    present: Mapping[str, frozenset[int]]
    everything: frozenset[int]


def _ancestors(names: tuple[NormalizedDN, ...]) -> Iterable[tuple[NormalizedDN, int]]:
    for position, name in enumerate(names):
        yield from ((name[depth:], position) for depth in range(len(name) + 1))


def _assertions(entries: tuple[DirectoryEntry, ...]) -> Iterable[tuple[tuple[str, str], int]]:
    for position, entry in enumerate(entries):
        for name, values in entry.attributes.items():
            yield from (((name.lower(), _folded(value)), position) for value in values)


def _presence(entries: tuple[DirectoryEntry, ...]) -> Iterable[tuple[str, int]]:
    for position, entry in enumerate(entries):
        yield from ((name.lower(), position) for name, values in entry.attributes.items() if values)


def _index(entries: tuple[DirectoryEntry, ...]) -> _Index:
    names: Final = tuple(normalized_dn(entry.dn) for entry in entries)
    return _Index(
        entries=entries,
        by_dn=MappingProxyType({name: position for position, name in enumerate(names)}),
        subtree=_grouped(_ancestors(names)),
        equality=_grouped(_assertions(entries)),
        present=_grouped(_presence(entries)),
        everything=frozenset(range(len(entries))),
    )


def _matching(
    index: _Index, condition: object, aliases: Mapping[str, str], hidden: Mapping[str, frozenset[int]]
) -> frozenset[int] | None:
    match condition.getName():
        case "and" | "or" as kind:
            parts: Final = tuple(_matching(index, part, aliases, hidden) for part in condition[kind])
            known: Final = tuple(part for part in parts if part is not None)
            if len(known) != len(parts):
                return None
            if kind == "and":
                return reduce(frozenset.intersection, known, index.everything)
            return frozenset().union(*known)
        case "notFilter":
            inner: Final = _matching(index, condition["notFilter"]["innerNotFilter"], aliases, hidden)
            return None if inner is None else index.everything - inner
        case "equalityMatch":
            assertion: Final = condition["equalityMatch"]
            named: Final = str(assertion["attributeDesc"]).lower()
            key: Final = (aliases.get(named, named), _folded(bytes(assertion["assertionValue"]).decode()))
            return index.equality.get(key, frozenset()) - hidden.get(key[0], frozenset())
        case "present":
            present: Final = str(condition["present"]).lower()
            return index.present.get(present, frozenset()) - hidden.get(present, frozenset())
        case _:
            return None


def _scoped(index: _Index, base: NormalizedDN, scope: int) -> frozenset[int] | int:
    if base not in index.by_dn:
        return RESULT_NO_SUCH_OBJECT
    match scope:
        case 0:
            return frozenset((index.by_dn[base],))
        case 2:
            return index.subtree[base]
        case _:
            return RESULT_UNWILLING_TO_PERFORM


def _range_of(name: str, values: tuple[str, ...], low: int, high: int | None, size: int) -> tuple[str, tuple[str, ...]]:
    end: Final = min(len(values), low + size, len(values) if high is None else high + 1)
    return f"{name};range={low}-{'*' if end >= len(values) else end - 1}", values[low:end]


def _first_range(name: str, values: tuple[str, ...], size: int) -> tuple[str, tuple[str, ...]]:
    return (name, values) if len(values) <= size else _range_of(name, values, 0, None, size)


def _requested_range(entry: DirectoryEntry, selector: str, size: int) -> tuple[str, tuple[str, ...]] | None:
    requested, _, options = selector.partition(";")
    low, _, high = options[len("range=") :].partition("-")
    stored: Final = next((item for item in entry.attributes.items() if item[0].lower() == requested.lower()), None)
    if stored is None:
        return None
    return _range_of(stored[0], stored[1], int(low), None if high == "*" else int(high), size)


def _selected(entry: DirectoryEntry, requested: tuple[str, ...], size: int) -> tuple[tuple[str, tuple[str, ...]], ...]:
    wanted: Final = frozenset(selector.lower() for selector in requested)
    plain: Final = tuple(
        _first_range(name, values, size)
        for name, values in entry.attributes.items()
        if values and (not wanted or "*" in wanted or name.lower() in wanted)
    )
    ranged: Final = tuple(
        _requested_range(entry, selector, size)
        for selector in dict.fromkeys(requested)
        if ";range=" in selector.lower()
    )
    return plain + tuple(found for found in ranged if found is not None)


def _encoded(message_id: int, operation: str, payload: object, controls: object = None) -> bytes:
    message: Final = LDAPMessage()
    message["messageID"] = MessageID(message_id)
    message["protocolOp"] = ProtocolOp().setComponentByName(operation, payload)
    if controls is not None:
        message["controls"] = controls
    return bytes(encode(message))


def _partial_attribute(name: str, values: tuple[str, ...]) -> PartialAttribute:
    attribute: Final = PartialAttribute()
    attribute["type"] = AttributeDescription(name)
    encoded_values: Final = Vals()
    encoded_values.extend(AttributeValue(value.encode()) for value in values)
    attribute["vals"] = encoded_values
    return attribute


def _entry_message(message_id: int, dn: str, attributes: tuple[tuple[str, tuple[str, ...]], ...]) -> bytes:
    listed: Final = PartialAttributeList()
    for position, (name, values) in enumerate(attributes):
        listed.setComponentByPosition(position, _partial_attribute(name, values))
    entry: Final = SearchResultEntry()
    entry["object"] = LDAPDN(dn)
    entry["attributes"] = listed
    return _encoded(message_id, "searchResEntry", entry)


def _done(message_id: int, code: int, controls: object = None) -> bytes:
    done: Final = SearchResultDone()
    done["resultCode"] = ResultCode(code)
    done["matchedDN"] = LDAPDN("")
    done["diagnosticMessage"] = LDAPString("")
    return _encoded(message_id, "searchResDone", done, controls)


def _paging(controls: tuple[object, ...]) -> tuple[int, int] | None:
    paged: Final = next((control for control in controls if str(control["controlType"]) == PAGED_RESULTS), None)
    if paged is None:
        return None
    value, _ = decoder.decode(bytes(paged["controlValue"]), asn1Spec=RealSearchControlValue())
    cookie: Final = bytes(value["cookie"])
    return max(1, int(value["size"])), int(cookie) if cookie else 0


async def _read_message(reader: asyncio.StreamReader) -> bytes | None:
    try:
        header: Final = await reader.readexactly(2)
        width: Final = header[1] & 0x7F if header[1] & 0x80 else 0
        length_octets: Final = await reader.readexactly(width) if width else b""
        length: Final = int.from_bytes(length_octets, "big") if width else header[1]
        return header + length_octets + await reader.readexactly(length)
    except (asyncio.IncompleteReadError, ConnectionError):
        return None


class LDAPPeer:
    """An LDAPS server over an in-memory directory that answers like Active Directory: simple paged results,
    and incremental retrieval (`member;range=low-high`) for any attribute with more values than `range_size`.
    `slow_bases` delays every answer to a search of that base by the given seconds, on top of `latency_seconds`.
    DNs and values compare like OpenLDAP's caseIgnoreMatch, one character lowercased at a time, so ß stays apart
    from ss. An attribute named by one of its `attribute_aliases` is matched and returned under its primary name.
    `unsearchable` maps an attribute to a subtree whose entries no filter on that attribute matches, as for a bind
    that may read the attribute there but not search on it."""

    def __init__(
        self,
        directory: Path,
        entries: Iterable[DirectoryEntry],
        *,
        bind_dn: str,
        bind_password: str,
        range_size: int = 1500,
        latency_seconds: float = 0.0,
        failing_range_reads: Iterable[str] = (),
        gate_base: str | None = None,
        slow_bases: Mapping[str, float] = NO_DELAYS,
        attribute_aliases: Mapping[str, str] = NO_ALIASES,
        unsearchable: Mapping[str, str] = NO_ALIASES,
    ) -> None:
        self.ca_cert_path, key_path = write_self_signed_cert(directory, ("localhost", "127.0.0.1"))
        self.port: Final = allocate_port()
        self.url: Final = f"ldaps://127.0.0.1:{self.port}"
        self._index: Final = _index((DirectoryEntry("", MappingProxyType({"objectClass": ("top",)})), *entries))
        self._bind: Final = (normalized_dn(bind_dn), bind_password)
        self._range_size: Final = range_size
        self._latency_seconds: Final = latency_seconds
        self._failing_range_reads: Final = frozenset(normalized_dn(dn) for dn in failing_range_reads)
        self._gate_base: Final = None if gate_base is None else normalized_dn(gate_base)
        self._slow_bases: Final = MappingProxyType({normalized_dn(dn): delay for dn, delay in slow_bases.items()})
        self._aliases: Final = MappingProxyType({alias.lower(): name for alias, name in attribute_aliases.items()})
        self._hidden: Final = MappingProxyType(
            {name.lower(): self._index.subtree[normalized_dn(dn)] for name, dn in unsearchable.items()}
        )
        self._gate_reached: Final = threading.Event()
        self._gate_open: Final = asyncio.Event()
        self._gated = False
        self._log_guard: Final = threading.Lock()
        self._log: Final[list[LDAPRequest]] = []
        self._server: Final = LoopbackServer(self.port, self._serve, server_context(self.ca_cert_path, key_path))

    def __enter__(self) -> "LDAPPeer":
        self._server.start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._server.stop()

    def requests(self) -> tuple[LDAPRequest, ...]:
        with self._log_guard:
            return tuple(self._log)

    def wait_for_gate(self, seconds: float) -> None:
        assert self._gate_reached.wait(seconds), f"No search of the gated base arrived within {seconds}s"

    def open_gate(self) -> None:
        self._server.loop.call_soon_threadsafe(self._gate_open.set)

    def _record(self, request: LDAPRequest) -> None:
        with self._log_guard:
            self._log.append(request)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await self._converse(reader, writer)
        except asyncio.CancelledError:
            writer.transport.abort()
            raise

    async def _converse(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while (data := await _read_message(reader)) is not None and (answer := await self._respond(data)) is not None:
            await asyncio.sleep(self._latency_seconds)
            writer.write(answer)
            await writer.drain()

    async def _respond(self, data: bytes) -> bytes | None:
        message, _ = decoder.decode(data, asn1Spec=REQUEST_SPEC)
        message_id: Final = int(message["messageID"])
        operation: Final = message["protocolOp"].getName()
        component: Final = message["protocolOp"].getComponent()
        controls: Final = tuple(message["controls"]) if message["controls"].isValue else ()
        match operation:
            case "bindRequest":
                return self._answer_bind(message_id, component)
            case "searchRequest":
                return await self._answer_search(message_id, component, controls)
            case _:
                self._record(LDAPRequest(operation, "", "", "", ()))
                return None

    def _answer_bind(self, message_id: int, component: object) -> bytes:
        request: Final = bind_request_to_dict(component)
        self._record(LDAPRequest("bind", request["name"], "", "", ()))
        accepted: Final = (normalized_dn(request["name"]), request["authentication"]["simple"]) == self._bind
        response: Final = bind_response_operation(RESULT_SUCCESS if accepted else RESULT_INVALID_CREDENTIALS)
        return _encoded(message_id, "bindResponse", response)

    async def _answer_search(self, message_id: int, component: object, controls: tuple[object, ...]) -> bytes:
        request: Final = search_request_to_dict(component)
        attributes: Final = tuple(request["attributes"])
        self._record(
            LDAPRequest("search", request["base"], SCOPES.get(request["scope"], ""), request["filter"], attributes)
        )
        try:
            base: Final = normalized_dn(request["base"])
        except LDAPInvalidDnError:
            return _done(message_id, RESULT_INVALID_DN_SYNTAX)
        if self._gate_base == base and not self._gated:
            self._gated = True
            self._gate_reached.set()
            await self._gate_open.wait()
        await asyncio.sleep(self._slow_bases.get(base, 0.0))
        if base in self._failing_range_reads and any(";range=" in selector.lower() for selector in attributes):
            return _done(message_id, RESULT_OPERATIONS_ERROR)
        scoped: Final = _scoped(self._index, base, request["scope"])
        if isinstance(scoped, int):
            return _done(message_id, scoped)
        matched: Final = _matching(self._index, component["filter"], self._aliases, self._hidden)
        if matched is None:
            return _done(message_id, RESULT_UNWILLING_TO_PERFORM)
        positions: Final = sorted(scoped & matched)
        paging: Final = _paging(controls)
        first: Final = 0 if paging is None else paging[1]
        last: Final = len(positions) if paging is None else min(len(positions), first + paging[0])
        returned: Final = tuple(self._aliases.get(selector.lower(), selector) for selector in attributes)
        entries: Final = b"".join(
            _entry_message(
                message_id,
                self._index.entries[position].dn,
                _selected(self._index.entries[position], returned, self._range_size),
            )
            for position in positions[first:last]
        )
        cookie: Final = str(last).encode() if last < len(positions) else b""
        page_control: Final = (
            None if paging is None else build_controls_list((paged_search_control(False, len(positions), cookie),))
        )
        return entries + _done(message_id, RESULT_SUCCESS, page_control)
