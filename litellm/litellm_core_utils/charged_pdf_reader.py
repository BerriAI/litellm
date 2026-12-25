import inspect
import logging
import pkgutil
import sys
from collections.abc import Callable, Iterable, Mapping, Sized
from io import BytesIO
from types import MappingProxyType
from typing import IO, Final, Protocol, runtime_checkable

import pypdf
from pypdf import (
    PdfReader,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
)
from pypdf.errors import (
    LimitReachedError,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
    PdfReadError,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
)
from pypdf.generic import (
    read_object,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
)

_PDF_WHITESPACE: Final = b"\x00\t\n\x0c\r "
_PDF_SPACES: Final = bytes.maketrans(_PDF_WHITESPACE, b" " * len(_PDF_WHITESPACE))
_NO_ENTRIES: Final[Mapping[str, object]] = MappingProxyType({})
_XREF_STREAM_BYTES_PER_WORK: Final = 64
_PAGE_TREE_KID_WORK: Final = 2
_XREF_LIMITS: Final = ("xref_stream_maximum_entries", "xref_rebuild_maximum_entries")
_CAPS_XREF_ENTRIES: Final = all(map(inspect.signature(PdfReader.__init__).parameters.__contains__, _XREF_LIMITS))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # pypdf is an optional extra the type-check env lacks
_PYPDF_LOGGERS: Final = (
    pypdf.__name__,
    *(module.name for module in pkgutil.walk_packages(pypdf.__path__, f"{pypdf.__name__}.")),
)


def filter_pypdf_logs(log_filter: logging.Filter) -> None:
    """Runs `log_filter` on every record pypdf logs, ahead of the handlers it may drop the record before."""
    for name in _PYPDF_LOGGERS:
        logging.getLogger(name).addFilter(log_filter)


@runtime_checkable
class _Reference(Protocol):
    @property
    def idnum(self) -> int: ...

    @property
    def generation(self) -> int: ...


class _PageTreeItem(Protocol):
    @property
    def node(self) -> object: ...

    @property
    def inherit(self) -> Mapping[str, object]: ...


class _Unresolved:
    """What an object stream's objects are read against while they are checked, so no reference in them is followed."""

    strict: Final = False

    def get_object(self, reference: object) -> object:
        raise LookupError(f"{reference} is not followed while an object stream is checked")


_UNRESOLVED: Final = _Unresolved()


def _dictionary(node: object) -> Mapping[str, object]:
    return node if isinstance(node, Mapping) else _NO_ENTRIES  # pyright: ignore[reportUnknownVariableType]  # isinstance cannot narrow a Mapping's key and value types


def _reads_within(slot: bytes) -> bool:
    try:
        _ = read_object(BytesIO(slot.lstrip(_PDF_WHITESPACE)), _UNRESOLVED)  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
    except Exception:  # noqa: BLE001  # pypdf raises errors of any type on bytes that hold no whole object
        return False
    return True


def _object_stream_overruns(stream: object, data: bytes) -> bool:
    """Whether pypdf would read an object of object stream `stream`, decoded to `data`, past where the next one
    starts."""
    entries: Final = _dictionary(stream)
    count: Final = entries.get("/N")
    first: Final = entries.get("/First")
    if entries.get("/Type") != "/ObjStm" or not isinstance(count, int) or not isinstance(first, int):
        return False
    if count < 0 or not 0 <= first <= len(data):
        return False
    read: Final = 2 * min(count, len(data) // 3)
    numbers: Final = tuple(filter(None, data[:first].translate(_PDF_SPACES).split(b" ")))[:read]
    if len(numbers) < read or not all(map(bytes.isdigit, numbers)):
        return True
    starts: Final = tuple(start for start in (first + int(offset) for offset in numbers[1::2]) if start <= len(data))
    return not all(map(_reads_within, (data[start:end] for start, end in zip(starts, (*starts[1:], len(data))))))


class ChargedPdfReader(PdfReader):  # pyright: ignore[reportUntypedBaseClass]  # pypdf is an optional extra the type-check env lacks
    """A PdfReader that reads the file `open_file` opens, handing it the count of cross-reference entries pypdf holds.
    Where `xref_entries` is given, it hands `charge` each object stream's decoded length before every read from it pypdf
    has not cached, since pypdf re-reads the stream's whole index for each such read, objects the stream does not hold
    included, hands `charge_parsing` a stream's decoded bytes before the first, when it and pypdf parse every object in
    it, refuses a stream whose objects run into each other, and caps the entries pypdf parses, every cross-reference
    stream is decoded through `decode` before pypdf does and charged a unit per 64 bytes, as zlib decodes it, a rebuild
    past the cap charges past any work limit, as does one still going once the work is spent, and each object stream a
    rebuild finds is decoded and charged first, as is the copy pypdf decodes. A pypdf too old to take the cap charges
    past any work limit. Each page the page tree reaches charges a unit per entry pypdf copies into it, before the copy,
    since a page the tree reaches many times is copied each time, and each node of pages the tree reaches charges two
    units per kid it lists, before pypdf walks them."""

    xref: Mapping[int, Mapping[int, int]]
    xref_objStm: Mapping[int, tuple[int, int]]
    resolved_objects: Mapping[tuple[int, int], object]

    def __init__(
        self,
        open_file: Callable[[Callable[[], int]], IO[bytes]],
        decode: Callable[[object], bytes],
        charge: Callable[[Iterable[int]], None],
        charge_parsing: Callable[[bytes], None],
        xref_entries: int | None = None,
    ) -> None:
        self._decode: Final = decode
        self._charge: Final = charge
        self._charge_parsing: Final = charge_parsing
        self._sound_streams: frozenset[int] = frozenset()
        self._charges: Final = xref_entries is not None
        self._rebuilding: bool = False
        self._read_object: Final[Callable[[int | _Reference], object]] = super().get_object  # pyright: ignore[reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks
        self._read_header: Final[Callable[[IO[bytes]], tuple[int, int]]] = super().read_object_header  # pyright: ignore[reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks
        self._read_found: Final[Callable[[IO[bytes], object], object]] = read_object
        if self._charges and not _CAPS_XREF_ENTRIES:
            charge((sys.maxsize,))
            raise PdfReadError("This pypdf cannot cap the cross-reference entries it reads")
        limits: Final = MappingProxyType(dict.fromkeys(_XREF_LIMITS if self._charges else (), xref_entries))
        super().__init__(open_file(self._xref_entry_count), **limits)  # pyright: ignore[reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks

    def get_object(self, indirect_reference: int | _Reference) -> object:
        if not self._charges:
            return self._read_object(indirect_reference)
        idnum, generation = (
            (indirect_reference, 0)
            if isinstance(indirect_reference, int)
            else (indirect_reference.idnum, indirect_reference.generation)
        )
        if generation == 0 and idnum in self.xref_objStm and (0, idnum) not in self.resolved_objects:
            self._check_object_stream(self.xref_objStm[idnum][0])
        return self._read_object(indirect_reference)

    def _check_object_stream(self, number: int) -> None:
        stream: Final = self._read_object(number)
        data: Final = self._decode(stream)
        self._charge((len(data),))
        if number in self._sound_streams:
            return
        self._charge_parsing(data)
        if _object_stream_overruns(stream, data):
            self._charge((sys.maxsize,))
            raise PdfReadError(f"An object in object stream {number} runs past the start of the next one")
        self._sound_streams = self._sound_streams | {number}

    def _enter_page_tree_node(self, item: _PageTreeItem) -> object:
        kids: Final = _dictionary(item.node).get("/Kids")
        entries: Final = self.get_object(kids) if isinstance(kids, _Reference) else kids
        self._charge((_PAGE_TREE_KID_WORK * len(entries) if isinstance(entries, Sized) else 0,))
        return super()._enter_page_tree_node(item)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks

    def _flatten_leaf_page(self, *, item: _PageTreeItem, list_only: bool, remaining_page_entries: object) -> object:
        self._charge((len(_dictionary(item.node)) + len(item.inherit),))
        return super()._flatten_leaf_page(item=item, list_only=list_only, remaining_page_entries=remaining_page_entries)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks

    def _xref_entry_count(self) -> int:
        return sum(map(len, self.xref.values()))

    def cache_indirect_object(self, generation: int, idnum: int, obj: object) -> object:
        if self._charges and _dictionary(obj).get("/Type") == "/XRef":
            self._charge((len(self._decode(obj)) // _XREF_STREAM_BYTES_PER_WORK + 1,))
        return super().cache_indirect_object(generation, idnum, obj)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks

    def read_object_header(self, stream: IO[bytes]) -> tuple[int, int]:
        if self._rebuilding:
            self._stop_once_spent()
        header: Final = self._read_header(stream)
        if self._rebuilding:
            self._check_found_object(stream)
        return header

    def _stop_once_spent(self) -> None:
        try:
            self._charge((0,))
        except Exception as e:
            raise LimitReachedError("The work limit is spent, so the rebuild stops") from e

    def _rebuild_xref_table(self, stream: IO[bytes]) -> None:
        self._rebuilding = self._charges
        try:
            super()._rebuild_xref_table(stream)  # pyright: ignore[reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks
        except LimitReachedError:
            self._charge((sys.maxsize,))
            raise
        finally:
            self._rebuilding = False

    def _check_found_object(self, stream: IO[bytes]) -> None:
        """Decodes and charges an object stream the rebuild is about to read and a copy of it, as pypdf decodes its own."""
        found: Final = self._found_at(stream)
        if _dictionary(found).get("/Type") == "/ObjStm":
            self._charge((len(self._decode(found)) + len(self._decode(self._found_at(stream))),))

    def _found_at(self, stream: IO[bytes]) -> object:
        start: Final = stream.tell()
        try:
            return self._read_found(stream, self)
        finally:
            _ = stream.seek(start)
