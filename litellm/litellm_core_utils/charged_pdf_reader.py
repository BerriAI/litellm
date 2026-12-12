import sys
from collections.abc import Callable, Iterable, Mapping
from io import BytesIO
from types import MappingProxyType
from typing import IO, Final, Protocol

from pypdf import (
    PdfReader,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
)
from pypdf.errors import (
    PdfReadError,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
)
from pypdf.generic import (
    read_object,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
)

_PDF_WHITESPACE: Final = b"\x00\t\n\x0c\r "
_PDF_SPACES: Final = bytes.maketrans(_PDF_WHITESPACE, b" " * len(_PDF_WHITESPACE))
_NO_ENTRIES: Final[Mapping[str, object]] = MappingProxyType({})


class _Reference(Protocol):
    @property
    def idnum(self) -> int: ...

    @property
    def generation(self) -> int: ...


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
    """A PdfReader that hands `charge` each object stream's decoded length before every read from it pypdf has not
    cached, since pypdf re-reads the stream's whole index for each such read, objects the stream does not hold
    included, and that refuses a stream whose objects run into each other. `xref_entries` caps the cross-reference
    entries pypdf reads, where given."""

    xref_objStm: Mapping[int, tuple[int, int]]
    resolved_objects: Mapping[tuple[int, int], object]

    def __init__(
        self,
        stream: IO[bytes],
        decode: Callable[[object], bytes],
        charge: Callable[[Iterable[int]], None],
        xref_entries: int | None = None,
    ) -> None:
        self._decode: Final = decode
        self._charge: Final = charge
        self._sound_streams: frozenset[int] = frozenset()
        self._read_object: Final[Callable[[int | _Reference], object]] = super().get_object  # pyright: ignore[reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks
        limits: Final = MappingProxyType(
            {}
            if xref_entries is None
            else {"xref_stream_maximum_entries": xref_entries, "xref_rebuild_maximum_entries": xref_entries}
        )
        super().__init__(stream, **limits)  # pyright: ignore[reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks

    def get_object(self, indirect_reference: int | _Reference) -> object:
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
        if _object_stream_overruns(stream, data):
            self._charge((sys.maxsize,))
            raise PdfReadError(f"An object in object stream {number} runs past the start of the next one")
        self._sound_streams = self._sound_streams | {number}
