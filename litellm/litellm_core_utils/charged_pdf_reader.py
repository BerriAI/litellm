from collections.abc import Callable, Mapping
from typing import IO, Final, Protocol

from pypdf import (
    PdfReader,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
)


class _Reference(Protocol):
    @property
    def idnum(self) -> int: ...

    @property
    def generation(self) -> int: ...


class ChargedPdfReader(PdfReader):  # pyright: ignore[reportUntypedBaseClass]  # pypdf is an optional extra the type-check env lacks
    """A PdfReader that hands `charge` each object stream before every read from it pypdf has not cached, since pypdf
    re-reads the stream's whole index for each such read, objects the stream does not hold included."""

    xref_objStm: Mapping[int, tuple[int, int]]
    resolved_objects: Mapping[tuple[int, int], object]

    def __init__(self, stream: IO[bytes], charge: Callable[[object], None]) -> None:
        self._charge: Final = charge
        self._read_object: Final[Callable[[int | _Reference], object]] = super().get_object  # pyright: ignore[reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks
        super().__init__(stream)  # pyright: ignore[reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks

    def get_object(self, indirect_reference: int | _Reference) -> object:
        idnum, generation = (
            (indirect_reference, 0)
            if isinstance(indirect_reference, int)
            else (indirect_reference.idnum, indirect_reference.generation)
        )
        if generation == 0 and idnum in self.xref_objStm and (0, idnum) not in self.resolved_objects:
            self._charge(self._read_object(self.xref_objStm[idnum][0]))
        return self._read_object(indirect_reference)
