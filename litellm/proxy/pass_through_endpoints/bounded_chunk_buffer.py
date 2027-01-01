from collections import deque
from collections.abc import Iterator, Sequence
from typing import Final, overload

_FRAME_SEPARATORS: Final = (b"\r\n\r\n", b"\n\n")


def _end_of_first_frame(data: bytes) -> int:
    """Index just past the first complete frame in ``data``; 0 when it holds none."""
    ends: Final = [i + len(sep) for sep in _FRAME_SEPARATORS if (i := data.find(sep)) != -1]
    if ends:
        return min(ends)
    newline: Final = data.find(b"\n")
    return 0 if newline == -1 else newline + 1


def _end_of_last_frame(data: bytes) -> int:
    """Index just past the last complete frame in ``data``; 0 when it holds none."""
    ends: Final = [i + len(sep) for sep in _FRAME_SEPARATORS if (i := data.rfind(sep)) != -1]
    if ends:
        return max(ends)
    newline: Final = data.rfind(b"\n")
    return 0 if newline == -1 else newline + 1


def _frame_ends(data: bytes, separators: tuple[bytes, ...], limit: int = 3) -> list[int]:
    """Indexes just past the last ``limit`` frame separators in ``data``, oldest first."""
    found: list[int] = []
    stop = len(data)
    while len(found) < limit:
        ends = [(i + len(sep), len(sep)) for sep in separators if (i := data.rfind(sep, 0, stop)) != -1]
        if not ends:
            break
        end, size = max(ends)
        found.append(end)
        stop = end - size
    return found[::-1]


class BoundedChunkBuffer(Sequence[bytes]):
    """
    Collects the chunks of a streamed response for end-of-stream logging without letting
    an unbounded stream exhaust memory.

    Half of ``max_bytes`` keeps the start of the stream and half keeps the end, so the
    first event (input usage, model) and the terminal event (final usage) both survive.
    When the stream fits, every chunk is kept untouched. When it does not, the bytes in
    between are dropped and both ends are trimmed back to a frame boundary, so the
    retained bytes never contain a half-cut event.

    The last two complete events are kept whole even when one of them is larger than half of
    ``max_bytes`` (a final event can carry the whole output and the usage), up to ``max_bytes``
    for the tail, so the retained bytes stay under 1.5 times ``max_bytes``.

    ``max_bytes=None`` keeps everything.
    """

    def __init__(self, max_bytes: int | None = None) -> None:
        self._head_limit: Final = None if max_bytes is None else max_bytes // 2
        self._tail_limit: Final = None if max_bytes is None else max_bytes - (max_bytes // 2)
        self._head: Final[list[bytes]] = []  # mutable-ok: append-only buffer owned by this class
        self._tail: Final[deque[bytes]] = deque()  # mutable-ok: append-only buffer owned by this class
        self._head_size = 0
        self._tail_size = 0
        self.total_bytes = 0
        self._head_closed = False
        self._frame_cap: Final = max_bytes
        self._ends: Final[deque[int]] = deque(maxlen=3)  # mutable-ok: absolute offsets of the last frame ends
        self._edge = b""
        self._saw_double = False

    @property
    def truncated(self) -> bool:
        return self.total_bytes > self._head_size + self._tail_size

    @property
    def retained_bytes(self) -> int:
        return sum(len(chunk) for chunk in self)

    def append(self, chunk: bytes) -> None:
        if self._head_limit is None or self._tail_limit is None:
            self.total_bytes += len(chunk)
            self._head.append(chunk)
            self._head_size += len(chunk)
            return
        self._note_frames(chunk)
        self.total_bytes += len(chunk)
        keep: Final = self._tail_keep(self._tail_limit)
        chunk_rest: Final = chunk if self._head_closed else self._fill_head(chunk, self._head_limit)
        if chunk_rest is None:
            return
        self._tail.append(chunk_rest[-keep:] if keep else b"")
        self._tail_size += len(self._tail[-1])
        while self._tail_size > keep:
            overflow = self._tail_size - keep
            oldest = self._tail.popleft()
            if len(oldest) > overflow:
                self._tail.appendleft(oldest[overflow:])
                self._tail_size -= overflow
                break
            self._tail_size -= len(oldest)

    def _note_frames(self, chunk: bytes) -> None:
        """Remember where the last complete frames end, across chunk edges."""
        window: Final = self._edge + chunk
        window_start: Final = self.total_bytes - len(self._edge)
        self._edge = window[-3:]
        ends = _frame_ends(window, _FRAME_SEPARATORS)
        if ends:
            self._saw_double = True
        elif not self._saw_double:
            ends = _frame_ends(window, (b"\n",))
        for end in ends:
            if not self._ends or window_start + end > self._ends[-1]:
                self._ends.append(window_start + end)

    def _tail_keep(self, tail_limit: int) -> int:
        """Bytes the tail may hold: its share, or more to keep the last two complete frames whole."""
        if self._frame_cap is None:
            return tail_limit
        frames_start: Final = self._ends[0] if len(self._ends) == self._ends.maxlen else 0
        return max(tail_limit, min(self.total_bytes - frames_start, self._frame_cap))

    def _fill_head(self, chunk: bytes, head_limit: int) -> bytes | None:
        """Keep what fits in the head; the rest of the chunk, or None when all of it fit."""
        room: Final = head_limit - self._head_size
        if len(chunk) <= room:
            self._head.append(chunk)
            self._head_size += len(chunk)
            return None
        if room > 0:
            self._head.append(chunk[:room])
            self._head_size += room
        self._head_closed = True
        return chunk[room:]

    def _frames(self) -> Sequence[bytes]:
        if not self.truncated:
            return [*self._head, *self._tail]
        head: Final = b"".join(self._head)
        tail: Final = b"".join(self._tail)
        head_end: Final = _end_of_last_frame(head)
        tail_start: Final = 0 if not self._tail_size else self._tail_start(tail)
        return [part for part in (head[:head_end], tail[tail_start:]) if part]

    def _tail_start(self, tail: bytes) -> int:
        # the tail begins wherever the eviction cut it, which is mid-frame unless nothing before it was dropped
        if not self._head_closed or self.total_bytes - self._tail_size in self._ends:
            return 0
        return _end_of_first_frame(tail)

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._frames())

    def __len__(self) -> int:
        return len(self._frames())

    def __eq__(self, other: object) -> bool:
        return list(self) == other

    def __bool__(self) -> bool:
        return self.total_bytes > 0

    @overload
    def __getitem__(self, index: int) -> bytes: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[bytes]: ...

    def __getitem__(self, index: int | slice) -> bytes | Sequence[bytes]:
        return self._frames()[index]
