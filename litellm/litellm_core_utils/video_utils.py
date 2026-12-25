from collections.abc import Iterator
from itertools import chain
from typing import Final


def _mp4_boxes(content: bytes, box_type: bytes, start: int, end: int) -> Iterator[tuple[int, int]]:
    offset = start  # rebind-ok: walks boxes whose sizes are only known as each one is read
    while offset + 8 <= end:
        size = int.from_bytes(content[offset : offset + 4], "big")
        header = 16 if size == 1 else 8
        length = (
            end - offset
            if size == 0
            else int.from_bytes(content[offset + 8 : offset + 16], "big")
            if size == 1
            else size
        )
        if length < header or offset + length > end:
            return
        if content[offset + 4 : offset + 8] == box_type:
            yield offset + header, offset + length
        offset += length


def _mp4_box(content: bytes, box_type: bytes, start: int, end: int) -> tuple[int, int] | None:
    return next(_mp4_boxes(content, box_type, start, end), None)


def _known_duration(field: bytes) -> int | None:
    duration: Final = int.from_bytes(field, "big")
    return duration if duration > 0 and field.count(0xFF) < len(field) else None


def _timed_header(content: bytes, box: tuple[int, int] | None) -> tuple[int, int] | None:
    """The timescale and duration an `mvhd` or `mdhd` box records."""
    if box is None or box[0] == box[1]:
        return None
    wide: Final = content[box[0]] == 1
    timescale_at: Final = box[0] + (20 if wide else 12)
    duration_end: Final = timescale_at + (12 if wide else 8)
    if duration_end > box[1]:
        return None
    timescale: Final = int.from_bytes(content[timescale_at : timescale_at + 4], "big")
    duration: Final = _known_duration(content[timescale_at + 4 : duration_end])
    return (timescale, duration) if timescale > 0 and duration is not None else None


def mp4_duration_seconds(content: bytes) -> float | None:
    """Reads the movie duration from the `moov/mvhd` box of an MP4, MOV or 3GP file."""
    moov: Final = _mp4_box(content, b"moov", 0, len(content))
    movie: Final = _timed_header(content, _mp4_box(content, b"mvhd", *moov) if moov else None)
    return movie[1] / movie[0] if movie else None


def _track_seconds(content: bytes, trak: tuple[int, int], movie_timescale: int | None) -> Iterator[float]:
    tkhd: Final = _mp4_box(content, b"tkhd", *trak)
    if tkhd is not None and tkhd[0] < tkhd[1] and movie_timescale:
        wide: Final = content[tkhd[0]] == 1
        duration_at: Final = tkhd[0] + (28 if wide else 20)
        duration_end: Final = duration_at + (8 if wide else 4)
        track: Final = _known_duration(content[duration_at:duration_end]) if duration_end <= tkhd[1] else None
        yield from (() if track is None else (track / movie_timescale,))
    mdia: Final = _mp4_box(content, b"mdia", *trak)
    media: Final = _timed_header(content, _mp4_box(content, b"mdhd", *mdia) if mdia else None)
    yield from (() if media is None else (media[1] / media[0],))


def mp4_playback_seconds(content: bytes) -> float | None:
    """The longest length an MP4, MOV or 3GP file's movie, track or media headers record, or None for a fragmented
    file, whose headers record only its first fragment, and for one that records no length."""
    moov: Final = _mp4_box(content, b"moov", 0, len(content))
    if moov is None or _mp4_box(content, b"mvex", *moov) is not None:
        return None
    movie: Final = _timed_header(content, _mp4_box(content, b"mvhd", *moov))
    tracks: Final = tuple(
        chain.from_iterable(
            _track_seconds(content, trak, movie[0] if movie else None) for trak in _mp4_boxes(content, b"trak", *moov)
        )
    )
    lengths: Final = (*((movie[1] / movie[0],) if movie else ()), *tracks)
    return max(lengths) if lengths else None
