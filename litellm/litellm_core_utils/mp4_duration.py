from typing import Final


def _mp4_box(content: bytes, box_type: bytes, start: int, end: int) -> tuple[int, int] | None:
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
            return None
        if content[offset + 4 : offset + 8] == box_type:
            return offset + header, offset + length
        offset += length
    return None


def mp4_duration_seconds(content: bytes) -> float | None:
    """Reads the movie duration from the `moov/mvhd` box of an MP4, MOV or 3GP file."""
    moov: Final = _mp4_box(content, b"moov", 0, len(content))
    mvhd: Final = _mp4_box(content, b"mvhd", *moov) if moov else None
    if not mvhd or mvhd[0] == mvhd[1]:
        return None
    timescale_at: Final = mvhd[0] + (20 if content[mvhd[0]] == 1 else 12)
    duration_end: Final = timescale_at + (12 if content[mvhd[0]] == 1 else 8)
    if duration_end > mvhd[1]:
        return None
    timescale: Final = int.from_bytes(content[timescale_at : timescale_at + 4], "big")
    duration_field: Final = content[timescale_at + 4 : duration_end]
    duration: Final = int.from_bytes(duration_field, "big")
    is_known: Final = duration > 0 and duration_field.count(0xFF) < len(duration_field)
    return duration / timescale if timescale > 0 and is_known else None
