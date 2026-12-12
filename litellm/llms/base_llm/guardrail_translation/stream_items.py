from typing import Final


def stream_item_field(item: object, field: str) -> object | None:
    if isinstance(item, dict):
        return item.get(field)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # a dict of unknown shape
    return getattr(item, field, None)


def stream_item_items(item: object, field: str) -> tuple[object, ...]:
    value: Final = stream_item_field(item, field)
    return tuple(value) if isinstance(value, (list, tuple)) else ()
