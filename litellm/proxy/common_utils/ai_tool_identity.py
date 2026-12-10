from typing import Final

SYSTEM_TAG_PREFIX: Final = "litellm:"


def is_system_tag(value: object) -> bool:
    return isinstance(value, str) and value.startswith(SYSTEM_TAG_PREFIX)
