from collections.abc import Mapping
from typing import Final

FIELDS_STATIC_ACROSS_TURNS: Final = ("tools", "system")
FIELDS_GROWING_EACH_TURN: Final = ("messages",)
PROMPT_CACHE_PREFIX: Final = (*FIELDS_STATIC_ACROSS_TURNS, *FIELDS_GROWING_EACH_TURN)


def lead_with_prompt_cache_prefix(
    body: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: the provider configs declare a plain-dict request body
    prefix: Final = {field: body[field] for field in PROMPT_CACHE_PREFIX if field in body}
    return {**prefix, **body}
