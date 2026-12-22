import json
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


def with_padded_static_prefix(body: Mapping[str, object], min_bytes: int) -> str | None:
    """Pad `tools` and `system` with whitespace up to `min_bytes`, or return None if the body needs no padding.

    According to Google's Vertex AI support, Vertex picks the serving region from a hash of the first 16,384 body bytes,
    and each region has its own prompt cache. Without padding, each new message of a small prompt changes that hash.
    """
    static_fields: Final = {field: body[field] for field in FIELDS_STATIC_ACROSS_TURNS if field in body}
    static_prefix: Final = json.dumps(static_fields).removesuffix("}")
    if not static_fields or len(static_prefix) >= min_bytes:
        return None
    serialized: Final = json.dumps(body)
    if not serialized.startswith(static_prefix) or '"cache_control"' not in serialized:
        return None
    return static_prefix.ljust(min_bytes) + serialized.removeprefix(static_prefix)
