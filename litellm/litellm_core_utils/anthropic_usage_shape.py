from collections.abc import Mapping


def is_anthropic_usage_object(usage_object: Mapping[str, object]) -> bool:
    """Anthropic reports prompt cache tokens as top-level ``cache_read_input_tokens`` /
    ``cache_creation_input_tokens``; no other API surface uses those keys, and the
    Responses API mapping would silently drop them.

    Requiring a cache key is deliberate: Responses API usage also carries top-level
    ``input_tokens``, so the cache keys are the only shape discriminator between the
    two. A cache-free Anthropic payload falls through to the Responses API mapping,
    which is safe because both mappings agree whenever no cache tokens are present.
    """
    if "prompt_tokens" in usage_object or "input_tokens" not in usage_object:
        return False
    return any(key in usage_object for key in ("cache_read_input_tokens", "cache_creation_input_tokens"))
