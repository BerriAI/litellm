"""cache_creation_tokens on a Responses usage block counts as cache writes."""

from types import SimpleNamespace

from litellm.responses.utils import _prompt_tokens_details_wrapper


def test_cache_creation_tokens_fallback():
    details = SimpleNamespace(cached_tokens=0, cache_creation_tokens=120)
    assert _prompt_tokens_details_wrapper(details).cache_write_tokens == 120


def test_explicit_zero_cache_write_tokens_wins():
    details = SimpleNamespace(
        cached_tokens=0, cache_write_tokens=0, cache_creation_tokens=120
    )
    assert _prompt_tokens_details_wrapper(details).cache_write_tokens == 0
