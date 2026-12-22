"""
Test for Langfuse integration with Gemini cached_tokens bug
https://github.com/BerriAI/litellm/issues/18520
"""

from typing import Final

import pytest

from litellm.integrations.langfuse.langfuse import _extract_cache_read_input_tokens
from litellm.types.utils import PromptTokensDetailsWrapper, Usage


@pytest.mark.parametrize(
    "prompt_tokens_details, expected",
    [
        pytest.param(PromptTokensDetailsWrapper(cached_tokens=20203, text_tokens=6), 20203, id="cached"),
        pytest.param(PromptTokensDetailsWrapper(cached_tokens=0, text_tokens=20209), 0, id="nothing cached"),
        pytest.param(None, 0, id="no prompt token details"),
    ],
)
def test_cached_tokens_extraction(prompt_tokens_details: PromptTokensDetailsWrapper | None, expected: int) -> None:
    usage: Final = Usage(prompt_tokens=20209, prompt_tokens_details=prompt_tokens_details, completion_tokens=541)

    assert _extract_cache_read_input_tokens(usage) == expected
