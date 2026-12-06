"""
Type definitions for litellm.compress().
"""

import sys

if sys.version_info >= (3, 11):
    from typing import NotRequired, TypedDict
else:
    from typing import TypedDict

    from typing_extensions import NotRequired

from typing_extensions import ReadOnly


class CompressedResult(TypedDict):
    messages: list[dict]  # compressed messages (stubs replace low-relevance messages)
    original_tokens: int  # token count before compression
    compressed_tokens: int  # token count after compression
    compression_ratio: float  # fraction reduced, e.g. 0.6 means 60% reduction
    cache: dict[str, str]  # key -> original content (for retrieval tool responses)
    tools: list[dict]  # [litellm_content_retrieve tool definition]
    truncated: ReadOnly[bool]  # whether any message was cut down to fit the target
    compression_skipped_reason: NotRequired[str]
