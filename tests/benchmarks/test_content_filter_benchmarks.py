import asyncio
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.types.guardrails import ContentFilterAction, ContentFilterPattern

NESTED_LINKS: Final = 5_000
NESTED_LINKS_TEXT: Final = " ".join(f"https://user{n}@example.com/p" for n in range(NESTED_LINKS))
BACKTRACKING_RUN: Final = 20


def _prebuilt(pattern_name: str, action: ContentFilterAction) -> ContentFilterPattern:
    return ContentFilterPattern(pattern_type="prebuilt", pattern_name=pattern_name, action=action)


@pytest.mark.benchmark
def test_content_filter_masks_many_links_with_nested_emails() -> None:
    guardrail: Final = ContentFilterGuardrail(
        guardrail_name="nested-links",
        patterns=[_prebuilt("url", ContentFilterAction.MASK), _prebuilt("email", ContentFilterAction.MASK)],
    )
    request_data: Final = {"metadata": {}}

    result: Final = asyncio.run(
        guardrail.apply_guardrail(inputs={"texts": [NESTED_LINKS_TEXT]}, request_data=request_data, input_type="request")
    )

    assert result.get("texts") == [" ".join(["[URL_REDACTED]"] * NESTED_LINKS)]
    assert request_data["metadata"]["standard_logging_guardrail_information"][0]["masked_entity_count"] == {"url": 1}


@pytest.mark.benchmark
def test_content_filter_rejects_on_a_block_pattern_before_a_backtracking_mask_regex() -> None:
    guardrail: Final = ContentFilterGuardrail(
        guardrail_name="block-before-backtracking",
        patterns=[
            _prebuilt("us_ssn", ContentFilterAction.BLOCK),
            ContentFilterPattern(pattern_type="regex", pattern=r"(a+)+$", action=ContentFilterAction.MASK),
        ],
    )

    with pytest.raises(HTTPException) as blocked:
        asyncio.run(
            guardrail.apply_guardrail(
                inputs={"texts": ["SSN 123-45-6789 " + "a" * BACKTRACKING_RUN + "!"]},
                request_data={},
                input_type="request",
            )
        )

    assert blocked.value.detail["pattern"] == "us_ssn"
