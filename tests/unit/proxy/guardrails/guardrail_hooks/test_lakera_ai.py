from collections.abc import Mapping
from typing import Final

import pytest
from fastapi import HTTPException
from typing_extensions import ReadOnly

from litellm.proxy.guardrails.guardrail_hooks.lakera_ai import lakeraAI_Moderation
from litellm.types.guardrails import LakeraCategoryThresholds


class _ThresholdsWithExtraCategory(LakeraCategoryThresholds, total=False):
    moderated_content: ReadOnly[float]


THRESHOLDS: Final = LakeraCategoryThresholds(jailbreak=0.9, prompt_injection=0.9)
BLOCKED_BY_FLAG: Final = "Violated content safety policy"


@pytest.mark.parametrize(
    "thresholds, result, expected_error",
    [
        pytest.param(None, {"flagged": False}, None, id="no_thresholds_not_flagged_passes"),
        pytest.param(None, {"flagged": True}, BLOCKED_BY_FLAG, id="no_thresholds_flagged_blocks"),
        pytest.param(
            THRESHOLDS,
            {"flagged": False, "categories": {"jailbreak": False}, "category_scores": {"jailbreak": 0.1}},
            None,
            id="not_flagged_passes",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {"jailbreak": 0.7}},
            None,
            id="flagged_in_thresholded_category_under_threshold_passes",
        ),
        pytest.param(
            THRESHOLDS,
            {
                "flagged": True,
                "categories": {"jailbreak": True, "prompt_injection": True},
                "category_scores": {"jailbreak": 0.7, "prompt_injection": 0.8},
            },
            None,
            id="flagged_in_every_thresholded_category_under_threshold_passes",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {"jailbreak": 0.95}},
            "Violated jailbreak threshold",
            id="jailbreak_over_threshold_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {"jailbreak": 0.9}},
            "Violated jailbreak threshold",
            id="jailbreak_equal_to_threshold_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {
                "flagged": True,
                "categories": {"jailbreak": True, "prompt_injection": True},
                "category_scores": {"jailbreak": 0.95, "prompt_injection": 0.95},
            },
            "Violated jailbreak threshold",
            id="both_over_threshold_reports_jailbreak_first",
        ),
        pytest.param(
            LakeraCategoryThresholds(jailbreak=0.9),
            {
                "flagged": True,
                "categories": {"jailbreak": True, "prompt_injection": False},
                "category_scores": {"jailbreak": 0.7, "prompt_injection": 0.1},
            },
            None,
            id="false_category_outside_partial_thresholds_is_ignored",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": False, "category_scores": {"prompt_injection": 0.95}},
            "Violated prompt_injection threshold",
            id="prompt_injection_over_threshold_blocks_when_not_flagged",
        ),
        pytest.param(
            THRESHOLDS,
            {
                "flagged": True,
                "categories": {"jailbreak": False, "prompt_injection": False, "unknown_links": True},
                "category_scores": {"jailbreak": 0.1, "prompt_injection": 0.1},
            },
            BLOCKED_BY_FLAG,
            id="flagged_only_in_unthresholded_category_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {
                "flagged": True,
                "categories": {"jailbreak": True, "unknown_links": True},
                "category_scores": {"jailbreak": 0.7},
            },
            BLOCKED_BY_FLAG,
            id="flagged_in_thresholded_and_unthresholded_category_blocks",
        ),
        pytest.param(
            LakeraCategoryThresholds(jailbreak=0.9),
            {"flagged": True, "categories": {"prompt_injection": True}, "category_scores": {"prompt_injection": 0.5}},
            BLOCKED_BY_FLAG,
            id="flagged_in_category_missing_from_partial_thresholds_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "category_scores": {"jailbreak": 0.1, "prompt_injection": 0.1}},
            BLOCKED_BY_FLAG,
            id="flagged_without_categories_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": False, "prompt_injection": False}},
            BLOCKED_BY_FLAG,
            id="flagged_with_no_true_category_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}},
            BLOCKED_BY_FLAG,
            id="flagged_with_category_scores_missing_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": None},
            BLOCKED_BY_FLAG,
            id="flagged_with_category_scores_null_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {}},
            BLOCKED_BY_FLAG,
            id="flagged_with_category_scores_empty_blocks",
        ),
        pytest.param(
            _ThresholdsWithExtraCategory(jailbreak=0.9, moderated_content=0.5),
            {"flagged": True, "categories": {"moderated_content": True}, "category_scores": {"jailbreak": 0.1}},
            BLOCKED_BY_FLAG,
            id="flagged_in_category_with_a_threshold_that_is_never_compared_blocks",
        ),
        pytest.param(
            LakeraCategoryThresholds(),
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {"jailbreak": 0.7}},
            BLOCKED_BY_FLAG,
            id="empty_thresholds_flagged_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": False, "categories": {"unknown_links": True}, "category_scores": {"jailbreak": 0.1}},
            None,
            id="not_flagged_with_unthresholded_category_passes",
        ),
    ],
)
def test_check_response_flagged_applies_flag_for_categories_without_a_threshold(
    thresholds: LakeraCategoryThresholds | None, result: Mapping[str, object], expected_error: str | None
) -> None:
    moderation: Final = lakeraAI_Moderation(api_key="test-key", category_thresholds=thresholds)
    response: Final = {"results": [result]}

    if expected_error is None:
        moderation._check_response_flagged(response)
        return

    with pytest.raises(HTTPException) as exc_info:
        moderation._check_response_flagged(response)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {"error": expected_error, "lakera_ai_response": response}
