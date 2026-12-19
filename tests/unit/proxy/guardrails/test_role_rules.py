from typing import Final

import pytest

from litellm.proxy.guardrails.role_rules import (
    info_for_role,
    params_for_role,
    shown_params,
)


FILTER: Final = {"guardrail": "litellm_content_filter", "mode": "pre_call"}


REMOTE: Final = {"guardrail": "generic_guardrail_api", "api_base": "https://guard.example.com"}


@pytest.mark.parametrize(
    "default_on, shown", [(True, {"default_on": True}), (False, {"default_on": False}), ("maybe", {})]
)
def test_a_default_that_is_not_a_yes_or_no_is_left_out(default_on: object, shown: dict[str, object]) -> None:
    assert shown_params({**FILTER, "default_on": default_on}) == {**FILTER, **shown}


def test_a_reviewer_is_also_shown_what_they_asked_for_by_name() -> None:
    assert params_for_role(REMOTE, ("api_base",)) == REMOTE
    assert info_for_role(None) == {}
