from typing import Final

import pytest

from litellm.proxy.guardrails.role_rules import (
    decide_needs,
    info_for_role,
    params_for_role,
    shown_params,
)
from litellm.proxy.management.roles.authorize import NeedsPermissions, NeedsProxyAdmin
from litellm.proxy.management.roles.permissions import Permission

ADMIN: Final = NeedsProxyAdmin()
APPROVE: Final = NeedsPermissions(frozenset({Permission.GUARDRAIL_APPROVE}))


FILTER: Final = {"guardrail": "litellm_content_filter", "mode": "pre_call"}


REMOTE: Final = {"guardrail": "generic_guardrail_api", "api_base": "https://guard.example.com"}


@pytest.mark.parametrize("submitted_by", [None, "", "reviewer"])
@pytest.mark.parametrize("approving", [True, False])
def test_nobody_decides_their_own_or_an_unknown_persons_submission(submitted_by: object, approving: bool) -> None:
    assert decide_needs(REMOTE, submitted_by, "reviewer", approving=approving) == ADMIN
    assert decide_needs(REMOTE, "someone", "reviewer", approving=approving) == APPROVE


@pytest.mark.parametrize("params", [{"guardrail": "my_module.G"}, {**REMOTE, "api_key": "os.environ/OPENAI_API_KEY"}])
def test_a_submission_that_reaches_into_the_gateway_is_approved_only_by_an_admin(params: dict[str, object]) -> None:
    assert decide_needs(params, "someone", "reviewer", approving=True) == ADMIN
    assert decide_needs(params, "someone", "reviewer", approving=False) == APPROVE


@pytest.mark.parametrize(
    "default_on, shown", [(True, {"default_on": True}), (False, {"default_on": False}), ("maybe", {})]
)
def test_a_default_that_is_not_a_yes_or_no_is_left_out(default_on: object, shown: dict[str, object]) -> None:
    assert shown_params({**FILTER, "default_on": default_on}) == {**FILTER, **shown}


def test_a_reviewer_is_also_shown_what_they_asked_for_by_name() -> None:
    assert params_for_role(REMOTE, ("api_base",)) == REMOTE
    assert info_for_role(None) == {}
