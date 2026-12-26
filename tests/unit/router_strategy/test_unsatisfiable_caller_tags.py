import pytest

from litellm.proxy._types import proxy_exception_status_code
from litellm.router_strategy.tag_based_routing import _resolve_constraint_only_pool
from litellm.types.router import RouterErrors

_DEPLOYMENTS = (
    {"litellm_params": {"tags": ["default", "provider:first"]}, "model_info": {"id": "first"}},
    {"litellm_params": {"tags": ["default", "provider:second"]}, "model_info": {"id": "second"}},
)


@pytest.mark.parametrize(
    ("excluded", "required", "request_tags"),
    [
        (frozenset(), frozenset({"provider:absent"}), ["&provider:absent"]),
        (frozenset({"provider:first", "provider:second"}), frozenset(), ["!provider:first", "!provider:second"]),
    ],
)
def test_unsatisfiable_caller_constraints_map_to_400(excluded, required, request_tags):
    with pytest.raises(ValueError, match=RouterErrors.no_deployments_matching_request_tags.value) as exc_info:
        _resolve_constraint_only_pool(
            request_deployments=_DEPLOYMENTS,
            healthy_deployments=_DEPLOYMENTS,
            excluded_set=excluded,
            required_set=required,
            inherited_excluded_set=frozenset(),
            inherited_required_set=frozenset(),
            routing_confirmed=frozenset(),
            model="example",
            request_tags=request_tags,
        )
    assert proxy_exception_status_code(str(exc_info.value), "500") == "400"


def test_unsatisfiable_inherited_policy_constraints_keep_401():
    with pytest.raises(ValueError, match=RouterErrors.no_deployments_with_tag_routing.value) as exc_info:
        _resolve_constraint_only_pool(
            request_deployments=_DEPLOYMENTS,
            healthy_deployments=_DEPLOYMENTS,
            excluded_set=frozenset(),
            required_set=frozenset({"provider:absent"}),
            inherited_excluded_set=frozenset(),
            inherited_required_set=frozenset({"provider:absent"}),
            routing_confirmed=frozenset(),
            model="example",
            request_tags=["&provider:absent"],
        )
    assert proxy_exception_status_code(str(exc_info.value), "500") == "401"


def test_missing_provenance_keeps_401():
    with pytest.raises(ValueError, match=RouterErrors.no_deployments_with_tag_routing.value) as exc_info:
        _resolve_constraint_only_pool(
            request_deployments=_DEPLOYMENTS,
            healthy_deployments=_DEPLOYMENTS,
            excluded_set=frozenset(),
            required_set=frozenset({"provider:absent"}),
            inherited_excluded_set=None,
            inherited_required_set=None,
            routing_confirmed=frozenset(),
            model="example",
            request_tags=["&provider:absent"],
        )
    assert proxy_exception_status_code(str(exc_info.value), "500") == "401"
