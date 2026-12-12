"""Unit tests for litellm.litellm_core_utils.request_timeout_resolver.

The resolver decides whether ``litellm.request_timeout`` was *explicitly configured*
(env REQUEST_TIMEOUT / litellm_settings, or a non-default runtime value) versus left
at the package default. This is what lets request_timeout act as an independent
per-attempt timeout instead of being indistinguishable from "nobody set it".
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

import litellm
from litellm.constants import DEFAULT_REQUEST_TIMEOUT_SECONDS
from litellm.litellm_core_utils.request_timeout_resolver import (
    get_configured_request_timeout,
    get_service_tier_timeout,
)


@pytest.fixture
def restore_request_timeout():
    original_value = litellm.request_timeout
    original_flag = litellm.request_timeout_explicitly_set
    try:
        yield
    finally:
        litellm.request_timeout = original_value
        litellm.request_timeout_explicitly_set = original_flag


def test_default_value_without_flag_is_unset(restore_request_timeout):
    litellm.request_timeout = DEFAULT_REQUEST_TIMEOUT_SECONDS
    litellm.request_timeout_explicitly_set = False
    assert get_configured_request_timeout() is None


def test_explicit_flag_returns_value(restore_request_timeout):
    litellm.request_timeout = 300
    litellm.request_timeout_explicitly_set = True
    assert get_configured_request_timeout() == 300.0


def test_explicit_flag_preserves_value_equal_to_default(restore_request_timeout):
    # The case the bare ``!= default`` heuristic gets wrong: a user who explicitly
    # configures the default value still means it explicitly.
    litellm.request_timeout = DEFAULT_REQUEST_TIMEOUT_SECONDS
    litellm.request_timeout_explicitly_set = True
    assert get_configured_request_timeout() == float(DEFAULT_REQUEST_TIMEOUT_SECONDS)


def test_non_default_runtime_value_treated_as_explicit(restore_request_timeout):
    # SDK users assigning litellm.request_timeout directly (no flag) must keep working.
    litellm.request_timeout = 300
    litellm.request_timeout_explicitly_set = False
    assert get_configured_request_timeout() == 300.0


@pytest.mark.parametrize(
    "service_tier,expected",
    [
        ("flex", 900.0),
        ("Flex", 900.0),
        ("FLEX", 900.0),
        (" flex ", 900.0),
        ("priority", 60.0),
        ("PRIORITY", 60.0),
        ("auto", None),
        (None, None),
    ],
)
def test_service_tier_timeout_matches_the_tier_whatever_its_case(service_tier, expected):
    litellm_params = {"timeout_by_service_tier": {"flex": 900.0, "Priority": 60.0}}

    assert get_service_tier_timeout(service_tier, litellm_params, "timeout_by_service_tier") == expected


def test_service_tier_timeout_prefers_an_exact_key_over_a_case_variant():
    litellm_params = {"stream_timeout_by_service_tier": {"flex": 900.0, "Flex": 950.0}}

    assert get_service_tier_timeout("Flex", litellm_params, "stream_timeout_by_service_tier") == 950.0
    assert get_service_tier_timeout("FLEX", litellm_params, "stream_timeout_by_service_tier") == 900.0
