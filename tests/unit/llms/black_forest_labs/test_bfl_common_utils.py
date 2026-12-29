"""
Tests for Black Forest Labs common_utils — specifically assert_bfl_polling_url.

BFL uses regional subdomains (e.g. gateway.bfl.ai) for polling URLs that
differ from the submission host (api.bfl.ai). These tests verify that the
domain-aware check accepts legitimate BFL subdomains while still rejecting
off-domain and non-HTTPS URLs.
"""

import pytest

from litellm.llms.black_forest_labs.common_utils import (
    BlackForestLabsError,
    assert_bfl_polling_url,
)
from litellm.llms.black_forest_labs.image_edit.transformation import BlackForestLabsImageEditConfig
from litellm.llms.black_forest_labs.image_generation.transformation import BlackForestLabsImageGenerationConfig


@pytest.mark.parametrize("config", [BlackForestLabsImageGenerationConfig(), BlackForestLabsImageEditConfig()])
@pytest.mark.parametrize(
    ("api_base", "url"),
    [
        ("https://api.bfl.ai", "https://api.bfl.ai/v1/flux-kontext-pro"),
        ("https://api.bfl.ai/v1", "https://api.bfl.ai/v1/flux-kontext-pro"),
        ("https://api.bfl.ai/v1/", "https://api.bfl.ai/v1/flux-kontext-pro"),
        ("https://gateway.internal/bfl", "https://gateway.internal/bfl/v1/flux-kontext-pro"),
        ("https://api.bfl.ai/v1/flux-kontext-pro", "https://api.bfl.ai/v1/flux-kontext-pro"),
    ],
)
def test_the_submit_url_has_one_version_segment_however_the_base_is_written(config, api_base: str, url: str):
    optional: dict = (
        {"api_key": None, "optional_params": {}} if hasattr(config, "transform_image_generation_request") else {}
    )
    assert config.get_complete_url(model="flux-kontext-pro", api_base=api_base, litellm_params={}, **optional) == url


class TestAssertBflPollingUrl:
    # --- should pass ---

    def test_exact_registered_domain(self):
        assert_bfl_polling_url("https://bfl.ai/v1/get_result?id=abc")

    def test_api_subdomain(self):
        assert_bfl_polling_url("https://api.bfl.ai/v1/get_result?id=abc")

    def test_gateway_subdomain(self):
        # BFL uses gateway.bfl.ai for polling — this was the original bug trigger
        assert_bfl_polling_url("https://gateway.bfl.ai/v1/get_result?id=abc")

    def test_regional_subdomain(self):
        assert_bfl_polling_url("https://eu.api.bfl.ai/v1/get_result?id=abc")

    def test_deep_subdomain(self):
        assert_bfl_polling_url("https://region.gateway.bfl.ai/poll?id=xyz")

    # --- should raise BlackForestLabsError ---

    def test_rejects_http_scheme(self):
        # HTTP must be rejected — x-key would be forwarded in plaintext
        with pytest.raises(BlackForestLabsError, match="scheme must be https"):
            assert_bfl_polling_url("http://api.bfl.ai/v1/get_result?id=abc")

    def test_rejects_off_domain(self):
        with pytest.raises(BlackForestLabsError, match="host is not within"):
            assert_bfl_polling_url("https://evil.com/steal-key")

    def test_rejects_lookalike_domain(self):
        with pytest.raises(BlackForestLabsError, match="host is not within"):
            assert_bfl_polling_url("https://notbfl.ai/v1/get_result?id=abc")

    def test_rejects_bfl_ai_as_suffix_only(self):
        # "fakebfl.ai" must not match — the check is on registered domain boundary
        with pytest.raises(BlackForestLabsError, match="host is not within"):
            assert_bfl_polling_url("https://fakebfl.ai/v1/get_result?id=abc")

    def test_rejects_bfl_in_path(self):
        with pytest.raises(BlackForestLabsError, match="host is not within"):
            assert_bfl_polling_url("https://evil.com/bfl.ai/steal")

    def test_rejects_ftp_scheme(self):
        with pytest.raises(BlackForestLabsError, match="scheme must be https"):
            assert_bfl_polling_url("ftp://api.bfl.ai/v1/get_result?id=abc")

    def test_rejects_javascript_scheme(self):
        with pytest.raises(BlackForestLabsError, match="scheme must be https"):
            assert_bfl_polling_url("javascript://api.bfl.ai/alert(1)")
