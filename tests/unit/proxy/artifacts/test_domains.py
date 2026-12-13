from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy.artifacts.domains import ArtifactDomains, domain_updates
from litellm.proxy.artifacts.service import load_artifact_settings


@pytest.mark.parametrize(
    "pattern",
    [
        "*",
        "*.org",
        "example.*",
        "*example.org",
        "https://example.org",
        "example.org/path",
        "example.org:443",
        "example.org; connect-src *",
        "example.org\n*.example.org",
        "example..org",
        "-example.org",
        "example-.org",
        "example.123",
        "example.org.",
        "a" * 64 + ".org",
    ],
)
def test_unsafe_image_sources_are_rejected_in_config_and_ui(pattern: str) -> None:
    assert (
        load_artifact_settings({"artifacts_enabled": True, "artifact_settings": {"allowed_image_domains": [pattern]}})
        is None
    )
    with pytest.raises(ValidationError):
        domain_updates({"artifact_allowed_image_domains": [pattern]})


def test_only_links_can_allow_any_https_destination() -> None:
    assert domain_updates({"artifact_allowed_link_domains": ["*"]}) == {"artifact_allowed_link_domains": ["*"]}
    with pytest.raises(ValidationError):
        domain_updates({"artifact_allowed_link_domains": ["*", "example.org"]})
    with pytest.raises(ValidationError):
        domain_updates({"artifact_allowed_link_domains": ["example.org"] * 101})


def test_policy_applies_config_per_field_and_does_not_reveal_other_settings() -> None:
    source: Final = {"allowed_link_domains": [], "s3_path": "private"}
    settings: Final = load_artifact_settings({"artifacts_enabled": True, "artifact_settings": source})
    assert settings is not None
    assert source == {"allowed_link_domains": [], "s3_path": "private"}
    stored: Final = {"artifact_allowed_link_domains": ["*"], "artifact_allowed_image_domains": ["*.Images.Example.org"]}
    assert settings.viewer_domains.with_saved_defaults(stored) == ArtifactDomains(
        allowed_image_domains=("*.images.example.org",)
    )
    assert settings.viewer_domains.with_saved_defaults({"artifact_allowed_image_domains": ["*"]}) is None
    assert ArtifactDomains().with_saved_defaults({}) == ArtifactDomains()
    assert load_artifact_settings({"artifacts_enabled": True, "artifact_settings": {"viewer_domains": {}}}) is None
