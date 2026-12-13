from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy.artifacts.domains import ArtifactDomains, domain_updates
from litellm.proxy.artifacts.service import ArtifactSettings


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
    with pytest.raises(ValidationError):
        ArtifactSettings(allowed_image_domains=(pattern,))
    with pytest.raises(ValidationError):
        domain_updates({"artifact_allowed_image_domains": [pattern]})


def test_only_links_can_allow_any_https_destination() -> None:
    assert domain_updates({"artifact_allowed_link_domains": ["*"]}) == {"artifact_allowed_link_domains": ["*"]}
    with pytest.raises(ValidationError):
        domain_updates({"artifact_allowed_link_domains": ["*", "example.org"]})
    with pytest.raises(ValidationError):
        domain_updates({"artifact_allowed_link_domains": ["example.org"] * 101})


def test_policy_applies_config_per_field_and_does_not_reveal_other_settings() -> None:
    settings: Final = ArtifactSettings(allowed_link_domains=(), s3_path="private")
    stored: Final = {"artifact_allowed_link_domains": ["*"], "artifact_allowed_image_domains": ["*.Images.Example.org"]}
    assert settings.viewer_policy(stored) == ArtifactDomains(allowed_image_domains=("*.images.example.org",))
    assert settings.viewer_policy({"artifact_allowed_image_domains": ["*"]}) is None
    assert ArtifactSettings().viewer_policy({}) == ArtifactDomains()
