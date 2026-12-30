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
        "example.0xff",
        "*.example.0X",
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
    assert settings.viewer_domains.with_saved_defaults({"artifact_allowed_image_domains": ["*"]}) == ArtifactDomains()
    assert ArtifactDomains().with_saved_defaults({}) == ArtifactDomains()
    assert load_artifact_settings({"artifacts_enabled": True, "artifact_settings": {"viewer_domains": {}}}) is None


def test_invalid_stored_field_falls_back_to_empty_without_dropping_other_fields() -> None:
    configured: Final = load_artifact_settings(
        {"artifacts_enabled": True, "artifact_settings": {"allowed_link_domains": ["tickets.example.org"]}}
    )
    assert configured is not None
    resolved: Final = configured.viewer_domains.with_saved_defaults(
        {
            "artifact_allowed_image_domains": ["*"],
            "artifact_allowed_data_origins": ["https://data.example.org"],
        }
    )
    assert resolved == ArtifactDomains(
        allowed_link_domains=("tickets.example.org",),
        allowed_image_domains=(),
        allowed_data_origins=("https://data.example.org",),
    )


def test_data_permissions_are_exact_https_origins_and_explicit_empty_yaml_wins() -> None:
    origins: Final = ["HTTPS://Data.Example.org:443/", "https://data.example.org", "https://data.example.org:8443"]
    saved: Final = domain_updates({"artifact_allowed_data_origins": origins})
    assert saved == {"artifact_allowed_data_origins": ["https://data.example.org", "https://data.example.org:8443"]}
    configured: Final = load_artifact_settings(
        {"artifacts_enabled": True, "artifact_settings": {"allowed_data_origins": []}}
    )
    assert configured is not None
    assert configured.viewer_domains.with_saved_defaults(saved) == ArtifactDomains()
    assert ArtifactDomains().with_saved_defaults(saved) == ArtifactDomains(
        allowed_data_origins=("https://data.example.org", "https://data.example.org:8443")
    )


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "https://*",
        "https://*.example.org",
        "data.example.org",
        "http://data.example.org",
        "https://user@data.example.org",
        "https://data.example.org/path",
        "https://data.example.org#fragment",
        "https://data.example.org?query",
        "https://data.example.org:0",
        "https://data.example.org:65536",
        "https://data.example.org:*",
        "https://data.example.org; script-src *",
        "https://data.example.org\nhttps://other.example.org",
        "https://data.0xff",
        "https://data..example.org",
    ],
)
def test_data_permissions_reject_wildcards_and_non_origins(origin: str) -> None:
    with pytest.raises(ValidationError):
        domain_updates({"artifact_allowed_data_origins": [origin]})
    assert (
        load_artifact_settings({"artifacts_enabled": True, "artifact_settings": {"allowed_data_origins": [origin]}})
        is None
    )
    assert ArtifactDomains().with_saved_defaults({"artifact_allowed_data_origins": [origin]}) == ArtifactDomains()
