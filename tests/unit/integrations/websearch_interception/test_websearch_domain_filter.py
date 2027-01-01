"""Unit tests for WebSearch domain filter FQDN and authority normalization."""

from typing import Final

import pytest

from litellm.integrations.websearch_interception.transformation import (
    _url_matches_domain,
    _url_passes_domain_filter,
    domain_host,
)
from litellm.types.integrations.websearch_interception import WebSearchDomainFilter


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.com/page", False),
        ("https://example.com./page", False),
        ("https://sub.example.com.:443/page", False),
        ("https://EXAMPLE.COM./page", False),
        ("https://example.com../page", False),
        ("https://.example.com/page", False),
        ("https://example.com\\@other.org/page", False),
        ("https://other.org@example.com/page", False),
        ("https://other.org/page", True),
        ("https://other.org./page", True),
    ],
)
def test_blocked_domains_cannot_be_bypassed_by_fqdn_dot_or_userinfo(url: str, expected: bool) -> None:
    """Trailing FQDN dots, malformed empty labels, and ambiguous authorities never slip past blocked_domains."""
    domains: Final = WebSearchDomainFilter(blocked=("example.com",))
    assert _url_passes_domain_filter(url, domains) is expected


@pytest.mark.parametrize(
    ("url", "rule", "expected"),
    [
        ("https://example.com/docs/intro", "example.com", True),
        ("https://example.com./docs/intro", "example.com", True),
        ("https://sub.example.com./docs/intro", "example.com.", True),
        ("https://example.com./docs/intro", "example.com/docs", True),
        ("https://evil.com\\@example.com/docs", "example.com", False),
        ("https://example.com@evil.com/docs", "example.com", False),
        ("https://example.com../docs/intro", "example.com", False),
        ("https://.example.com/docs/intro", "example.com", False),
        ("https://example.com/docs/intro", ".", False),
        ("https://example.com/docs/intro", "", False),
        ("https://example.com/docs/intro", "evil.com\\@example.com", False),
    ],
)
def test_allowed_domains_normalizes_fqdn_and_rejects_ambiguous_authority(url: str, rule: str, expected: bool) -> None:
    """Allowlists accept valid single-trailing-dot FQDNs and reject backslash/userinfo host confusion."""
    domains: Final = WebSearchDomainFilter(allowed=(rule,))
    assert _url_passes_domain_filter(url, domains) is expected
    assert _url_matches_domain(url, rule) is expected


def test_domain_host_normalizes_trailing_dot_and_rejects_ambiguous_rules() -> None:
    """domain_host strips a single FQDN dot and returns empty string for malformed/ambiguous inputs."""
    assert domain_host("example.com.") == "example.com"
    assert domain_host("https://Docs.Example.com./guide") == "docs.example.com"
    assert domain_host("example.com..") == ""
    assert domain_host("evil.com\\@example.com") == ""
    assert domain_host("user@example.com") == ""


def test_empty_domain_filter_preserves_unfiltered_behavior() -> None:
    """An empty WebSearchDomainFilter imposes no restriction."""
    assert _url_passes_domain_filter("https://example.com/page", WebSearchDomainFilter()) is True
