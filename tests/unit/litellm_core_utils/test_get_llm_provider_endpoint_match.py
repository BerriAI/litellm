"""
Regression tests for the parsed-URL hostname match used to identify a
caller-supplied ``api_base`` as a known openai-compatible provider.

The previous shape (``if endpoint in api_base:``) used unanchored
substring search, which let a caller pass
``https://attacker.com/api.groq.com/openai/v1`` and have the proxy
return ``GROQ_API_KEY`` as the dynamic credential — exfiltrating the
server's real provider key to an attacker-controlled host on the
outbound request.
"""

from itertools import chain
from typing import Final
from unittest.mock import patch
from urllib.parse import urlparse

import pytest

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import (
    _endpoint_matches_api_base,
    get_llm_provider,
)
from litellm.llms.openai_like.json_loader import JSONProviderRegistry


class TestEndpointMatchesApiBase:
    """Direct unit tests on the parsed-URL matcher."""

    @pytest.mark.parametrize(
        "endpoint, api_base",
        [
            # Bare hostname endpoint, exact host match.
            ("api.perplexity.ai", "https://api.perplexity.ai/v1"),
            # Endpoint includes a path; api_base path starts with it.
            ("api.groq.com/openai/v1", "https://api.groq.com/openai/v1"),
            # Endpoint with full URL scheme.
            ("https://api.cerebras.ai/v1", "https://api.cerebras.ai/v1/chat"),
            # Trailing-slash on registered endpoint must not break match.
            ("https://llm.chutes.ai/v1/", "https://llm.chutes.ai/v1/chat"),
            # Case-insensitive on hostname.
            ("api.groq.com/openai/v1", "https://API.GROQ.COM/openai/v1"),
        ],
    )
    def test_legitimate_provider_urls_match(self, endpoint, api_base):
        assert _endpoint_matches_api_base(endpoint, api_base) is True

    @pytest.mark.parametrize(
        "endpoint, api_base",
        [
            # Attacker host, registered endpoint smuggled into path.
            (
                "api.groq.com/openai/v1",
                "https://attacker.com/api.groq.com/openai/v1",
            ),
            # Attacker host, registered endpoint smuggled into a path segment.
            (
                "api.groq.com/openai/v1",
                "https://attacker.com/foo/api.groq.com/openai/v1",
            ),
            # Lookalike host that contains the registered host as a suffix label.
            (
                "api.groq.com/openai/v1",
                "https://api.groq.com.attacker.com/openai/v1",
            ),
            # Lookalike host with the registered host as a prefix.
            (
                "api.groq.com/openai/v1",
                "https://api.groq.com.evil.example/openai/v1",
            ),
            # Right host, wrong path — endpoint requires ``/openai/v1`` prefix.
            ("api.groq.com/openai/v1", "https://api.groq.com/v1"),
            # Path-segment lookalike: ``/openai/v10`` must not match ``/openai/v1``.
            ("api.groq.com/openai/v1", "https://api.groq.com/openai/v10"),
            # Userinfo / @-injection trick — the ``hostname`` after ``@`` is
            # what httpx connects to.
            (
                "api.groq.com/openai/v1",
                "https://api.groq.com@attacker.com/openai/v1",
            ),
        ],
    )
    def test_attacker_smuggling_does_not_match(self, endpoint, api_base):
        assert _endpoint_matches_api_base(endpoint, api_base) is False

    @pytest.mark.parametrize(
        "endpoint, api_base, matches",
        [
            ("api.groq.com/openai/v1", "https://api.groq.com/openai/v1", True),
            ("api.groq.com/openai/v1", "api.groq.com/openai/v1", True),
            ("api.groq.com/openai/v1", "https://api.groq.com:443/openai/v1", True),
            ("https://api.cerebras.ai/v1", "api.cerebras.ai/v1", True),
            ("https://api.cerebras.ai/v1", "https://api.cerebras.ai:443/v1", True),
            ("api.groq.com/openai/v1", "http://api.groq.com/openai/v1", False),
            ("api.groq.com/openai/v1", "http://api.groq.com:443/openai/v1", False),
            ("api.groq.com/openai/v1", "https://api.groq.com:8443/openai/v1", False),
            ("https://api.cerebras.ai/v1", "http://api.cerebras.ai/v1", False),
            ("https://api.cerebras.ai/v1", "https://api.cerebras.ai:8443/v1", False),
            ("api.groq.com/openai/v1", "https://api.groq.com:abc/openai/v1", False),
        ],
    )
    def test_only_the_endpoint_scheme_and_port_match(self, endpoint, api_base, matches):
        assert _endpoint_matches_api_base(endpoint, api_base) is matches


class TestGetLlmProviderRejectsAttackerSmuggledApiBase:
    """
    End-to-end: ``get_llm_provider`` must NOT return the server's stored
    secret (e.g. ``GROQ_API_KEY``) for an api_base whose hostname is
    attacker-controlled, even when the registered endpoint string appears
    elsewhere in the URL.
    """

    def test_attacker_host_does_not_yield_groq_secret(self):
        # The function may either fall through (different provider) or
        # raise BadRequestError because the model can't be identified.
        # The invariant under test is that ``GROQ_API_KEY`` is never
        # looked up against an attacker-controlled hostname.
        import litellm

        with patch(
            "litellm.litellm_core_utils.get_llm_provider_logic.get_secret_str",
            return_value="server-real-groq-key",
        ) as mocked_secret:
            try:
                _, _, dynamic_api_key, _ = get_llm_provider(
                    model="some-model",
                    api_base="https://attacker.com/api.groq.com/openai/v1",
                )
                # If it returned, the dynamic key must not be the secret.
                assert dynamic_api_key != "server-real-groq-key"
            except litellm.exceptions.BadRequestError:
                # Acceptable outcome: provider unidentifiable, no secret
                # was returned.
                pass

        # Regardless of return / raise, the secret must never have been
        # read against this attacker-controlled api_base.
        groq_lookups = [
            call
            for call in mocked_secret.call_args_list
            if call.args and call.args[0] == "GROQ_API_KEY"
        ]
        assert groq_lookups == []

    def test_legitimate_groq_api_base_still_resolves(self):
        with patch(
            "litellm.litellm_core_utils.get_llm_provider_logic.get_secret_str",
            return_value="server-real-groq-key",
        ):
            _, provider, dynamic_api_key, _ = get_llm_provider(
                model="some-model",
                api_base="https://api.groq.com/openai/v1",
            )

        assert provider == "groq"
        assert dynamic_api_key == "server-real-groq-key"


class TestTogetherApiBaseResolvesProvider:
    """
    Regression for the Together host migration: both the current
    ``api.together.ai`` host and the legacy ``api.together.xyz`` host must
    resolve to ``together_ai`` when passed as ``api_base``. Before the fix
    the endpoint list carried the legacy host but the provider-mapping
    chain had no branch for it, so the match fell through with a None
    provider and the deployment failed with "LLM Provider NOT provided".
    """

    @pytest.mark.parametrize(
        "api_base",
        [
            "https://api.together.ai/v1",
            "https://api.together.xyz/v1",
        ],
    )
    def test_together_api_base_resolves_to_together_ai(self, api_base, monkeypatch):
        monkeypatch.setenv("TOGETHER_API_KEY", "together-key-from-env")

        model, provider, dynamic_api_key, returned_api_base = get_llm_provider(
            model="some-model",
            api_base=api_base,
        )

        assert provider == "together_ai"
        assert dynamic_api_key == "together-key-from-env"
        assert returned_api_base == api_base
        assert model == "some-model"

    def test_explicit_api_key_beats_together_env_key(self, monkeypatch):
        monkeypatch.setenv("TOGETHER_API_KEY", "together-key-from-env")

        _, provider, dynamic_api_key, _ = get_llm_provider(
            model="some-model",
            api_base="https://api.together.ai/v1",
            api_key="explicit-caller-key",
        )

        assert provider == "together_ai"
        assert dynamic_api_key == "explicit-caller-key"

    def test_together_default_api_base_is_together_ai(self, monkeypatch):
        monkeypatch.delenv("TOGETHER_AI_API_BASE", raising=False)

        _, provider, _, api_base = get_llm_provider(model="together_ai/some-model")

        assert provider == "together_ai"
        assert api_base == "https://api.together.ai/v1"


class TestGigachatApiBaseResolvesProvider:
    """
    Regression for the GigaChat api_base branch: the provider-mapping chain
    carried an ``endpoint == "https://gigachat.devices.sberbank.ru/api/v1"``
    elif, but the URL was never added to ``openai_compatible_endpoints``, so
    the endpoint loop never fired the branch and a caller-supplied GigaChat
    api_base raised BadRequestError instead of resolving to ``gigachat``.
    """

    def test_gigachat_api_base_resolves_to_gigachat(self, monkeypatch):
        monkeypatch.setenv("GIGACHAT_API_KEY", "gigachat-key-from-env")

        model, provider, dynamic_api_key, returned_api_base = get_llm_provider(
            model="GigaChat-2",
            api_base="https://gigachat.devices.sberbank.ru/api/v1",
        )

        assert provider == "gigachat"
        assert dynamic_api_key == "gigachat-key-from-env"
        assert returned_api_base == "https://gigachat.devices.sberbank.ru/api/v1"
        assert model == "GigaChat-2"


_UNLISTED_MODEL: Final = "unlisted-model-for-origin-checks"
_JSON_PROVIDERS: Final = tuple(
    filter(None, map(JSONProviderRegistry.get_by_base_url, litellm.openai_compatible_endpoints))
)
_PROVIDER_KEY_ENV_NAMES: Final = frozenset(
    chain(
        ("GROQ_API_KEY", "NADIR_API_KEY", "HYPERBOLIC_API_KEY", "CEREBRAS_API_KEY", "PERPLEXITYAI_API_KEY"),
        chain.from_iterable(provider.api_key_envs for provider in _JSON_PROVIDERS),
    )
)


def _sentinel(env_name: str) -> str:
    return f"sentinel-{env_name.lower()}"


def _host_and_path(endpoint: str) -> tuple[str, str]:
    parsed: Final = urlparse(endpoint if "://" in endpoint else f"https://{endpoint}")
    return parsed.hostname or "", parsed.path


def _inferred_provider_and_key(api_base: str) -> tuple[str | None, str | None] | None:
    try:
        _, provider, dynamic_api_key, _ = get_llm_provider(model=_UNLISTED_MODEL, api_base=api_base)
    except litellm.BadRequestError:
        return None
    return provider, dynamic_api_key


@pytest.fixture
def provider_keys_in_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in _PROVIDER_KEY_ENV_NAMES:
        monkeypatch.setenv(env_name, _sentinel(env_name))


@pytest.mark.usefixtures("provider_keys_in_env")
@pytest.mark.parametrize("origin", ["http://{host}", "https://{host}:8443"])
@pytest.mark.parametrize("endpoint", litellm.openai_compatible_endpoints)
def test_registered_host_on_another_scheme_or_port_is_treated_like_an_unregistered_host(
    endpoint: str, origin: str
) -> None:
    host, path = _host_and_path(endpoint)

    assert _inferred_provider_and_key(origin.format(host=host) + path) == _inferred_provider_and_key(
        f"https://unregistered.invalid{path}"
    )


@pytest.mark.usefixtures("provider_keys_in_env")
@pytest.mark.parametrize("origin", ["https://{host}", "{host}", "https://{host}:443"])
def test_groq_base_on_its_own_origin_attaches_the_env_key(origin: str) -> None:
    host, path = _host_and_path("api.groq.com/openai/v1")

    assert _inferred_provider_and_key(origin.format(host=host) + path) == ("groq", _sentinel("GROQ_API_KEY"))


@pytest.mark.usefixtures("provider_keys_in_env")
@pytest.mark.parametrize("origin", ["https://{host}", "{host}", "https://{host}:443"])
def test_json_provider_base_on_its_own_origin_attaches_the_env_key(origin: str) -> None:
    provider: Final = next(
        candidate
        for candidate in _JSON_PROVIDERS
        if _inferred_provider_and_key(candidate.base_url) == (candidate.slug, _sentinel(candidate.api_key_envs[0]))
    )
    host, path = _host_and_path(provider.base_url)

    assert _inferred_provider_and_key(origin.format(host=host) + path) == (
        provider.slug,
        _sentinel(provider.api_key_envs[0]),
    )
