import pytest

from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider


def test_sinfano_resolves_environment_and_explicit_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SINFANO_API_KEY", "fake-environment-key")
    assert get_llm_provider(model="sinfano/some-model") == (
        "some-model",
        "sinfano",
        "fake-environment-key",
        "https://sinfano.com/v1",
    )
    assert get_llm_provider(
        model="sinfano/some-model",
        api_key="fake-explicit-key",
        api_base="https://gateway.example/v1",
    ) == ("some-model", "sinfano", "fake-explicit-key", "https://gateway.example/v1")
