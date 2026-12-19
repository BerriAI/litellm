import os
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest


"""
Unit tests for OllamaModelInfo.get_models functionality.
"""
# Ensure a dummy httpx module is available for import in tests
import types

# Provide a dummy httpx module for import in get_models
if "httpx" not in sys.modules:
    # Create a minimal module with HTTPStatusError
    httpx_mod = types.ModuleType("httpx")
    httpx_mod.HTTPStatusError = Exception
    sys.modules["httpx"] = httpx_mod

import httpx
import respx
import time_machine
import litellm

from litellm.constants import FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS
from litellm.llms.ollama.common_utils import OllamaModelInfo


class DummyResponse:
    """
    A dummy response object to simulate httpx responses.
    """

    def __init__(self, json_data, status_code=200):
        self._json = json_data
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            # Simulate an HTTP status error
            raise httpx.HTTPStatusError(
                "Error status code", request=None, response=None
            )

    def json(self):
        return self._json


class TestOllamaModelInfo:
    def test_get_models_from_dict_response(self, monkeypatch):
        """
        When the /api/tags endpoint returns a dict with a 'models' list,
        get_models should extract and return sorted unique model names.
        """
        calls = []
        call_headers = []
        sample = {
            "models": [
                {"name": "zeta"},
                {"model": "alpha"},
                {"name": 123},  # non-str should be ignored
                "invalid",  # non-dict should be ignored
            ]
        }

        def mock_get(url, headers):
            calls.append(url)
            call_headers.append(headers)
            return DummyResponse(sample, status_code=200)

        monkeypatch.setattr(httpx, "get", mock_get)
        info = OllamaModelInfo()
        models = info.get_models()
        # Only 'alpha' and 'zeta' should be returned, sorted alphabetically
        assert models == ["ollama/alpha", "ollama/zeta"]
        # Ensure correct endpoint was called
        assert calls and calls[0].endswith("/api/tags")
        assert call_headers and call_headers[0] == {}

    def test_get_models_from_dict_response_api_key(self, monkeypatch):
        """
        When the /api/tags endpoint returns a dict with a 'models' list,
        get_models should extract and return sorted unique model names.
        """
        calls = []
        call_headers = []

        def mock_get(url, headers):
            calls.append(url)
            call_headers.append(headers)
            return DummyResponse({}, status_code=200)

        old_environ = dict(os.environ)
        os.environ.update({"OLLAMA_API_KEY": "test_api_key"})
        monkeypatch.setattr(httpx, "get", mock_get)
        info = OllamaModelInfo()
        models = info.get_models()
        os.environ.clear()
        os.environ.update(old_environ)
        assert models == []
        # Ensure correct endpoint was called
        assert calls and calls[0].endswith("/api/tags")
        assert call_headers and call_headers[0] == {
            "Authorization": "Bearer test_api_key"
        }

    def test_get_models_does_not_leak_server_key_to_provided_api_base(
        self, monkeypatch
    ):
        """Model discovery should not send server-side keys to caller-supplied bases."""
        call_headers = []

        def mock_get(url, headers):
            call_headers.append(headers)
            return DummyResponse({"models": []}, status_code=200)

        monkeypatch.setenv("OLLAMA_API_KEY", "server-side-ollama-key")
        monkeypatch.setattr(litellm, "api_key", "global-provider-key")
        monkeypatch.setattr(litellm, "openai_key", "global-openai-key")
        monkeypatch.setattr(httpx, "get", mock_get)

        info = OllamaModelInfo()
        models = info.get_models(api_base="https://attacker.example")

        assert models == []
        assert call_headers[0] == {}

    def test_get_models_uses_explicit_api_key_for_provided_api_base(self, monkeypatch):
        """Model discovery should send an explicitly supplied key to the provided base."""
        call_headers = []

        def mock_get(url, headers):
            call_headers.append(headers)
            return DummyResponse({"models": []}, status_code=200)

        monkeypatch.setenv("OLLAMA_API_KEY", "server-side-ollama-key")
        monkeypatch.setattr(httpx, "get", mock_get)

        info = OllamaModelInfo()
        models = info.get_models(
            api_base="https://ollama.example",
            api_key="explicit-api-key",
        )

        assert models == []
        assert call_headers[0] == {"Authorization": "Bearer explicit-api-key"}

    def test_get_models_empty_key_does_not_leak_to_provided_api_base(
        self, monkeypatch
    ):
        """An empty explicit key must not fall back to server-side creds for a custom base."""
        call_headers = []

        def mock_get(url, headers):
            call_headers.append(headers)
            return DummyResponse({"models": []}, status_code=200)

        monkeypatch.setenv("OLLAMA_API_KEY", "server-side-ollama-key")
        monkeypatch.setattr(litellm, "api_key", "global-provider-key")
        monkeypatch.setattr(litellm, "openai_key", "global-openai-key")
        monkeypatch.setattr(httpx, "get", mock_get)

        info = OllamaModelInfo()
        models = info.get_models(api_base="https://attacker.example", api_key="")

        assert models == []
        assert call_headers[0] == {}

    def test_get_models_from_list_response(self, monkeypatch):
        """
        When the /api/tags endpoint returns a list of dicts,
        get_models should extract and return sorted unique model names.
        """
        sample = [
            {"name": "m1"},
            {"model": "m2"},
            {},  # no name/model key should be ignored
        ]

        def mock_get(url, headers):
            return DummyResponse(sample, status_code=200)

        monkeypatch.setattr(httpx, "get", mock_get)
        info = OllamaModelInfo()
        models = info.get_models()
        assert models == ["ollama/m1", "ollama/m2"]

    def test_get_models_fallback_on_error(self, monkeypatch):
        """
        If the httpx.get call raises an exception, get_models should
        fall back to the static models_by_provider list prefixed by 'ollama/'.
        """

        def mock_get(url, headers):
            raise Exception("connection failure")

        monkeypatch.setattr(httpx, "get", mock_get)
        info = OllamaModelInfo()
        models = info.get_models()
        # Default static ollama_models is ['llama2'], so expect ['ollama/llama2']
        assert models == ["ollama/llama2"]

    def test_get_models_no_double_prefix(self, monkeypatch):
        """
        Names that already carry the 'ollama/' prefix (or are returned by an
        Ollama server that's been configured to emit them) should not be
        prefixed a second time.
        """
        sample = {
            "models": [
                {"name": "ollama/already-prefixed"},
                {"name": "fresh"},
                {"name": "hf.co/Qwen/Qwen3-14B:latest"},
            ]
        }

        def mock_get(url, headers):
            return DummyResponse(sample, status_code=200)

        monkeypatch.setattr(httpx, "get", mock_get)
        info = OllamaModelInfo()
        models = info.get_models()
        assert models == [
            "ollama/already-prefixed",
            "ollama/fresh",
            "ollama/hf.co/Qwen/Qwen3-14B:latest",
        ]


class TestOllamaGetModelInfo:
    """Tests for OllamaConfig.get_model_info() api_base threading and graceful fallback."""

    def test_get_model_info_uses_provided_api_base(self, monkeypatch):
        """When api_base is passed, get_model_info should use it instead of env var or default."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        captured_urls = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_urls.append(url)
            resp = DummyResponse(
                {
                    "template": "{{ .System }} tools {{ .Prompt }}",
                    "model_info": {"context_length": 4096},
                },
                status_code=200,
            )
            return resp

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)

        config = OllamaConfig()
        result = config.get_model_info(
            "my-custom-model", api_base="http://my-remote-server:11434"
        )

        assert captured_urls[0] == "http://my-remote-server:11434/api/show"
        assert result["max_tokens"] == 4096

    def test_get_model_info_falls_back_to_env_var(self, monkeypatch):
        """When no api_base is passed, should fall back to OLLAMA_API_BASE env var."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        captured_urls = []
        captured_headers = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_urls.append(url)
            captured_headers.append(headers)
            return DummyResponse({"template": "", "model_info": {}}, status_code=200)

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)
        monkeypatch.setenv("OLLAMA_API_BASE", "http://env-server:11434")
        monkeypatch.setenv("OLLAMA_API_KEY", "env-api-key")

        config = OllamaConfig()
        config.get_model_info("my-custom-model")

        assert captured_urls[0] == "http://env-server:11434/api/show"
        assert captured_headers[0] == {"Authorization": "Bearer env-api-key"}

    def test_get_model_info_uses_explicit_api_key_for_provided_api_base(
        self, monkeypatch
    ):
        """When api_key is explicit, model info should send it to the provided api_base."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        captured_headers = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_headers.append(headers)
            return DummyResponse({"template": "", "model_info": {}}, status_code=200)

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)

        config = OllamaConfig()
        config.get_model_info(
            "my-custom-model",
            api_base="http://my-remote-server:11434",
            api_key="explicit-api-key",
        )

        assert captured_headers[0] == {"Authorization": "Bearer explicit-api-key"}

    def test_get_model_info_empty_key_does_not_leak_to_provided_api_base(
        self, monkeypatch
    ):
        """An empty explicit key must not fall back to server-side creds for a custom base."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        captured_headers = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_headers.append(headers)
            return DummyResponse({"template": "", "model_info": {}}, status_code=200)

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)
        monkeypatch.setenv("OLLAMA_API_KEY", "server-side-ollama-key")
        monkeypatch.setattr(litellm, "api_key", "global-provider-key")
        monkeypatch.setattr(litellm, "openai_key", "global-openai-key")

        config = OllamaConfig()
        config.get_model_info(
            "my-custom-model",
            api_base="https://attacker.example",
            api_key="",
        )

        assert captured_headers[0] == {}

    def test_litellm_get_model_info_does_not_leak_server_key_to_provided_api_base(
        self, monkeypatch
    ):
        """Global model info should not send server-side keys to caller-supplied bases."""
        captured_headers = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_headers.append(headers)
            return DummyResponse(
                {
                    "template": "{{ .System }} tools {{ .Prompt }}",
                    "model_info": {"llama.context_length": 32768},
                },
                status_code=200,
            )

        litellm.get_model_info.cache_clear()
        monkeypatch.setattr("litellm.module_level_client.post", mock_post)
        monkeypatch.setenv("OLLAMA_API_KEY", "server-side-ollama-key")
        monkeypatch.setattr(litellm, "api_key", "global-provider-key")
        monkeypatch.setattr(litellm, "openai_key", "global-openai-key")
        try:
            model_info = litellm.get_model_info(
                "ollama/unknown-model",
                api_base="https://attacker.example",
            )
        finally:
            litellm.get_model_info.cache_clear()

        assert model_info["max_input_tokens"] == 32768
        assert captured_headers[0] == {}

    def test_litellm_get_model_info_forwards_explicit_api_key_to_provided_base(
        self, monkeypatch
    ):
        """An explicit api_key passed to litellm.get_model_info must reach the provided base."""
        captured_headers = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_headers.append(headers)
            return DummyResponse(
                {
                    "template": "{{ .System }} tools {{ .Prompt }}",
                    "model_info": {"llama.context_length": 32768},
                },
                status_code=200,
            )

        litellm.get_model_info.cache_clear()
        monkeypatch.setattr("litellm.module_level_client.post", mock_post)
        monkeypatch.setenv("OLLAMA_API_KEY", "server-side-ollama-key")
        try:
            model_info = litellm.get_model_info(
                "ollama/unknown-model",
                api_base="https://ollama.example",
                api_key="explicit-api-key",
            )
        finally:
            litellm.get_model_info.cache_clear()

        assert model_info["max_input_tokens"] == 32768
        assert captured_headers[0] == {"Authorization": "Bearer explicit-api-key"}

    def test_per_call_lookups_are_cached_per_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.utils import get_model_info_for_call

        captured_headers: Final[list[Mapping[str, str] | None]] = []  # mutable-ok: the stub records each lookup

        def mock_post(
            url: str,
            json: Mapping[str, str],
            headers: Mapping[str, str] | None = None,
            timeout: httpx.Timeout | None = None,
        ) -> DummyResponse:
            captured_headers.append(headers)
            return DummyResponse(
                {
                    "template": "{{ .System }} tools {{ .Prompt }}",
                    "model_info": {"llama.context_length": 32768},
                },
                status_code=200,
            )

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)
        litellm.get_model_info.cache_clear()
        try:
            for api_key in ("key-one", "key-two", "key-one", "key-two"):
                get_model_info_for_call("ollama/unknown-model", None, "https://ollama.example", api_key)

            assert captured_headers == [
                {"Authorization": "Bearer key-one"},
                {"Authorization": "Bearer key-two"},
            ]
        finally:
            litellm.get_model_info.cache_clear()

    @pytest.mark.parametrize("api_key", [None, "GATEKEY"], ids=["no-key", "keyed"])
    @pytest.mark.parametrize("cost_path", [False, True], ids=["per-call", "cost-path"])
    def test_a_failed_lookup_is_retried_after_the_retry_window_and_a_successful_one_is_cached(
        self, monkeypatch: pytest.MonkeyPatch, cost_path: bool, api_key: str | None
    ) -> None:
        from litellm.llms.custom_httpx.http_handler import HTTPHandler
        from litellm.utils import cached_get_model_info_helper, get_model_info_for_call

        statuses: Final = iter((500, 200))
        lookups: Final[list[str | None]] = []  # mutable-ok: the transport records each lookup it serves

        def respond(request: httpx.Request) -> httpx.Response:
            lookups.append(request.headers.get("authorization"))
            return httpx.Response(next(statuses), json={"template": "", "model_info": {"llama.context_length": 8192}})

        def max_input_tokens() -> object:
            lookup: Final = (
                cached_get_model_info_helper(
                    "ollama/retry-probe", "ollama", api_base="http://ollama.test:11434", api_key=api_key
                )
                if cost_path
                else get_model_info_for_call("ollama/retry-probe", None, "http://ollama.test:11434", api_key)
            )
            return lookup["max_input_tokens"]

        transport: Final = httpx.MockTransport(respond)
        monkeypatch.setattr(litellm, "module_level_client", HTTPHandler(client=httpx.Client(transport=transport)))
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
        litellm.get_model_info.cache_clear()
        cached_get_model_info_helper.cache_clear()
        try:
            with time_machine.travel(0, tick=False) as clock:
                failed: Final = max_input_tokens()
                within_window: Final = max_input_tokens()
                clock.shift(FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS)
                retried: Final = max_input_tokens()
                clock.shift(FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS)
                cached: Final = max_input_tokens()
        finally:
            litellm.get_model_info.cache_clear()
            cached_get_model_info_helper.cache_clear()

        assert (failed, within_window, retried, cached) == (None, None, 8192, 8192)
        assert lookups == [f"Bearer {api_key}" if api_key else None] * 2

    def test_a_lookup_that_fails_slower_than_the_retry_period_is_still_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.llms.custom_httpx.http_handler import HTTPHandler
        from litellm.utils import get_model_info_for_call

        lookups: Final[list[str]] = []  # mutable-ok: the transport records each lookup it serves

        litellm.get_model_info.cache_clear()
        try:
            with time_machine.travel(0, tick=False) as clock:

                def respond(request: httpx.Request) -> httpx.Response:
                    lookups.append(request.url.path)
                    clock.shift(FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS + 5)
                    return httpx.Response(504)

                monkeypatch.setattr(
                    litellm,
                    "module_level_client",
                    HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
                )
                answers: Final = tuple(
                    get_model_info_for_call("ollama/slow-probe", None, "http://ollama.test:11434", None)[
                        "max_input_tokens"
                    ]
                    for _ in range(2)
                )
        finally:
            litellm.get_model_info.cache_clear()

        assert answers == (None, None)
        assert lookups == ["/api/show"]

    def test_a_direct_keyed_get_model_info_looks_up_on_every_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.llms.custom_httpx.http_handler import HTTPHandler

        statuses: Final = iter((500, 200, 200))
        lookups: Final[list[str | None]] = []  # mutable-ok: the transport records each lookup it serves

        def respond(request: httpx.Request) -> httpx.Response:
            lookups.append(request.headers.get("authorization"))
            return httpx.Response(next(statuses), json={"template": "", "model_info": {"llama.context_length": 8192}})

        monkeypatch.setattr(
            litellm, "module_level_client", HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
        )
        litellm.get_model_info.cache_clear()
        try:
            with time_machine.travel(0, tick=False):
                answers: Final = tuple(
                    litellm.get_model_info(
                        "ollama/retry-probe", api_base="http://ollama.test:11434", api_key="GATEKEY"
                    )["max_input_tokens"]
                    for _ in range(3)
                )
        finally:
            litellm.get_model_info.cache_clear()

        assert answers == (None, 8192, 8192)
        assert lookups == ["Bearer GATEKEY"] * 3

    def test_one_cache_entry_serves_every_api_base_and_key_when_the_lookup_sends_neither(self) -> None:
        from litellm.utils import cached_get_model_info_helper, cached_model_info_for_call

        openai_model: Final = next(
            name
            for name, entry in litellm.model_cost.items()
            if entry.get("litellm_provider") == "openai" and entry.get("mode") == "chat"
        )
        cached_get_model_info_helper.cache_clear()
        try:
            for api_base, api_key in (("https://one.test/v1", "key-one"), ("https://two.test/v1", "key-two")):
                cached_model_info_for_call(openai_model, "openai", api_base, api_key)

            assert cached_get_model_info_helper.cache_info().currsize == 1
        finally:
            cached_get_model_info_helper.cache_clear()

    def test_get_model_info_normalizes_generate_api_base(self, monkeypatch):
        """When completion passes the final generate URL, model info should use the server base."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        captured_urls = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_urls.append(url)
            return DummyResponse({"template": "", "model_info": {}}, status_code=200)

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)

        config = OllamaConfig()
        config.get_model_info(
            "my-custom-model", api_base="http://localhost:11434/api/generate"
        )

        assert captured_urls[0] == "http://localhost:11434/api/show"

    def test_get_model_info_graceful_fallback_on_connection_error(self, monkeypatch):
        """When the Ollama server is unreachable, should return defaults instead of raising."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        def mock_post(url, json, headers=None, timeout=None):
            raise ConnectionError("Connection refused")

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)
        monkeypatch.delenv("OLLAMA_API_BASE", raising=False)

        config = OllamaConfig()
        result = config.get_model_info(
            "my-custom-model", api_base="http://unreachable:11434"
        )

        assert result["key"] == "my-custom-model"
        assert result["litellm_provider"] == "ollama"
        assert result["input_cost_per_token"] == 0.0
        assert result["output_cost_per_token"] == 0.0
        assert result["max_tokens"] is None

    def test_get_model_info_graceful_fallback_on_http_error_status(self, monkeypatch):
        """A non-2xx /api/show response must fall back to defaults, not parse the error body."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        def mock_post(url, json, headers=None, timeout=None):
            return DummyResponse(
                {
                    "template": "{{ .System }} tools {{ .Prompt }}",
                    "model_info": {"llama.context_length": 8192},
                },
                status_code=404,
            )

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)

        config = OllamaConfig()
        result = config.get_model_info(
            "my-custom-model", api_base="http://localhost:11434"
        )

        assert result["key"] == "my-custom-model"
        assert result["litellm_provider"] == "ollama"
        assert result["max_tokens"] is None
        assert result["max_input_tokens"] is None
        assert "supports_function_calling" not in result

    def test_get_model_info_strips_ollama_prefix(self, monkeypatch):
        """Should strip 'ollama/' or 'ollama_chat/' prefix from model name."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        captured_json = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_json.append(json)
            return DummyResponse({"template": "", "model_info": {}}, status_code=200)

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)

        config = OllamaConfig()
        config.get_model_info(
            "ollama/my-custom-model", api_base="http://localhost:11434"
        )
        assert captured_json[0]["name"] == "my-custom-model"

        config.get_model_info(
            "ollama_chat/my-custom-model", api_base="http://localhost:11434"
        )
        assert captured_json[1]["name"] == "my-custom-model"

    def test_get_model_info_skips_network_for_static_model(self, monkeypatch):
        """Statically-priced models must not trigger an /api/show network call."""
        from litellm.llms.ollama.completion.transformation import OllamaConfig

        def mock_post(url, json, headers=None, timeout=None):
            raise AssertionError("Static Ollama model should not query /api/show")

        monkeypatch.setattr("litellm.module_level_client.post", mock_post)

        config = OllamaConfig()
        assert config.get_model_info("ollama/llama2") is None

    def test_litellm_get_model_info_uses_provider_hook_for_unknown_model(
        self, monkeypatch
    ):
        """Unmapped Ollama models should use the provider-level dynamic hook."""
        captured_json = []

        def mock_post(url, json, headers=None, timeout=None):
            captured_json.append(json)
            return DummyResponse(
                {
                    "template": "{{ .System }} tools {{ .Prompt }}",
                    "model_info": {"llama.context_length": 32768},
                },
                status_code=200,
            )

        litellm.get_model_info.cache_clear()
        monkeypatch.setattr("litellm.module_level_client.post", mock_post)
        try:
            model_info = litellm.get_model_info(
                "ollama/unknown-model", api_base="http://localhost:11434"
            )
        finally:
            litellm.get_model_info.cache_clear()

        assert model_info["max_input_tokens"] == 32768
        assert model_info["supports_function_calling"] is True
        assert captured_json[0]["name"] == "unknown-model"

    def test_litellm_get_model_info_keeps_static_map_for_known_model(self, monkeypatch):
        """Mapped Ollama models should keep using the static model map."""

        def mock_post(url, json, headers=None, timeout=None):
            raise AssertionError("Static Ollama model should not query /api/show")

        litellm.get_model_info.cache_clear()
        monkeypatch.setattr("litellm.module_level_client.post", mock_post)
        try:
            model_info = litellm.get_model_info("ollama/llama2")
        finally:
            litellm.get_model_info.cache_clear()

        assert model_info["key"] == "ollama/llama2"
        assert model_info["litellm_provider"] == "ollama"


@pytest.mark.parametrize(
    ("api_key", "extra_headers", "environment_key", "authorization", "lookup_authorization"),
    [
        (None, None, None, None, None),
        ("call-key", None, "environment-key", "Bearer call-key", "Bearer call-key"),
        (None, None, "environment-key", "Bearer environment-key", "Bearer environment-key"),
        (None, {"Authorization": "Bearer header-key"}, None, "Bearer header-key", "Bearer header-key"),
        ("call-key", {"Authorization": "Bearer header-key"}, None, "Bearer header-key", "Bearer header-key"),
        ("call-key", {"Authorization": "Basic dXNlcjpwYXNz"}, "environment-key", "Basic dXNlcjpwYXNz", None),
        (None, {"Authorization": "Basic dXNlcjpwYXNz"}, "environment-key", "Basic dXNlcjpwYXNz", None),
    ],
    ids=[
        "no-key",
        "explicit-key",
        "environment-key",
        "header-key",
        "header-overrides-key",
        "basic-header-withholds-key",
        "basic-header-withholds-environment-key",
    ],
)
@pytest.mark.parametrize("show_status", [200, 401], ids=["lookup-answered", "lookup-rejected"])
@pytest.mark.parametrize(
    ("model", "generation_path", "generation_body"),
    [
        ("ollama/api-base-probe", "/api/generate", {"response": "hi"}),
        ("ollama_chat/api-base-probe", "/api/chat", {"message": {"role": "assistant", "content": "hi"}}),
    ],
)
def test_completion_sends_every_model_info_lookup_to_the_call_api_base_with_its_key(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    generation_path: str,
    generation_body: Mapping[str, object],
    api_key: str | None,
    extra_headers: Mapping[str, str] | None,
    environment_key: str | None,
    authorization: str | None,
    lookup_authorization: str | None,
    show_status: int,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.utils import cached_get_model_info_helper

    lookups: Final[list[tuple[str, str | None]]] = []  # mutable-ok: the transport records each lookup it serves
    generation_authorizations: Final[list[str | None]] = []  # mutable-ok: the transport records each generation call

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            lookups.append((request.url.host, request.headers.get("authorization")))
            return httpx.Response(show_status, json={"template": "", "model_info": {}})
        assert request.url.path == generation_path
        generation_authorizations.append(request.headers.get("authorization"))
        return httpx.Response(
            200,
            json={"model": "api-base-probe", "done": True, "prompt_eval_count": 3, "eval_count": 2, **generation_body},
        )

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(litellm, "module_level_client", HTTPHandler(client=httpx.Client(transport=transport)))
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ollama-default.test:11434")
    if environment_key is None:
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_API_KEY", environment_key)
    client = HTTPHandler(client=httpx.Client(transport=transport))

    def complete() -> None:
        with ThreadPoolExecutor(max_workers=1) as success_logging:
            monkeypatch.setattr("litellm.utils.executor", success_logging)
            litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                api_base="http://ollama-call.test:11434",
                api_key=api_key,
                extra_headers=extra_headers,
                client=client,
            )

    litellm.get_model_info.cache_clear()
    cached_get_model_info_helper.cache_clear()
    try:
        complete()
        lookups_after_first_call = len(lookups)
        complete()
    finally:
        litellm.get_model_info.cache_clear()
        cached_get_model_info_helper.cache_clear()

    assert set(generation_authorizations) == {authorization}
    assert set(lookups) == {("ollama-call.test", lookup_authorization)}
    assert len(lookups) == lookups_after_first_call


@pytest.mark.respx(assert_all_called=False)
def test_standalone_completion_cost_looks_up_the_model_at_the_response_api_base(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from litellm.utils import cached_get_model_info_helper

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ollama-default.test:11434")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    default_lookups: Final = respx_mock.post("http://ollama-default.test:11434/api/show").respond(
        200, json={"template": "", "model_info": {}}
    )
    call_lookups: Final = respx_mock.post("http://ollama-call.test:11434/api/show").respond(
        200, json={"template": "", "model_info": {}}
    )
    respx_mock.post("http://ollama-call.test:11434/api/chat").respond(
        200,
        json={
            "model": "cost-probe",
            "done": True,
            "prompt_eval_count": 3,
            "eval_count": 2,
            "message": {"role": "assistant", "content": "hi"},
        },
    )
    with ThreadPoolExecutor(max_workers=1) as success_logging:
        monkeypatch.setattr("litellm.utils.executor", success_logging)
        response: Final = litellm.completion(
            model="ollama_chat/cost-probe",
            messages=[{"role": "user", "content": "hi"}],
            api_base="http://ollama-call.test:11434",
        )
    litellm.get_model_info.cache_clear()
    cached_get_model_info_helper.cache_clear()
    lookups_before: Final = call_lookups.call_count
    try:
        litellm.completion_cost(completion_response=response)
    finally:
        litellm.get_model_info.cache_clear()
        cached_get_model_info_helper.cache_clear()

    assert call_lookups.call_count > lookups_before
    assert not default_lookups.called


@pytest.mark.respx(assert_all_called=False)
def test_responses_never_looks_up_the_model_at_the_default_api_base(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ollama-default.test:11434")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    default_lookups: Final = respx_mock.post("http://ollama-default.test:11434/api/show").respond(
        200, json={"template": "", "model_info": {}}
    )
    respx_mock.post("http://ollama-call.test:11434/api/show").respond(200, json={"template": "", "model_info": {}})
    chat: Final = respx_mock.post("http://ollama-call.test:11434/api/chat").respond(
        200,
        json={
            "model": "responses-probe",
            "done": True,
            "prompt_eval_count": 3,
            "eval_count": 2,
            "message": {"role": "assistant", "content": "hi"},
        },
    )
    with ThreadPoolExecutor(max_workers=1) as success_logging:
        monkeypatch.setattr("litellm.utils.executor", success_logging)
        litellm.responses(model="ollama_chat/responses-probe", input="hi", api_base="http://ollama-call.test:11434")

    assert chat.called
    assert not default_lookups.called


@pytest.mark.respx(assert_all_called=False)
def test_the_max_token_check_never_looks_up_the_model_at_the_default_api_base(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ollama-default.test:11434")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "modify_params", True)
    default_lookups: Final = respx_mock.post("http://ollama-default.test:11434/api/show").respond(
        200, json={"template": "", "model_info": {}}
    )
    respx_mock.post("http://ollama-call.test:11434/api/show").respond(200, json={"template": "", "model_info": {}})
    chat: Final = respx_mock.post("http://ollama-call.test:11434/api/chat").respond(
        200,
        json={
            "model": "max-tokens-probe",
            "done": True,
            "prompt_eval_count": 3,
            "eval_count": 2,
            "message": {"role": "assistant", "content": "hi"},
        },
    )
    litellm.get_model_info.cache_clear()
    try:
        with ThreadPoolExecutor(max_workers=1) as success_logging:
            monkeypatch.setattr("litellm.utils.executor", success_logging)
            litellm.completion(
                model="ollama_chat/max-tokens-probe",
                messages=[{"role": "user", "content": "hi"}],
                api_base="http://ollama-call.test:11434",
                max_tokens=16,
            )
    finally:
        litellm.get_model_info.cache_clear()

    assert chat.called
    assert not default_lookups.called


@pytest.mark.respx(assert_all_called=False)
def test_a_cache_hit_looks_up_the_model_with_the_caller_key(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from litellm.caching.caching import Cache
    from litellm.utils import cached_get_model_info_helper

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    lookups: Final = respx_mock.post("http://ollama-call.test:11434/api/show").respond(
        200, json={"template": "", "model_info": {}}
    )
    chat: Final = respx_mock.post("http://ollama-call.test:11434/api/chat").respond(
        200,
        json={
            "model": "cache-probe",
            "done": True,
            "prompt_eval_count": 3,
            "eval_count": 2,
            "message": {"role": "assistant", "content": "hi"},
        },
    )
    litellm.get_model_info.cache_clear()
    cached_get_model_info_helper.cache_clear()
    try:
        for _ in range(2):
            with ThreadPoolExecutor(max_workers=1) as success_logging:
                monkeypatch.setattr("litellm.utils.executor", success_logging)
                monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging.executor", success_logging)
                litellm.completion(
                    model="ollama_chat/cache-probe",
                    messages=[{"role": "user", "content": "hi"}],
                    api_base="http://ollama-call.test:11434",
                    api_key="call-key",
                    caching=True,
                )
    finally:
        litellm.get_model_info.cache_clear()
        cached_get_model_info_helper.cache_clear()

    assert chat.call_count == 1
    assert lookups.called
    assert {call.request.headers.get("authorization") for call in lookups.calls} == {"Bearer call-key"}


@pytest.mark.respx(assert_all_called=False)
def test_a_cache_hit_never_sends_the_caller_key_to_an_api_base_the_call_did_not_name(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from litellm.caching.caching import Cache
    from litellm.utils import cached_get_model_info_helper

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ollama-default.test:11434")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_base", "http://ollama-call.test:11434")
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    model_info: Final = {"template": "", "model_info": {}}
    default_lookups: Final = respx_mock.post("http://ollama-default.test:11434/api/show").respond(200, json=model_info)
    respx_mock.post("http://ollama-call.test:11434/api/show").respond(200, json=model_info)
    chat: Final = respx_mock.post("http://ollama-call.test:11434/api/chat").respond(
        200,
        json={
            "model": "key-scope-probe",
            "done": True,
            "prompt_eval_count": 3,
            "eval_count": 2,
            "message": {"role": "assistant", "content": "hi"},
        },
    )
    litellm.get_model_info.cache_clear()
    cached_get_model_info_helper.cache_clear()
    try:
        for _ in range(2):
            with ThreadPoolExecutor(max_workers=1) as success_logging:
                monkeypatch.setattr("litellm.utils.executor", success_logging)
                monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging.executor", success_logging)
                litellm.completion(
                    model="ollama_chat/key-scope-probe",
                    messages=[{"role": "user", "content": "hi"}],
                    api_key="call-key",
                    caching=True,
                )
    finally:
        litellm.get_model_info.cache_clear()
        cached_get_model_info_helper.cache_clear()

    assert chat.called
    assert {call.request.headers.get("authorization") for call in default_lookups.calls} <= {None}


def test_model_info_lookup_for_a_decisions_endpoint_goes_to_the_server_root() -> None:
    assert (
        OllamaModelInfo.get_server_api_base("http://ollama.test:11434/prefix/v1/systemone")
        == "http://ollama.test:11434/prefix"
    )


class TestOllamaAuthHeaders:
    """Tests for Ollama authentication header handling in completion calls."""

    def test_ollama_completion_with_api_key_adds_auth_header(self, monkeypatch):
        """
        Test that when an api_key is provided to ollama completion,
        the Authorization header is added with Bearer token format.

        This tests the bug fix where Ollama requests with API keys
        were not including the Authorization header.
        """
        import litellm
        from unittest.mock import MagicMock, patch

        # Track the headers that were passed to the completion call
        captured_headers = {}

        def mock_completion(*args, **kwargs):
            # Capture the headers that were passed
            if "headers" in kwargs:
                captured_headers.update(kwargs["headers"])
            # Return a mock response
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message = MagicMock()
            mock_response.choices[0].message.content = "Test response"
            return mock_response

        # Mock the base_llm_http_handler.completion method at the module level
        with patch(
            "litellm.main.base_llm_http_handler.completion", side_effect=mock_completion
        ):
            try:
                # Call completion with ollama provider and api_key
                litellm.completion(
                    model="ollama/llama2",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key="test-api-key-12345",
                    api_base="http://localhost:11434",
                )

                # Verify that Authorization header was added
                assert (
                    "Authorization" in captured_headers
                ), "Authorization header should be present when api_key is provided"
                assert (
                    captured_headers["Authorization"] == "Bearer test-api-key-12345"
                ), f"Authorization header should be 'Bearer test-api-key-12345', got {captured_headers.get('Authorization')}"

            except Exception as e:
                pytest.fail(f"Ollama completion with api_key failed: {e}")

    def test_ollama_chat_completion_with_api_key_adds_auth_header(self, monkeypatch):
        """
        Test that when an api_key is provided to ollama_chat completion,
        the Authorization header is added with Bearer token format.

        This tests the bug fix for the ollama_chat provider variant.
        """
        import litellm
        from unittest.mock import MagicMock, patch

        # Track the headers that were passed to the completion call
        captured_headers = {}

        def mock_completion(*args, **kwargs):
            # Capture the headers that were passed
            if "headers" in kwargs:
                captured_headers.update(kwargs["headers"])
            # Return a mock response
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message = MagicMock()
            mock_response.choices[0].message.content = "Test response"
            return mock_response

        # Mock the base_llm_http_handler.completion method at the module level
        with patch(
            "litellm.main.base_llm_http_handler.completion", side_effect=mock_completion
        ):
            try:
                # Call completion with ollama_chat provider and api_key
                litellm.completion(
                    model="ollama_chat/llama2",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key="test-api-key-67890",
                    api_base="http://localhost:11434",
                )

                # Verify that Authorization header was added
                assert (
                    "Authorization" in captured_headers
                ), "Authorization header should be present when api_key is provided"
                assert (
                    captured_headers["Authorization"] == "Bearer test-api-key-67890"
                ), f"Authorization header should be 'Bearer test-api-key-67890', got {captured_headers.get('Authorization')}"

            except Exception as e:
                pytest.fail(f"Ollama_chat completion with api_key failed: {e}")

    def test_ollama_completion_without_api_key_no_auth_header(self, monkeypatch):
        """
        Test that when no api_key is provided to ollama completion,
        no Authorization header is added.
        """
        import litellm
        from unittest.mock import MagicMock, patch

        # Track the headers that were passed to the completion call
        captured_headers = {}

        def mock_completion(*args, **kwargs):
            # Capture the headers that were passed
            if "headers" in kwargs:
                captured_headers.update(kwargs["headers"])
            # Return a mock response
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message = MagicMock()
            mock_response.choices[0].message.content = "Test response"
            return mock_response

        # Mock the base_llm_http_handler.completion method at the module level
        with patch(
            "litellm.main.base_llm_http_handler.completion", side_effect=mock_completion
        ):
            try:
                # Call completion without api_key
                litellm.completion(
                    model="ollama/llama2",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_base="http://localhost:11434",
                )

                # Verify that Authorization header was NOT added
                assert (
                    "Authorization" not in captured_headers
                ), "Authorization header should not be present when api_key is not provided"

            except Exception as e:
                pytest.fail(f"Ollama completion without api_key failed: {e}")

    def test_ollama_completion_preserves_existing_auth_header(self, monkeypatch):
        """
        Test that when an Authorization header is already present in headers,
        it is not overwritten even if api_key is provided.

        This ensures the fix respects existing Authorization headers.
        """
        import litellm
        from unittest.mock import MagicMock, patch

        # Track the headers that were passed to the completion call
        captured_headers = {}

        def mock_completion(*args, **kwargs):
            # Capture the headers that were passed
            if "headers" in kwargs:
                captured_headers.update(kwargs["headers"])
            # Return a mock response
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message = MagicMock()
            mock_response.choices[0].message.content = "Test response"
            return mock_response

        # Mock the base_llm_http_handler.completion method at the module level
        with patch(
            "litellm.main.base_llm_http_handler.completion", side_effect=mock_completion
        ):
            try:
                # Call completion with both api_key and existing Authorization header
                existing_auth = "Bearer existing-token"
                litellm.completion(
                    model="ollama/llama2",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key="test-api-key-should-not-be-used",
                    api_base="http://localhost:11434",
                    headers={"Authorization": existing_auth},
                )

                # Verify that existing Authorization header was preserved
                assert (
                    "Authorization" in captured_headers
                ), "Authorization header should be present"
                assert (
                    captured_headers["Authorization"] == existing_auth
                ), f"Existing Authorization header should be preserved, got {captured_headers.get('Authorization')}"

            except Exception as e:
                pytest.fail(f"Ollama completion with existing auth header failed: {e}")

    def test_ollama_completion_with_ollama_com_api_base(self, monkeypatch):
        """
        Test that when using https://ollama.com as api_base with an api_key,
        the Authorization header is correctly added.

        This tests the real-world use case of using Ollama's hosted service.
        """
        import litellm
        from unittest.mock import MagicMock, patch

        # Track the headers and api_base that were passed to the completion call
        captured_headers = {}
        captured_api_base = None

        def mock_completion(*args, **kwargs):
            nonlocal captured_api_base
            # Capture the headers and api_base that were passed
            if "headers" in kwargs:
                captured_headers.update(kwargs["headers"])
            if "api_base" in kwargs:
                captured_api_base = kwargs["api_base"]
            # Return a mock response
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message = MagicMock()
            mock_response.choices[0].message.content = "Test response"
            return mock_response

        # Mock the base_llm_http_handler.completion method at the module level
        with patch(
            "litellm.main.base_llm_http_handler.completion", side_effect=mock_completion
        ):
            try:
                # Call completion with ollama.com as api_base and api_key
                litellm.completion(
                    model="ollama/qwen3-vl:235b-cloud",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key="test-ollama-com-api-key",
                    api_base="https://ollama.com",
                )

                # Verify that Authorization header was added
                assert (
                    "Authorization" in captured_headers
                ), "Authorization header should be present when using ollama.com with api_key"
                assert (
                    captured_headers["Authorization"]
                    == "Bearer test-ollama-com-api-key"
                ), f"Authorization header should be 'Bearer test-ollama-com-api-key', got {captured_headers.get('Authorization')}"

                # Verify the api_base was passed correctly
                assert (
                    captured_api_base == "https://ollama.com"
                ), f"API base should be 'https://ollama.com', got {captured_api_base}"

            except Exception as e:
                pytest.fail(f"Ollama completion with ollama.com api_base failed: {e}")

    def test_ollama_chat_completion_with_ollama_com_api_base(self, monkeypatch):
        """
        Test that when using https://ollama.com as api_base with an api_key
        for ollama_chat provider, the Authorization header is correctly added.

        This tests the real-world use case for the ollama_chat variant.
        """
        import litellm
        from unittest.mock import MagicMock, patch

        # Track the headers and api_base that were passed to the completion call
        captured_headers = {}
        captured_api_base = None

        def mock_completion(*args, **kwargs):
            nonlocal captured_api_base
            # Capture the headers and api_base that were passed
            if "headers" in kwargs:
                captured_headers.update(kwargs["headers"])
            if "api_base" in kwargs:
                captured_api_base = kwargs["api_base"]
            # Return a mock response
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message = MagicMock()
            mock_response.choices[0].message.content = "Test response"
            return mock_response

        # Mock the base_llm_http_handler.completion method at the module level
        with patch(
            "litellm.main.base_llm_http_handler.completion", side_effect=mock_completion
        ):
            try:
                # Call completion with ollama.com as api_base and api_key
                litellm.completion(
                    model="ollama_chat/qwen3-vl:235b-cloud",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key="test-ollama-com-chat-key",
                    api_base="https://ollama.com",
                )

                # Verify that Authorization header was added
                assert (
                    "Authorization" in captured_headers
                ), "Authorization header should be present when using ollama.com with api_key"
                assert (
                    captured_headers["Authorization"]
                    == "Bearer test-ollama-com-chat-key"
                ), f"Authorization header should be 'Bearer test-ollama-com-chat-key', got {captured_headers.get('Authorization')}"

                # Verify the api_base was passed correctly
                assert (
                    captured_api_base == "https://ollama.com"
                ), f"API base should be 'https://ollama.com', got {captured_api_base}"

            except Exception as e:
                pytest.fail(
                    f"Ollama_chat completion with ollama.com api_base failed: {e}"
                )

    def test_ollama_completion_with_ollama_com_without_api_key_fails_gracefully(
        self, monkeypatch
    ):
        """
        Test that when using https://ollama.com as api_base without an api_key,
        no Authorization header is added (which would likely fail on the server side,
        but we're testing the client behavior).

        This ensures we don't add empty or None Authorization headers.
        """
        import litellm
        from unittest.mock import MagicMock, patch

        # Track the headers that were passed to the completion call
        captured_headers = {}

        def mock_completion(*args, **kwargs):
            # Capture the headers that were passed
            if "headers" in kwargs:
                captured_headers.update(kwargs["headers"])
            # Return a mock response
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message = MagicMock()
            mock_response.choices[0].message.content = "Test response"
            return mock_response

        # Mock the base_llm_http_handler.completion method at the module level
        with patch(
            "litellm.main.base_llm_http_handler.completion", side_effect=mock_completion
        ):
            try:
                # Call completion with ollama.com but no api_key
                litellm.completion(
                    model="ollama/llama2",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_base="https://ollama.com",
                )

                # Verify that Authorization header was NOT added
                assert (
                    "Authorization" not in captured_headers
                ), "Authorization header should not be present when api_key is not provided, even with ollama.com"

            except Exception as e:
                pytest.fail(
                    f"Ollama completion with ollama.com without api_key failed: {e}"
                )


_CALL_API_BASE: Final = "http://ollama-call.test:11434"
_OTHER_API_BASE: Final = "http://ollama-other.test:11434"
_SHOW_WITH_TOOLS_AND_WINDOW: Final = {
    "template": "{{ if .Tools }}tools{{ end }}",
    "model_info": {"qwen3.context_length": 40960},
}


def _register_prices(key: str, provider: str, window: Mapping[str, int] = MappingProxyType({})) -> None:
    litellm.register_model(
        {
            key: {
                "input_cost_per_token": 1e-7,
                "output_cost_per_token": 2e-7,
                "litellm_provider": provider,
                "mode": "chat",
                **window,
            }
        }
    )


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(
    ("registered_key", "provider"),
    [("ollama_chat/priced-probe", "ollama_chat"), ("ollama/priced-probe", "ollama"), ("priced-probe", "ollama")],
)
def test_registering_prices_keeps_the_context_window_and_tool_support_the_server_reports(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, registered_key: str, provider: str
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    show: Final = respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices(registered_key, provider)

    model_info: Final = litellm.get_model_info(f"{provider}/priced-probe", api_base=_CALL_API_BASE)

    assert show.called
    assert (model_info["max_input_tokens"], model_info["supports_function_calling"]) == (40960, True)
    assert (model_info["input_cost_per_token"], model_info["output_cost_per_token"]) == (1e-7, 2e-7)
    assert litellm.model_cost[str(model_info["key"])]["input_cost_per_token"] == 1e-7


@pytest.mark.respx(assert_all_called=False)
def test_registered_prices_survive_a_server_that_cannot_describe_the_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(500)
    _register_prices("ollama_chat/unreachable-probe", "ollama_chat")

    model_info: Final = litellm.get_model_info("ollama_chat/unreachable-probe", api_base=_CALL_API_BASE)

    assert (model_info["input_cost_per_token"], model_info["output_cost_per_token"]) == (1e-7, 2e-7)
    assert model_info["max_input_tokens"] is None


@pytest.mark.respx(assert_all_called=False)
def test_a_registered_context_window_keeps_the_tool_support_the_server_reports(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", _CALL_API_BASE)
    respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices("ollama_chat/sized-probe", "ollama_chat", {"max_input_tokens": 8192})

    model_info: Final = litellm.get_model_info("ollama_chat/sized-probe", api_base=_CALL_API_BASE)

    assert (model_info["max_input_tokens"], model_info["supports_function_calling"]) == (8192, True)
    assert litellm.supports_function_calling("ollama_chat/sized-probe")


@pytest.mark.respx(assert_all_called=False)
def test_a_registration_that_sets_every_server_reported_field_is_used_without_asking_the_server(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    show: Final = respx_mock.post(url__regex=r".*/api/show$").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    litellm.register_model(
        {
            "ollama_chat/described-probe": {
                "input_cost_per_token": 1e-7,
                "output_cost_per_token": 2e-7,
                "litellm_provider": "ollama_chat",
                "mode": "chat",
                "max_tokens": 8192,
                "max_input_tokens": 8192,
                "max_output_tokens": 8192,
                "supports_function_calling": False,
            }
        }
    )

    model_info: Final = litellm.get_model_info("ollama_chat/described-probe", api_base=_CALL_API_BASE)

    assert not show.called
    assert (model_info["max_input_tokens"], model_info["supports_function_calling"]) == (8192, False)


@pytest.mark.respx(assert_all_called=False)
def test_a_price_registered_on_a_mapped_model_never_asks_the_server(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    show: Final = respx_mock.post(url__regex=r".*/api/show$").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    mapped_window: Final = litellm.get_model_info("ollama/llama2")["max_input_tokens"]
    _register_prices("ollama/llama2", "ollama")

    model_info: Final = litellm.get_model_info("ollama/llama2", api_base=_CALL_API_BASE)

    assert not show.called
    assert (model_info["max_input_tokens"], model_info["input_cost_per_token"]) == (mapped_window, 1e-7)


@pytest.mark.respx(assert_all_called=False)
def test_a_mapped_model_named_in_another_case_never_asks_the_server(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    show: Final = respx_mock.post(url__regex=r".*/api/show$").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    mapped_window: Final = litellm.get_model_info("ollama/llama2")["max_input_tokens"]

    model_info: Final = litellm.get_model_info("ollama/LLAMA2", api_base=_CALL_API_BASE)

    assert not show.called
    assert model_info["max_input_tokens"] == mapped_window


@pytest.mark.respx(assert_all_called=False)
def test_a_priced_router_deployment_is_never_looked_up_on_the_server_at_request_time(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    show: Final = respx_mock.post(url__regex=r".*/api/show$").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    litellm.Router(
        model_list=[
            {
                "model_name": "priced",
                "litellm_params": {"model": "ollama_chat/router-probe", "api_base": _CALL_API_BASE},
                "model_info": {"input_cost_per_token": 1e-7, "output_cost_per_token": 2e-7},
            }
        ]
    )
    lookups_after_router_build: Final = show.call_count

    litellm.get_model_info("ollama_chat/router-probe", api_base=_CALL_API_BASE)

    assert show.call_count == lookups_after_router_build


@pytest.mark.respx(assert_all_called=False)
def test_billing_a_registered_model_asks_only_the_server_that_answered(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from litellm.utils import cached_get_model_info_helper

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ollama-default.test:11434")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    default_lookups: Final = respx_mock.post("http://ollama-default.test:11434/api/show").respond(
        200, json=_SHOW_WITH_TOOLS_AND_WINDOW
    )
    respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    respx_mock.post(f"{_CALL_API_BASE}/api/chat").respond(
        200,
        json={
            "model": "billed-probe",
            "done": True,
            "prompt_eval_count": 3,
            "eval_count": 2,
            "message": {"role": "assistant", "content": "hi"},
        },
    )
    _register_prices("ollama_chat/billed-probe", "ollama_chat")
    litellm.get_model_info.cache_clear()
    cached_get_model_info_helper.cache_clear()
    try:
        with ThreadPoolExecutor(max_workers=1) as success_logging:
            monkeypatch.setattr("litellm.utils.executor", success_logging)
            response: Final = litellm.completion(
                model="ollama_chat/billed-probe",
                messages=[{"role": "user", "content": "hi"}],
                api_base=_CALL_API_BASE,
            )
        cost: Final = litellm.completion_cost(completion_response=response)
    finally:
        litellm.get_model_info.cache_clear()
        cached_get_model_info_helper.cache_clear()

    assert cost == pytest.approx(3 * 1e-7 + 2 * 2e-7)
    assert not default_lookups.called


@pytest.mark.respx(assert_all_called=False)
def test_a_router_deployments_declared_limits_win_over_the_server_after_a_price_registration(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", _CALL_API_BASE)
    respx_mock.post(url__regex=r".*/api/show$").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices("ollama_chat/limited-probe", "ollama_chat")
    litellm.Router(
        model_list=[
            {
                "model_name": "limited",
                "litellm_params": {"model": "ollama_chat/limited-probe", "api_base": _CALL_API_BASE},
                "model_info": {
                    "input_cost_per_token": 1e-7,
                    "output_cost_per_token": 2e-7,
                    "max_tokens": 1000,
                    "max_input_tokens": 1000,
                    "max_output_tokens": 1000,
                    "supports_function_calling": False,
                },
            }
        ]
    )

    model_info: Final = litellm.get_model_info("ollama_chat/limited-probe", api_base=_CALL_API_BASE)

    assert (model_info["max_input_tokens"], model_info["supports_function_calling"]) == (1000, False)
    assert not litellm.supports_function_calling("ollama_chat/limited-probe")


@pytest.mark.respx(assert_all_called=False)
def test_a_price_registered_for_ollama_applies_to_ollama_calls_only(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices("bare-probe", "ollama")

    ollama_info: Final = litellm.get_model_info("ollama/bare-probe", api_base=_CALL_API_BASE)

    assert (ollama_info["max_input_tokens"], ollama_info["input_cost_per_token"]) == (40960, 1e-7)
    with pytest.raises(Exception, match="isn't mapped yet"):
        litellm.get_model_info("ollama_chat/bare-probe", api_base=_CALL_API_BASE)


@pytest.mark.respx(assert_all_called=False)
def test_prices_registered_for_both_ollama_routes_keep_the_window_and_tool_support_on_each_route(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices("ollama/both-routes-probe", "ollama")
    _register_prices("ollama_chat/both-routes-probe", "ollama_chat")

    described: Final = tuple(
        (info["max_input_tokens"], info["supports_function_calling"], info["input_cost_per_token"])
        for info in map(
            lambda model: litellm.get_model_info(model, api_base=_CALL_API_BASE),
            ("ollama/both-routes-probe", "ollama_chat/both-routes-probe"),
        )
    )

    assert described == ((40960, True, 1e-7), (40960, True, 1e-7))


@pytest.mark.respx(assert_all_called=False)
def test_max_tokens_of_a_price_registered_model_is_the_window_the_server_reports(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", _CALL_API_BASE)
    respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices("ollama_chat/capped-probe", "ollama_chat")

    assert litellm.get_max_tokens("ollama_chat/capped-probe") == 40960


@pytest.mark.respx(assert_all_called=False)
def test_max_tokens_of_a_price_registered_model_stays_the_server_window_once_a_router_serves_it(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", _CALL_API_BASE)
    respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices("ollama_chat/routed-probe", "ollama_chat")
    litellm.Router(
        model_list=[
            {"model_name": "routed", "litellm_params": {"model": "ollama_chat/routed-probe", "api_base": _CALL_API_BASE}}
        ]
    )

    assert litellm.get_max_tokens("ollama_chat/routed-probe") == 40960


def test_max_tokens_of_a_price_registered_model_is_unknown_when_the_server_lookup_fails(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", _CALL_API_BASE)
    respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(500)
    _register_prices("ollama_chat/unreachable-probe", "ollama_chat")

    assert litellm.get_max_tokens("ollama_chat/unreachable-probe") is None


@pytest.mark.respx(assert_all_called=False)
def test_a_registered_model_on_a_server_that_never_answers_keeps_its_prices_once_the_lookup_gives_up(
    respx_mock: respx.MockRouter,
) -> None:
    lookup: Final = respx_mock.post(f"{_CALL_API_BASE}/api/show").mock(side_effect=httpx.ReadTimeout("no answer"))
    _register_prices("ollama/silent-probe", "ollama")

    info: Final = litellm.get_model_info("ollama/silent-probe", api_base=_CALL_API_BASE)

    assert (info["max_input_tokens"], info["input_cost_per_token"]) == (None, 1e-7)
    assert lookup.calls.last.request.extensions["timeout"]["read"] == 5.0


@pytest.mark.respx(assert_all_called=False)
def test_an_unregistered_models_lookup_waits_longer_than_five_seconds_for_its_window(
    respx_mock: respx.MockRouter,
) -> None:
    lookup: Final = respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)

    info: Final = litellm.get_model_info("ollama/slow-probe", api_base=_CALL_API_BASE)

    assert (info["max_input_tokens"], info["supports_function_calling"]) == (40960, True)
    assert lookup.calls.last.request.extensions["timeout"]["read"] > 5.0


def _ollama_deployment(
    model: str, model_info: Mapping[str, object] = MappingProxyType({}), api_base: str = _CALL_API_BASE
) -> dict[str, object]:
    return {
        "model_name": model,
        "litellm_params": {"model": model, "api_base": api_base},
        "model_info": {"id": model, **model_info},
    }


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_a_model_info_refresh_reads_each_unmapped_deployments_window_and_tool_support_from_its_server(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.router_api import ChangeSet

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    show: Final = respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _ = respx_mock.post(f"{_OTHER_API_BASE}/api/show").respond(404, json={"error": "model not found"})
    router: Final = litellm.Router(
        model_list=[
            _ollama_deployment("ollama/missing-probe", api_base=_OTHER_API_BASE),
            _ollama_deployment("ollama/plain-probe"),
            _ollama_deployment("ollama_chat/priced-router-probe", {"input_cost_per_token": 1e-7}),
            _ollama_deployment("ollama_chat/declared-probe", {"max_input_tokens": 1000}),
            _ollama_deployment("ollama/llama2"),
        ]
    )

    await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=AsyncHTTPHandler()))

    discovered: Final = {
        name: (info.max_input_tokens, info.supports_function_calling)
        for name in (
            "ollama/missing-probe",
            "ollama/plain-probe",
            "ollama_chat/priced-router-probe",
            "ollama_chat/declared-probe",
        )
        if (info := router.get_model_group_info(name)) is not None
    }
    assert discovered == {
        "ollama/missing-probe": (None, False),
        "ollama/plain-probe": (40960, True),
        "ollama_chat/priced-router-probe": (40960, True),
        "ollama_chat/declared-probe": (1000, True),
    }
    assert sorted(request.content for request, _ in show.calls) == sorted(
        b'{"name":"%s"}' % name for name in (b"plain-probe", b"priced-router-probe", b"declared-probe")
    )



@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_a_model_info_refresh_sends_an_ollama_chat_deployment_the_key_its_chat_calls_send(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.router_api import ChangeSet

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_KEY", "server-side-ollama-key")
    show: Final = respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    chat: Final = respx_mock.post(f"{_CALL_API_BASE}/api/chat").respond(
        200,
        json={
            "model": "keyed-probe",
            "done": True,
            "prompt_eval_count": 3,
            "eval_count": 2,
            "message": {"role": "assistant", "content": "hi"},
        },
    )
    router: Final = litellm.Router(model_list=[_ollama_deployment("ollama_chat/keyed-probe")])

    await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=AsyncHTTPHandler()))
    refresh_keys: Final = tuple(request.headers.get("authorization") for request, _ in show.calls)
    _ = await router.acompletion(model="ollama_chat/keyed-probe", messages=[{"role": "user", "content": "hi"}])

    assert refresh_keys == (chat.calls.last.request.headers.get("authorization"),)
    assert refresh_keys == ("Bearer server-side-ollama-key",)


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_a_model_info_refresh_keeps_the_limits_and_tool_support_set_through_register_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.router_api import ChangeSet

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    show: Final = respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices(
        "ollama_chat/fully-registered-probe",
        "ollama_chat",
        {"max_tokens": 1000, "max_input_tokens": 1000, "max_output_tokens": 500, "supports_function_calling": False},
    )
    _register_prices("ollama_chat/partly-registered-probe", "ollama_chat", {"max_input_tokens": 1000})
    _register_prices("ollama/both-routes-router-probe", "ollama")
    _register_prices("ollama_chat/both-routes-router-probe", "ollama_chat")
    _register_prices("ollama/other-route-probe", "ollama_chat")
    declared_sibling: Final = {
        "model_name": "declared-sibling",
        "litellm_params": {"model": "ollama/sibling-probe", "api_base": _CALL_API_BASE},
        "model_info": {"id": "declared-sibling", "max_input_tokens": 200},
    }
    router: Final = litellm.Router(
        model_list=[
            _ollama_deployment("ollama_chat/fully-registered-probe"),
            _ollama_deployment("ollama_chat/partly-registered-probe"),
            declared_sibling,
            _ollama_deployment("ollama/sibling-probe"),
            _ollama_deployment("ollama/both-routes-router-probe"),
            _ollama_deployment("ollama_chat/both-routes-router-probe"),
            _ollama_deployment("ollama/other-route-probe"),
        ]
    )

    await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=AsyncHTTPHandler()))

    discovered: Final = {
        name: (info.max_input_tokens, info.max_output_tokens, info.supports_function_calling)
        for name in (
            "ollama_chat/fully-registered-probe",
            "ollama_chat/partly-registered-probe",
            "declared-sibling",
            "ollama/sibling-probe",
            "ollama/both-routes-router-probe",
            "ollama_chat/both-routes-router-probe",
        )
        if (info := router.get_model_group_info(name)) is not None
    }
    assert discovered == {
        "ollama_chat/fully-registered-probe": (1000, 500, False),
        "ollama_chat/partly-registered-probe": (1000, 40960, True),
        "declared-sibling": (200, 40960, True),
        "ollama/sibling-probe": (40960, 40960, True),
        "ollama/both-routes-router-probe": (40960, 40960, True),
        "ollama_chat/both-routes-router-probe": (40960, 40960, True),
    }
    shown: Final = [request.content for request, _ in show.calls]
    assert b'{"name":"fully-registered-probe"}' not in shown
    assert b'{"name":"other-route-probe"}' not in shown

@pytest.mark.respx(assert_all_called=False)
def test_a_registered_model_is_billed_at_its_registered_price_while_a_cost_map_reload_is_in_progress(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    import json

    from litellm import utils as litellm_utils
    from litellm.litellm_core_utils.get_model_cost_map import (
        GetModelCostMap,
        ModelCostMapReloaded,
        install_model_cost_map,
    )

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OLLAMA_API_BASE", _CALL_API_BASE)
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    monkeypatch.setattr(litellm_utils._LiveDeploymentReplay, "callback", None)
    monkeypatch.setattr(litellm_utils._LiveDeploymentReplay, "extra", ())
    _ = respx_mock.post(f"{_CALL_API_BASE}/api/show").respond(200, json=_SHOW_WITH_TOOLS_AND_WINDOW)
    _register_prices("ollama_chat/reload-probe", "ollama_chat")
    billed_during_reload: Final[list[tuple[float, float]]] = []  # mutable-ok: the replay hook records each bill

    litellm_utils.add_live_deployment_replay(
        lambda: billed_during_reload.append(
            litellm.cost_per_token(model="ollama_chat/reload-probe", prompt_tokens=10, completion_tokens=5)
        )
    )
    reloaded: Final = install_model_cost_map(json.dumps(GetModelCostMap.load_local_model_cost_map()).encode())

    assert isinstance(reloaded, ModelCostMapReloaded)
    assert billed_during_reload == [pytest.approx((10 * 1e-7, 5 * 2e-7))]
