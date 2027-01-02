import base64
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from typing import Final
from unittest.mock import Mock, patch

import httpx
import pytest
import respx

import litellm
from litellm._logging import redact_internal_details_from_client_message
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.secret_managers.main import (
    _cached_azure_oidc_token_provider,
    async_get_secret_str_with_env_fallback,
    get_secret,
    get_secret_str_with_env_fallback,
    normalize_nonempty_secret_str,
    oidc_reference_kind,
    read_secret_from_manager,
    resolve_local_oidc_reference,
    secret_manager_would_be_consulted,
)
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

# Set up logging for debugging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


# Mock HTTPHandler and oidc_cache
class MockHTTPHandler:
    def __init__(self, timeout):
        self.timeout = timeout
        self.status_code = 200
        self.text = "mocked_token"
        self.json_data = {"value": "mocked_token"}

    def get(self, url, params=None, headers=None, timeout=None):
        # Store params for audience verification
        self.last_params = params
        logger.debug(
            f"MockHTTPHandler.get called with url={url}, params={params}, headers={headers}"
        )
        mock_response = Mock()
        mock_response.status_code = self.status_code
        mock_response.text = self.text
        mock_response.json.return_value = self.json_data
        return mock_response

    def close(self):
        pass


@pytest.fixture
def mock_oidc_cache():
    cache = Mock()
    cache.get_cache.return_value = None
    cache.set_cache = Mock()
    return cache


@pytest.fixture
def mock_env():
    with patch.dict(os.environ, {}, clear=True):
        yield os.environ


def test_oidc_google_success():
    """Test Google OIDC token fetch with mocked handler (no real network calls)."""
    secret_name = "oidc/google/[invalid url, do not cite]"
    mock_handler = MockHTTPHandler(timeout=600.0)
    mock_get_http_handler = Mock(return_value=mock_handler)
    mock_oidc_cache = Mock()
    mock_oidc_cache.get_cache.return_value = None

    with patch("litellm.secret_managers.main.oidc_cache", mock_oidc_cache):
        with patch(
            "litellm.secret_managers.main._get_oidc_http_handler",
            mock_get_http_handler,
        ):
            with patch(
                "litellm.secret_managers.main.HTTPHandler",
                side_effect=lambda timeout=None: mock_handler,
            ):
                result = get_secret(secret_name)

    assert result == "mocked_token"
    assert mock_handler.last_params == {"audience": "[invalid url, do not cite]"}
    mock_oidc_cache.set_cache.assert_called_once_with(
        key=secret_name, value="mocked_token", ttl=3540
    )


def test_oidc_google_cached():
    """Test Google OIDC uses cache and does not call HTTP (no real network calls)."""
    secret_name = "oidc/google/[invalid url, do not cite]"
    mock_get_http_handler = Mock()
    mock_oidc_cache = Mock()
    mock_oidc_cache.get_cache.return_value = "cached_token"

    with patch("litellm.secret_managers.main.oidc_cache", mock_oidc_cache):
        with patch(
            "litellm.secret_managers.main._get_oidc_http_handler",
            mock_get_http_handler,
        ):
            with patch(
                "litellm.secret_managers.main.HTTPHandler",
                Mock(side_effect=AssertionError("HTTPHandler should not be used")),
            ):
                result = get_secret(secret_name)

    assert result == "cached_token", f"Expected cached token, got {result}"
    mock_oidc_cache.get_cache.assert_called_with(key=secret_name)
    mock_get_http_handler.assert_not_called()


def _jwt_with_exp(exp: int) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "RS256"}).encode()).rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).rstrip(b"=").decode()
    return f"{header}.{payload}.signature"


def test_oidc_google_cache_ttl_capped_by_token_exp():
    """A token the metadata server returns near its expiry must not be cached past
    its exp claim; the cached-entry TTL is exp - now - 60s, not the 59m default."""
    secret_name = "oidc/google/https://example.com/api"
    mock_handler = MockHTTPHandler(timeout=600.0)
    mock_handler.text = _jwt_with_exp(int(time.time()) + 300)
    mock_get_http_handler = Mock(return_value=mock_handler)
    mock_oidc_cache = Mock()
    mock_oidc_cache.get_cache.return_value = None

    with patch("litellm.secret_managers.main.oidc_cache", mock_oidc_cache):
        with patch(
            "litellm.secret_managers.main._get_oidc_http_handler",
            mock_get_http_handler,
        ):
            result = get_secret(secret_name)

    assert result == mock_handler.text
    mock_oidc_cache.set_cache.assert_called_once()
    ttl = mock_oidc_cache.set_cache.call_args.kwargs["ttl"]
    assert 0 < ttl <= 240


def test_oidc_google_expired_token_not_cached():
    """An already-expired token is returned (STS gives the authoritative error) but
    never cached, so the next call fetches a fresh token instead of replaying it."""
    secret_name = "oidc/google/https://example.com/api"
    mock_handler = MockHTTPHandler(timeout=600.0)
    mock_handler.text = _jwt_with_exp(int(time.time()) - 10)
    mock_get_http_handler = Mock(return_value=mock_handler)
    mock_oidc_cache = Mock()
    mock_oidc_cache.get_cache.return_value = None

    with patch("litellm.secret_managers.main.oidc_cache", mock_oidc_cache):
        with patch(
            "litellm.secret_managers.main._get_oidc_http_handler",
            mock_get_http_handler,
        ):
            result = get_secret(secret_name)

    assert result == mock_handler.text
    mock_oidc_cache.set_cache.assert_not_called()


def test_oidc_google_long_lived_token_still_capped_at_default_ttl():
    """A token expiring far in the future must not extend the cache past the
    59m policy ceiling; exp only ever shortens the TTL."""
    secret_name = "oidc/google/https://example.com/api"
    mock_handler = MockHTTPHandler(timeout=600.0)
    mock_handler.text = _jwt_with_exp(int(time.time()) + 7200)
    mock_get_http_handler = Mock(return_value=mock_handler)
    mock_oidc_cache = Mock()
    mock_oidc_cache.get_cache.return_value = None

    with patch("litellm.secret_managers.main.oidc_cache", mock_oidc_cache):
        with patch(
            "litellm.secret_managers.main._get_oidc_http_handler",
            mock_get_http_handler,
        ):
            result = get_secret(secret_name)

    assert result == mock_handler.text
    mock_oidc_cache.set_cache.assert_called_once_with(
        key=secret_name, value=mock_handler.text, ttl=3540
    )


def test_oidc_google_non_jwt_token_keeps_default_ttl():
    """A token without a readable exp claim falls back to the 59m default TTL."""
    secret_name = "oidc/google/https://example.com/api"
    mock_handler = MockHTTPHandler(timeout=600.0)
    mock_get_http_handler = Mock(return_value=mock_handler)
    mock_oidc_cache = Mock()
    mock_oidc_cache.get_cache.return_value = None

    with patch("litellm.secret_managers.main.oidc_cache", mock_oidc_cache):
        with patch(
            "litellm.secret_managers.main._get_oidc_http_handler",
            mock_get_http_handler,
        ):
            result = get_secret(secret_name)

    assert result == "mocked_token"
    mock_oidc_cache.set_cache.assert_called_once_with(
        key=secret_name, value="mocked_token", ttl=3540
    )


def test_oidc_google_failure():
    """Test Google OIDC raises when provider returns error (no real network calls)."""
    secret_name = "oidc/google/https://example.com/api"
    mock_handler = MockHTTPHandler(timeout=600.0)
    mock_handler.status_code = 400
    mock_get_http_handler = Mock(return_value=mock_handler)
    mock_oidc_cache = Mock()
    mock_oidc_cache.get_cache.return_value = None

    with patch("litellm.secret_managers.main.oidc_cache", mock_oidc_cache):
        with patch(
            "litellm.secret_managers.main._get_oidc_http_handler",
            mock_get_http_handler,
        ):
            with patch(
                "litellm.secret_managers.main.HTTPHandler",
                side_effect=lambda timeout=None: mock_handler,
            ):
                with pytest.raises(ValueError, match="Google OIDC provider failed"):
                    get_secret(secret_name)



def test_oidc_google_fetches_the_token_from_the_metadata_host_gce_metadata_host_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GCE_METADATA_HOST", "127.0.0.1:8930")
    audience: Final = f"https://vllm.example.test/{uuid.uuid4().hex}"

    with respx.mock(assert_all_called=True) as metadata:
        metadata.get(
            "http://127.0.0.1:8930/computeMetadata/v1/instance/service-accounts/default/identity",
            params={"audience": audience},
            headers={"Metadata-Flavor": "Google"},
        ).respond(200, text="metadata-host-token")
        token: Final = get_secret(f"oidc/google/{audience}")

    assert token == "metadata-host-token"

def test_oidc_google_secret_outside_a_model_api_key_keeps_its_metadata_wait_when_gce_metadata_timeout_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GCE_METADATA_TIMEOUT", "1")
    audience: Final = f"https://sts.example.test/{uuid.uuid4().hex}"

    with respx.mock(assert_all_called=True) as metadata:
        identity: Final = metadata.get(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity",
            params={"audience": audience},
        ).respond(200, text="web-identity-token")
        token: Final = get_secret(f"oidc/google/{audience}")
        waits: Final = identity.calls.last.request.extensions["timeout"]

    assert token == "web-identity-token"
    assert waits == {"connect": 5.0, "read": 600.0, "write": 600.0, "pool": 600.0}


def test_oidc_circleci_success(monkeypatch):
    monkeypatch.setenv("CIRCLE_OIDC_TOKEN", "circleci_token")

    secret_name = "oidc/circleci/test-audience"
    result = get_secret(secret_name)

    assert result == "circleci_token"


def test_oidc_circleci_v2_returns_the_environment_token(monkeypatch: pytest.MonkeyPatch) -> None:
    token: Final = "circleci-v2-token"
    monkeypatch.setenv("CIRCLE_OIDC_TOKEN_V2", token)

    assert get_secret("oidc/circleci_v2/test-audience") == token


def test_oidc_circleci_failure(monkeypatch):
    monkeypatch.delenv("CIRCLE_OIDC_TOKEN", raising=False)
    secret_name = "oidc/circleci/test-audience"

    with pytest.raises(ValueError, match="CIRCLE_OIDC_TOKEN not found in environment"):
        get_secret(secret_name)


@patch("litellm.secret_managers.main.oidc_cache")
@patch("litellm.secret_managers.main._get_oidc_http_handler")
def test_oidc_github_success(mock_get_http_handler, mock_oidc_cache, mock_env):
    mock_env["ACTIONS_ID_TOKEN_REQUEST_URL"] = "https://github.com/token"
    mock_env["ACTIONS_ID_TOKEN_REQUEST_TOKEN"] = "github_token"
    mock_oidc_cache.get_cache.return_value = None
    mock_handler = MockHTTPHandler(timeout=600.0)
    mock_get_http_handler.return_value = mock_handler

    secret_name = "oidc/github/github-audience"
    result = get_secret(secret_name)

    assert result == "mocked_token", f"Expected token 'mocked_token', got {result}"
    assert mock_handler.last_params == {"audience": "github-audience"}
    logger.debug(f"set_cache call args: {mock_oidc_cache.set_cache.call_args}")
    mock_oidc_cache.set_cache.assert_called_once()
    mock_oidc_cache.set_cache.assert_called_with(
        key=secret_name, value="mocked_token", ttl=295
    )


def test_oidc_github_missing_env():
    secret_name = "oidc/github/github-audience"

    with pytest.raises(
        ValueError,
        match="ACTIONS_ID_TOKEN_REQUEST_URL or ACTIONS_ID_TOKEN_REQUEST_TOKEN not found in environment",
    ):
        get_secret(secret_name)


def test_oidc_azure_file_success(mock_env, tmp_path):
    token_file = tmp_path / "token.txt"
    token_file.write_text("azure_token")
    mock_env["AZURE_FEDERATED_TOKEN_FILE"] = str(token_file)

    secret_name = "oidc/azure/azure-audience"
    result = get_secret(secret_name)

    assert result == "azure_token"


@patch("litellm.secret_managers.main.get_azure_ad_token_provider")
def test_oidc_azure_ad_token_success(mock_get_azure_ad_token_provider, monkeypatch):
    # Force-unset so we always hit the Azure AD token provider path (CI may set AZURE_FEDERATED_TOKEN_FILE)
    monkeypatch.delenv("AZURE_FEDERATED_TOKEN_FILE", raising=False)

    # Mock the token provider function that gets returned and called
    mock_token_provider = Mock(return_value="azure_ad_token")
    mock_get_azure_ad_token_provider.return_value = mock_token_provider

    # Also mock the Azure Identity SDK to prevent any real Azure calls
    with patch("azure.identity.get_bearer_token_provider") as mock_bearer:
        mock_bearer.return_value = mock_token_provider

        secret_name = "oidc/azure/api://azure-audience"
        result = get_secret(secret_name)

        assert result == "azure_ad_token"
        mock_get_azure_ad_token_provider.assert_called_once_with(
            azure_scope="api://azure-audience"
        )
        mock_token_provider.assert_called_once_with()


def test_concurrent_azure_oidc_reads_build_one_token_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_FEDERATED_TOKEN_FILE", raising=False)
    callers: Final = 8
    start: Final = threading.Barrier(callers)
    builds: Final = SimpleQueue[str | None]()
    everyone_building: Final = threading.Event()
    release: Final = threading.Event()

    def held_build(azure_scope: str | None = None) -> Callable[[], str]:
        builds.put(azure_scope)
        if builds.qsize() >= callers:
            everyone_building.set()
        release.wait(5)
        return lambda: "identity-token"

    def read() -> str | None:
        start.wait(5)
        return get_secret("oidc/azure/api://concurrent-audience")

    _cached_azure_oidc_token_provider.cache_clear()
    with (
        patch("litellm.secret_managers.main.get_azure_ad_token_provider", side_effect=held_build),
        ThreadPoolExecutor(max_workers=callers) as pool,
    ):
        calls: Final = tuple(pool.submit(read) for _ in range(callers))
        assert builds.get(timeout=5) == "api://concurrent-audience"
        everyone_building.wait(0.5)
        release.set()
        tokens: Final = tuple(call.result(timeout=5) for call in calls)
    _cached_azure_oidc_token_provider.cache_clear()

    assert tokens == ("identity-token",) * callers
    assert builds.qsize() == 0


def test_oidc_file_success(tmp_path, monkeypatch):
    token_file = tmp_path / "token.txt"
    token_file.write_text("file_token")
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))

    secret_name = f"oidc/file/{token_file}"
    result = get_secret(secret_name)

    assert result == "file_token"


def test_oidc_file_reads_a_token_under_a_directory_named_oidc(tmp_path, monkeypatch):
    token_dir: Final = tmp_path / "oidc"
    token_dir.mkdir()
    (token_dir / "token").write_text("nested_token")
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))

    assert get_secret(f"oidc/file/{token_dir}/token") == "nested_token"


def test_oidc_file_rejects_path_outside_allowlist(tmp_path, monkeypatch):
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("should_not_read")
    # Allowlist a different directory.
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(allowed_dir))

    with pytest.raises(ValueError, match="outside the allowed credential directories"):
        get_secret(f"oidc/file/{outside_file}")


def test_oidc_file_rejects_relative_path_with_a_hint_client_redaction_leaves_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    with pytest.raises(ValueError, match="must be absolute") as excinfo:
        get_secret("oidc/file/relative/path/token")
    hint: Final = str(excinfo.value)
    assert redact_internal_details_from_client_message(hint) == hint


def test_oidc_env_success(mock_env):
    mock_env["CUSTOM_TOKEN"] = "env_token"

    secret_name = "oidc/env/CUSTOM_TOKEN"
    result = get_secret(secret_name)

    assert result == "env_token"


def test_oidc_env_path_success(mock_env, tmp_path):
    token_file = tmp_path / "token.txt"
    token_file.write_text("env_path_token")
    mock_env["TOKEN_PATH"] = str(token_file)

    secret_name = "oidc/env_path/TOKEN_PATH"
    result = get_secret(secret_name)

    assert result == "env_path_token"


def test_unsupported_oidc_provider():
    secret_name = "oidc/unsupported/unsupported-audience"

    with pytest.raises(ValueError, match="Unsupported OIDC provider"):
        get_secret(secret_name)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   \t\n", None),
        ("abc", "abc"),
        ("  xyz  ", "xyz"),
    ],
)
def test_normalize_nonempty_secret_str(raw, expected):
    assert normalize_nonempty_secret_str(raw) == expected


class _SpySecretManager(CustomSecretManager):
    """Records every name the manager is actually asked for."""

    def __init__(self, asked):
        self.asked = asked

    def sync_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        self.asked.append(secret_name)
        return "a-value"

    async def async_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        self.asked.append(secret_name)
        return "a-value"


@pytest.mark.parametrize(
    ("access_mode", "hosted_keys", "secret_name", "expected"),
    [
        ("read_only", None, "ANY_NAME", True),
        ("read_only", ["ALLOWED"], "ALLOWED", True),
        ("read_only", ["ALLOWED"], "NOT_ALLOWED", False),
        ("read_and_write", ["ALLOWED"], "ALLOWED", True),
        ("write_only", None, "ANY_NAME", False),
        ("write_only", ["ALLOWED"], "ALLOWED", False),
    ],
)
def test_secret_manager_would_be_consulted_matches_get_secret(
    monkeypatch, access_mode, hosted_keys, secret_name, expected
):
    """The predicate must agree with what get_secret actually does, not with a reading of it.

    Callers use it to tell "the manager does not have this key" apart from "the manager was
    never asked", so a predicate that drifts from get_secret's gating makes them state a
    lookup that never happened.
    """
    asked = []
    monkeypatch.setattr(litellm, "secret_manager_client", _SpySecretManager(asked))
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(
        litellm,
        "_key_management_settings",
        KeyManagementSettings(access_mode=access_mode, hosted_keys=hosted_keys),
    )
    monkeypatch.delenv(secret_name, raising=False)

    predicted = secret_manager_would_be_consulted(f"os.environ/{secret_name}")
    get_secret(f"os.environ/{secret_name}")

    assert {"predicted": predicted, "actually_consulted": bool(asked)} == {
        "predicted": expected,
        "actually_consulted": expected,
    }


def test_secret_manager_would_be_consulted_is_false_without_a_client(monkeypatch):
    monkeypatch.setattr(litellm, "secret_manager_client", None)

    assert secret_manager_would_be_consulted("os.environ/ANY_NAME") is False


class _FailingSecretManager(CustomSecretManager):
    def sync_read_secret(
        self,
        secret_name: str,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        raise RuntimeError("secret manager is down")

    async def async_read_secret(
        self,
        secret_name: str,
        optional_params: dict | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        raise RuntimeError("secret manager is down")


def test_read_secret_from_manager_raises_where_get_secret_falls_back_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "secret_manager_client", _FailingSecretManager())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    monkeypatch.setenv("ROTATED_SECRET", "value-from-process-start")

    assert get_secret("ROTATED_SECRET") == "value-from-process-start"
    with pytest.raises(RuntimeError, match="secret manager is down"):
        read_secret_from_manager("ROTATED_SECRET")


class _FixedValueSecretManager(CustomSecretManager):
    def __init__(self, value):
        self.value = value

    def sync_read_secret(self, secret_name, optional_params=None, timeout=None):
        return self.value

    async def async_read_secret(self, secret_name, optional_params=None, timeout=None):
        return self.value


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("True", True),
        ("False", False),
        ("1", "1"),
        ("[True]", "[True]"),
        ("'True'", "'True'"),
        ("sk-not-a-literal", "sk-not-a-literal"),
        ("", ""),
    ],
)
def test_get_secret_turns_only_boolean_literals_from_the_secret_manager_into_bools(monkeypatch, stored, expected):
    monkeypatch.setattr(litellm, "secret_manager_client", _FixedValueSecretManager(stored))
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    monkeypatch.delenv("STORED_FLAG", raising=False)

    secret = get_secret("os.environ/STORED_FLAG")

    assert secret == expected
    assert type(secret) is type(expected)


def test_an_unresolvable_reference_cannot_forge_a_server_log_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("LIT_UNSET_SA_TOKEN", raising=False)

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        resolve_local_oidc_reference("oidc/env/LIT_UNSET_SA_TOKEN\nFORGED ENTRY")

    assert "LIT_UNSET_SA_TOKEN" in caplog.text
    assert "\nFORGED" not in caplog.text


def test_get_secret_str_with_env_fallback_prefers_secret_manager_without_mutating_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "secret_manager_client", _FixedValueSecretManager("sm-ms-value"))
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(
        litellm,
        "_key_management_settings",
        KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"]),
    )
    monkeypatch.delenv("MICROSOFT_CLIENT_SECRET", raising=False)

    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == "sm-ms-value"
    assert get_secret_str_with_env_fallback("os.environ/MICROSOFT_CLIENT_SECRET") == "sm-ms-value"
    assert "MICROSOFT_CLIENT_SECRET" not in os.environ

    monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", "env-ms-value")
    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == "sm-ms-value"


@pytest.mark.parametrize(
    ("stored", "settings"),
    [
        (None, KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"])),
        ("", KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"])),
        ("sm-ignored", KeyManagementSettings(access_mode="read_only", hosted_keys=["OTHER_KEY"])),
        ("sm-ignored", KeyManagementSettings(access_mode="write_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"])),
        ("sm-ignored", None),
    ],
)
def test_get_secret_str_with_env_fallback_falls_back_to_env_when_manager_misses_or_skips(
    monkeypatch: pytest.MonkeyPatch,
    stored: str | None,
    settings: KeyManagementSettings | None,
) -> None:
    monkeypatch.setattr(
        litellm,
        "secret_manager_client",
        _FixedValueSecretManager(stored) if settings is not None else None,
    )
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM if settings is not None else None)
    monkeypatch.setattr(litellm, "_key_management_settings", settings)
    monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", "env-ms-value")

    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == "env-ms-value"
    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET", env={"MICROSOFT_CLIENT_SECRET": "custom-env"}) == "custom-env"

    monkeypatch.delenv("MICROSOFT_CLIENT_SECRET", raising=False)
    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") is None


@pytest.mark.asyncio
async def test_async_get_secret_str_with_env_fallback_uses_async_read_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async_calls: list[str] = []
    sync_calls: list[str] = []

    class _AsyncRecordingSecretManager(CustomSecretManager):
        def __init__(self, values: dict[str, str]) -> None:
            self._values = values

        def sync_read_secret(
            self,
            secret_name: str,
            optional_params: dict[str, object] | None = None,
            timeout: float | int | None = None,
        ) -> str | None:
            sync_calls.append(secret_name)
            return self._values.get(secret_name)

        async def async_read_secret(
            self,
            secret_name: str,
            optional_params: dict[str, object] | None = None,
            timeout: float | int | None = None,
        ) -> str | None:
            async_calls.append(secret_name)
            return self._values.get(secret_name)

    store: dict[str, str] = {"MICROSOFT_CLIENT_SECRET": "sm-async-ms-value"}
    monkeypatch.setattr(litellm, "secret_manager_client", _AsyncRecordingSecretManager(store))
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(
        litellm,
        "_key_management_settings",
        KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"]),
    )
    monkeypatch.delenv("MICROSOFT_CLIENT_SECRET", raising=False)

    resolved = await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET")
    assert resolved == "sm-async-ms-value"
    assert async_calls == ["MICROSOFT_CLIENT_SECRET"]
    assert sync_calls == []
    assert "MICROSOFT_CLIENT_SECRET" not in os.environ

    store.clear()
    fallback = await async_get_secret_str_with_env_fallback(
        "MICROSOFT_CLIENT_SECRET",
        env={"MICROSOFT_CLIENT_SECRET": "env-async-fallback"},
    )
    assert fallback == "env-async-fallback"
    assert sync_calls == []


@pytest.mark.asyncio
async def test_async_get_secret_str_with_env_fallback_serializes_vault_sync_reads_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading

    main_thread_id: Final = threading.get_ident()
    first_entered: Final = threading.Event()
    release_first: Final = threading.Event()
    entered_calls: Final[list[int]] = []  # mutable-ok: records worker thread ids across serialized sync calls

    class _FakeHashicorpClient:
        def sync_read_secret(self, secret_name: str) -> str | None:
            entered_calls.append(threading.get_ident())
            if len(entered_calls) == 1:
                first_entered.set()
                assert release_first.wait(timeout=5.0)
            return f"vault-{secret_name}"

    monkeypatch.setattr(litellm, "secret_manager_client", _FakeHashicorpClient())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.HASHICORP_VAULT)
    monkeypatch.setattr(
        litellm,
        "_key_management_settings",
        KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"]),
    )
    monkeypatch.delenv("MICROSOFT_CLIENT_SECRET", raising=False)

    first_task: Final = asyncio.create_task(async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET"))
    assert await asyncio.to_thread(first_entered.wait, 5.0)

    second_task: Final = asyncio.create_task(async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert len(entered_calls) == 1

    release_first.set()
    results: Final = await asyncio.gather(first_task, second_task)
    assert results == ["vault-MICROSOFT_CLIENT_SECRET", "vault-MICROSOFT_CLIENT_SECRET"]
    assert len(entered_calls) == 2
    assert all(tid != main_thread_id for tid in entered_calls)


@pytest.mark.asyncio
async def test_async_get_secret_str_with_env_fallback_google_secret_manager_uses_literal_name_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from unittest.mock import MagicMock

    main_thread_id: Final = threading.get_ident()
    observed_calls: Final[list[tuple[str, int]]] = []  # mutable-ok: records literal secret name and worker thread id

    class _FakeGoogleSecretManager:
        def get_secret_from_google_secret_manager(self, secret_name: str) -> str | None:
            observed_calls.append((secret_name, threading.get_ident()))
            return "gsm-literal-secret"

        async def async_read_secret(self, secret_name: str) -> str | None:
            raise AssertionError(f"hashed async_read_secret must not be called for {secret_name}")

    monkeypatch.setattr(litellm, "secret_manager_client", _FakeGoogleSecretManager())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.GOOGLE_SECRET_MANAGER)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    monkeypatch.delenv("MICROSOFT_CLIENT_SECRET", raising=False)

    resolved: Final = await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET")
    assert resolved == "gsm-literal-secret"
    assert len(observed_calls) == 1
    assert observed_calls[0][0] == "MICROSOFT_CLIENT_SECRET"
    assert observed_calls[0][1] != main_thread_id

    mock_client: Final = MagicMock()
    mock_client.get_secret_from_google_secret_manager.return_value = "gsm-mock-secret"
    monkeypatch.setattr(litellm, "secret_manager_client", mock_client)
    assert await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == "gsm-mock-secret"


@pytest.mark.asyncio
@pytest.mark.parametrize("kms", [None, KeyManagementSystem.LOCAL])
async def test_get_secret_str_with_env_fallback_custom_env_isolated_when_local_manager(
    monkeypatch: pytest.MonkeyPatch,
    kms: KeyManagementSystem | None,
) -> None:
    monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", "global-os-environ-secret")
    monkeypatch.setattr(litellm, "secret_manager_client", object())
    monkeypatch.setattr(litellm, "_key_management_system", kms)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))

    custom_env: Final[dict[str, str]] = {"MICROSOFT_CLIENT_SECRET": "custom-env-secret"}
    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET", env=custom_env) == "custom-env-secret"
    assert await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET", env=custom_env) == "custom-env-secret"

    empty_env: Final[dict[str, str]] = {}
    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET", env=empty_env) is None
    assert await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET", env=empty_env) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("manager", [None, KeyManagementSystem.AWS_SECRET_MANAGER, KeyManagementSystem.CUSTOM])
async def test_env_fallback_resolves_azure_client_with_sync_and_async_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    manager: KeyManagementSystem | None,
) -> None:
    from types import SimpleNamespace

    def get_vault_secret(_client: object, name: str) -> SimpleNamespace:
        if name != "MICROSOFT-CLIENT-SECRET":
            raise ValueError("Key Vault secret is missing")
        return SimpleNamespace(value="vault-value")

    azure_client_cls: Final = type(
        "SecretClient",
        (),
        {
            "__module__": "azure.keyvault.secrets._client",
            "get_secret": get_vault_secret,
        },
    )
    monkeypatch.setattr(litellm, "secret_manager_client", azure_client_cls())
    monkeypatch.setattr(litellm, "_key_management_system", manager)
    monkeypatch.setattr(
        litellm,
        "_key_management_settings",
        KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"]),
    )
    monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", "env-value")

    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == "vault-value"
    assert await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == "vault-value"


@pytest.mark.asyncio
async def test_aws_secrets_manager_v2_async_read_secret_runs_prepare_request_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from unittest.mock import AsyncMock

    from litellm.secret_managers.aws_secret_manager_v2 import AWSSecretsManagerV2

    main_thread_id: Final = threading.get_ident()
    prepare_threads: Final[list[int]] = []  # mutable-ok: records thread id executing _prepare_request

    aws_client: Final = object.__new__(AWSSecretsManagerV2)

    def _fake_prepare_request(
        action: str,
        secret_name: str,
        optional_params: dict[str, object] | None = None,
    ) -> tuple[str, dict[str, str], bytes]:
        prepare_threads.append(threading.get_ident())
        return ("https://secretsmanager.us-east-1.amazonaws.com", {}, b"{}")

    class _FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            return {"SecretString": "aws-off-loop-secret"}

    fake_http_client: Final = AsyncMock()
    fake_http_client.post.return_value = _FakeResponse()

    monkeypatch.setattr(aws_client, "_prepare_request", _fake_prepare_request)
    monkeypatch.setattr(
        "litellm.secret_managers.aws_secret_manager_v2.get_async_httpx_client",
        lambda **kwargs: fake_http_client,
    )

    result: Final = await aws_client.async_read_secret(secret_name="MICROSOFT_CLIENT_SECRET")
    assert result == "aws-off-loop-secret"
    assert len(prepare_threads) == 1
    assert prepare_threads[0] != main_thread_id


@pytest.mark.asyncio
async def test_env_fallback_skips_aws_kms_decrypt_for_plaintext_unless_hosted_keys_explicitly_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64

    decrypt_calls: Final[list[bytes]] = []  # mutable-ok: records KMS decrypt RPCs

    class _FakeAwsKmsClient:
        def decrypt(self, CiphertextBlob: bytes) -> dict[str, bytes]:
            decrypt_calls.append(CiphertextBlob)
            return {"Plaintext": b"kms-decrypted-secret"}

    b64_shaped_plaintext: Final = base64.b64encode(b"plain-ms-secret").decode("ascii")
    monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", b64_shaped_plaintext)
    monkeypatch.setattr(litellm, "secret_manager_client", _FakeAwsKmsClient())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.AWS_KMS)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))

    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == b64_shaped_plaintext
    assert await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == b64_shaped_plaintext
    assert decrypt_calls == []

    monkeypatch.setattr(
        litellm,
        "_key_management_settings",
        KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"]),
    )
    assert get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == "kms-decrypted-secret"
    assert await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET") == "kms-decrypted-secret"
    assert len(decrypt_calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("manager", [None, KeyManagementSystem.LOCAL, KeyManagementSystem.CUSTOM])
async def test_env_fallback_skips_class_dispatched_google_kms_unless_opted_in(
    monkeypatch: pytest.MonkeyPatch, manager: KeyManagementSystem | None
) -> None:
    import base64
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class DecryptedValue:
        plaintext: bytes

    class KeyManagementServiceClient:
        def decrypt(self, request: object) -> DecryptedValue:
            return DecryptedValue(b"decrypted value")

    name: Final = "MICROSOFT_CLIENT_SECRET"
    plaintext: Final = base64.b64encode(b"environment value").decode("ascii")
    monkeypatch.setenv(name, plaintext)
    monkeypatch.setattr(litellm, "secret_manager_client", KeyManagementServiceClient())
    monkeypatch.setattr(litellm, "_key_management_system", manager)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))

    assert get_secret_str_with_env_fallback(name) == plaintext
    assert await async_get_secret_str_with_env_fallback(name) == plaintext

    monkeypatch.setattr(
        litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only", hosted_keys=[name])
    )
    assert get_secret_str_with_env_fallback(name) == "decrypted value"
    assert await async_get_secret_str_with_env_fallback(name) == "decrypted value"


def test_oidc_aws_fetches_fresh_token_per_call_without_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    """oidc/aws/<audience> calls regional STS GetWebIdentityToken with RS256 and never caches the JWT."""
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    monkeypatch.delenv("LITELLM_AWS_OIDC_SIGNING_ALGORITHM", raising=False)

    tokens = iter(["aws-jwt-jti-1", "aws-jwt-jti-2"])
    mock_sts = Mock()
    mock_sts.get_web_identity_token.side_effect = lambda **kwargs: {"WebIdentityToken": next(tokens)}
    mock_boto3 = Mock()
    mock_boto3.client.return_value = mock_sts
    mock_cache = Mock()
    mock_cache.get_cache.return_value = "should-not-be-used"

    with (
        patch.dict("sys.modules", {"boto3": mock_boto3}),
        patch("litellm.secret_managers.main.oidc_cache", mock_cache),
    ):
        first = get_secret("oidc/aws/https://api.anthropic.com")
        second = get_secret("oidc/aws/https://api.anthropic.com")

    assert first == "aws-jwt-jti-1"
    assert second == "aws-jwt-jti-2"
    assert mock_boto3.client.call_count == 2
    mock_boto3.client.assert_called_with("sts", region_name="eu-west-1")
    mock_sts.get_web_identity_token.assert_called_with(
        Audience=["https://api.anthropic.com"],
        SigningAlgorithm="RS256",
        DurationSeconds=300,
    )
    mock_cache.get_cache.assert_not_called()
    mock_cache.set_cache.assert_not_called()
    assert oidc_reference_kind("oidc/aws/https://api.anthropic.com") == "oidc/aws"


def test_oidc_aws_supports_signing_algorithm_override_and_session_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.setenv("LITELLM_AWS_OIDC_SIGNING_ALGORITHM", "ES384")

    mock_sts = Mock()
    mock_sts.get_web_identity_token.return_value = {"WebIdentityToken": "aws-es384-jwt"}
    mock_session = Mock()
    mock_session.region_name = "us-west-2"
    mock_boto3 = Mock()
    mock_boto3.Session.return_value = mock_session
    mock_boto3.client.return_value = mock_sts

    with patch.dict("sys.modules", {"boto3": mock_boto3}):
        token = get_secret("oidc/aws/https://api.anthropic.com")

    assert token == "aws-es384-jwt"
    mock_boto3.client.assert_called_once_with("sts", region_name="us-west-2")
    mock_sts.get_web_identity_token.assert_called_once_with(
        Audience=["https://api.anthropic.com"],
        SigningAlgorithm="ES384",
        DurationSeconds=300,
    )


def test_oidc_aws_fails_closed_when_region_or_audience_missing_or_sts_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    mock_session = Mock()
    mock_session.region_name = None
    mock_boto3 = Mock()
    mock_boto3.Session.return_value = mock_session

    with patch.dict("sys.modules", {"boto3": mock_boto3}):
        with pytest.raises(ValueError, match="non-empty audience"):
            get_secret("oidc/aws/")
        with pytest.raises(ValueError, match="requires an AWS region"):
            get_secret("oidc/aws/https://api.anthropic.com")

    monkeypatch.setenv("AWS_REGION", "us-east-1")
    mock_sts = Mock()
    mock_sts.get_web_identity_token.side_effect = RuntimeError("AccessDenied: sts:GetWebIdentityToken")
    mock_boto3.client.return_value = mock_sts

    with (
        patch.dict("sys.modules", {"boto3": mock_boto3}),
        pytest.raises(ValueError, match="AccessDenied: sts:GetWebIdentityToken"),
    ):
        get_secret("oidc/aws/https://api.anthropic.com")

    mock_sts.get_web_identity_token.side_effect = None
    mock_sts.get_web_identity_token.return_value = {}
    with (
        patch.dict("sys.modules", {"boto3": mock_boto3}),
        pytest.raises(ValueError, match="empty WebIdentityToken"),
    ):
        get_secret("oidc/aws/https://api.anthropic.com")
