import asyncio
import logging
import os
import threading
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import litellm
import pytest
import respx

from litellm._logging import verbose_logger
from litellm.llms.github_copilot.authenticator import Authenticator, github_api_headers
from litellm.llms.github_copilot.common_utils import GetAccessTokenError, GetDeviceCodeError
from litellm.llms.github_copilot.per_user_auth import github_copilot_shared_login_api_base

COPILOT_USER_URL: Final = "https://api.github.com/copilot_internal/user"
DEVICE_CODE_URL: Final = "https://github.com/login/device/code"
ACCESS_TOKEN_URL: Final = "https://github.com/login/oauth/access_token"
TENANT_API: Final = "https://api.tenant.githubcopilot.com"
GHE_ACCESS_TOKEN_URL: Final = "https://octo.ghe.com/login/oauth/access_token"
GHE_COPILOT_USER_URL: Final = "https://api.octo.ghe.com/copilot_internal/user"
GHE_COPILOT_API: Final = "https://copilot-api.octo.ghe.com"
TRUNCATED_UTF_16: Final = b"\xff\xfe\x00\xd8"


@pytest.fixture
def logged_in_token_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    token: Final = f"gho_{tmp_path.name}"
    (tmp_path / "access-token").write_text(token)
    return tmp_path, token


def test_init_uses_access_token_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    auth: Final = Authenticator()
    assert auth.token_dir == str(tmp_path)
    assert auth.access_token_file == str(tmp_path / "access-token")


def test_init_uses_default_access_token_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("GITHUB_COPILOT_TOKEN_DIR", raising=False)

    auth: Final = Authenticator()

    assert auth.token_dir == str(tmp_path / ".config/litellm/github_copilot")
    assert auth.access_token_file == str(tmp_path / ".config/litellm/github_copilot/access-token")


def test_ensure_token_dir_creates_missing_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_dir: Final = str(tmp_path / "github_copilot")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", token_dir)

    auth: Final = Authenticator()

    assert Path(auth.token_dir).is_dir()


def test_get_github_headers_include_access_token() -> None:
    headers: Final = github_api_headers("github-token")

    assert headers == {
        "accept": "application/json",
        "editor-version": "vscode/1.85.1",
        "editor-plugin-version": "copilot/1.155.0",
        "user-agent": "GithubCopilot/1.155.0",
        "accept-encoding": "gzip,deflate,br",
        "content-type": "application/json",
        "authorization": "token github-token",
    }


def test_get_access_token_reads_saved_token(logged_in_token_dir: tuple[Path, str]) -> None:
    _, token = logged_in_token_dir
    assert Authenticator().get_access_token() == token


def test_get_access_token_logs_in_and_saves_token(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    token_dir, _ = logged_in_token_dir
    access_token_file: Final = token_dir / "access-token"
    access_token_file.unlink()
    auth: Final = Authenticator()

    with patch.object(auth, "_login", return_value="github-access-token") as login:
        assert auth.get_access_token() == "github-access-token"

    login.assert_called_once()
    assert access_token_file.read_text() == "github-access-token"


def test_get_api_key_returns_github_token_without_http(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    _, token = logged_in_token_dir
    with patch("litellm.llms.github_copilot.authenticator.get_httpx_client") as get_client:
        assert Authenticator().get_api_key() == token
    get_client.assert_not_called()


def test_get_api_base_uses_user_endpoint_and_memoizes_per_access_token(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    _, token = logged_in_token_dir
    with respx.mock(assert_all_called=True) as router:
        route: Final = router.get(COPILOT_USER_URL).respond(json={"endpoints": {"api": TENANT_API}})
        auth: Final = Authenticator()
        assert auth.get_api_base() == TENANT_API
        assert Authenticator().get_api_base() == TENANT_API

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == f"token {token}"


@pytest.mark.parametrize("status_code", [401, 403, 500])
def test_get_api_base_returns_none_when_user_lookup_fails(
    logged_in_token_dir: tuple[Path, str], status_code: int
) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.get(COPILOT_USER_URL).respond(status_code=status_code)
        assert Authenticator().get_api_base() is None


def test_get_api_base_retries_after_failed_user_lookup(logged_in_token_dir: tuple[Path, str]) -> None:
    auth: Final = Authenticator()
    with respx.mock(assert_all_called=True) as router:
        failed_lookup: Final = router.get(COPILOT_USER_URL).respond(status_code=503)
        assert auth.get_api_base() is None
    assert failed_lookup.call_count == 1

    with respx.mock(assert_all_called=True) as router:
        successful_lookup: Final = router.get(COPILOT_USER_URL).respond(json={"endpoints": {"api": TENANT_API}})
        assert auth.get_api_base() == TENANT_API
    assert successful_lookup.call_count == 1


def test_get_api_base_returns_none_when_user_lookup_response_has_no_endpoint(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.get(COPILOT_USER_URL).respond(json={"endpoints": {}})
        assert Authenticator().get_api_base() is None


def test_get_api_base_returns_none_when_user_lookup_endpoints_are_not_a_mapping(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.get(COPILOT_USER_URL).respond(json={"endpoints": []})
        assert Authenticator().get_api_base() is None


def test_get_api_base_rejects_untrusted_user_endpoint(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.get(COPILOT_USER_URL).respond(json={"endpoints": {"api": "https://attacker.example"}})
        assert Authenticator().get_api_base() is None


def test_get_api_base_does_not_trigger_device_login_without_saved_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    with patch("litellm.llms.github_copilot.authenticator.get_httpx_client") as get_client:
        assert Authenticator().get_api_base() is None
    get_client.assert_not_called()


@pytest.mark.parametrize(
    ("env_var", "url"),
    [
        ("GITHUB_COPILOT_ACCESS_TOKEN_URL", GHE_ACCESS_TOKEN_URL),
        ("GITHUB_COPILOT_API_KEY_URL", "https://api.octo.ghe.com/copilot_internal/v2/token"),
    ],
)
def test_get_api_base_looks_up_a_ghe_login_on_its_own_tenant(
    logged_in_token_dir: tuple[Path, str], monkeypatch: pytest.MonkeyPatch, env_var: str, url: str
) -> None:
    monkeypatch.setenv(env_var, url)
    _, token = logged_in_token_dir
    with respx.mock(assert_all_called=True) as router:
        route: Final = router.get(GHE_COPILOT_USER_URL).respond(json={"endpoints": {"api": GHE_COPILOT_API}})
        assert Authenticator().get_api_base() == GHE_COPILOT_API

    assert route.calls.last.request.headers["authorization"] == f"token {token}"


def test_get_api_base_looks_up_again_when_the_login_moves_to_a_ghe_tenant(
    logged_in_token_dir: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.get(COPILOT_USER_URL).respond(json={"endpoints": {"api": TENANT_API}})
        assert Authenticator().get_api_base() == TENANT_API

    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", GHE_ACCESS_TOKEN_URL)
    with respx.mock(assert_all_called=True) as router:
        router.get(GHE_COPILOT_USER_URL).respond(json={"endpoints": {"api": GHE_COPILOT_API}})
        assert Authenticator().get_api_base() == GHE_COPILOT_API


@pytest.mark.parametrize(
    ("status_code", "body"),
    [(503, None), (200, {"endpoints": {"api": "https://api.githubcopilot.com"}})],
)
def test_get_api_base_keeps_a_ghe_login_on_its_tenant_when_the_lookup_names_no_tenant_endpoint(
    logged_in_token_dir: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    body: dict[str, dict[str, str]] | None,
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", GHE_ACCESS_TOKEN_URL)
    monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    with respx.mock(assert_all_called=True) as router:
        router.get(GHE_COPILOT_USER_URL).respond(status_code=status_code, json=body)
        assert Authenticator().get_api_base() == GHE_COPILOT_API


def test_get_api_base_prefers_the_configured_fallback_over_a_ghe_tenant_default(
    logged_in_token_dir: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", GHE_ACCESS_TOKEN_URL)
    monkeypatch.setenv("GITHUB_COPILOT_API_BASE", "https://copilot-egress.example.com")
    with respx.mock(assert_all_called=True) as router:
        router.get(GHE_COPILOT_USER_URL).respond(status_code=503)
        assert Authenticator().get_api_base() == "https://copilot-egress.example.com"


def test_get_api_base_sends_a_ghe_login_to_its_tenant_before_the_first_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", GHE_ACCESS_TOKEN_URL)
    monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    with patch("litellm.llms.github_copilot.authenticator.get_httpx_client") as get_client:
        assert Authenticator().get_api_base() == GHE_COPILOT_API
    get_client.assert_not_called()


@pytest.mark.asyncio
async def test_get_access_token_refuses_device_code_login_in_event_loop() -> None:
    auth: Final = Authenticator()
    with (
        patch("builtins.open", side_effect=FileNotFoundError),
        patch.object(auth, "_login") as login,
    ):
        with pytest.raises(GetAccessTokenError) as exc:
            auth.get_access_token()

    assert exc.value.status_code == 401
    assert "event loop" in str(exc.value)
    login.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login_url_variable",
    ["GITHUB_COPILOT_DEVICE_CODE_URL", "GITHUB_COPILOT_ACCESS_TOKEN_URL", "GITHUB_COPILOT_API_KEY_URL"],
)
async def test_token_file_mount_guidance_names_ghe_login_url_variable(login_url_variable: str) -> None:
    auth: Final = Authenticator()
    with patch("builtins.open", side_effect=FileNotFoundError), pytest.raises(GetAccessTokenError) as exc:
        auth.get_access_token()

    assert login_url_variable in str(exc.value), str(exc.value)


def test_get_access_token_refuses_device_code_login_in_worker_thread() -> None:
    auth: Final = Authenticator()
    with (
        patch("builtins.open", side_effect=FileNotFoundError),
        patch.object(auth, "_login") as login,
    ):
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(GetAccessTokenError) as exc:
                pool.submit(auth.get_access_token).result()

    assert exc.value.status_code == 401
    assert "worker thread" in str(exc.value)
    login.assert_not_called()


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-8-sig"])
def test_get_access_token_reads_saved_token_with_supported_encoding(
    logged_in_token_dir: tuple[Path, str], encoding: str
) -> None:
    token_dir, token = logged_in_token_dir
    (token_dir / "access-token").write_bytes(f"{token}\n".encode(encoding))

    assert Authenticator().get_access_token() == token


def test_get_access_token_refuses_undecodable_saved_token(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    token_dir, _ = logged_in_token_dir
    access_token_file: Final = token_dir / "access-token"
    access_token_file.write_bytes(TRUNCATED_UTF_16)

    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(GetAccessTokenError) as exc:
        pool.submit(Authenticator().get_access_token).result()

    assert exc.value.status_code == 401
    assert "worker thread" in str(exc.value)
    assert access_token_file.read_bytes() == TRUNCATED_UTF_16


def test_get_access_token_retries_device_flow_three_times(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    token_dir, _ = logged_in_token_dir
    (token_dir / "access-token").unlink()
    auth: Final = Authenticator()

    with (
        patch.object(
            auth,
            "_login",
            side_effect=GetDeviceCodeError(message="device flow failed", status_code=400),
        ) as login,
        pytest.raises(GetAccessTokenError, match="after 3 attempts"),
    ):
        auth.get_access_token()

    assert login.call_count == 3


def test_get_access_token_returns_login_token_when_file_write_fails(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    token_dir, _ = logged_in_token_dir
    (token_dir / "access-token").unlink()
    auth: Final = Authenticator()

    with (
        patch.object(auth, "_login", return_value="github-access-token"),
        patch("builtins.open", side_effect=(FileNotFoundError, PermissionError)),
    ):
        assert auth.get_access_token() == "github-access-token"


@pytest.mark.parametrize(
    ("environment", "url", "body"),
    [
        (
            {"GITHUB_COPILOT_DEVICE_CODE_URL": "https://custom.example/device"},
            "https://custom.example/device",
            {"client_id": "Iv1.b507a08c87ecfe98", "scope": "read:user"},
        ),
        (
            {"GITHUB_COPILOT_CLIENT_ID": "custom-client"},
            DEVICE_CODE_URL,
            {"client_id": "custom-client", "scope": "read:user"},
        ),
    ],
)
def test_get_device_code_uses_runtime_url_and_client_id(
    environment: dict[str, str], url: str, body: dict[str, str]
) -> None:
    client: Final = MagicMock()
    response: Final = MagicMock()
    response.json.return_value = {
        "device_code": "dc",
        "user_code": "UC",
        "verification_uri": "https://github.com/login/device",
    }
    response.raise_for_status.return_value = None
    client.post.return_value = response
    with (
        patch.dict(os.environ, environment),
        patch("litellm.llms.github_copilot.authenticator.get_httpx_client", return_value=client),
    ):
        assert Authenticator()._get_device_code()["device_code"] == "dc"
    client.post.assert_called_once()
    assert client.post.call_args.args[0] == url
    assert client.post.call_args.kwargs["json"] == body


def test_get_device_code_sends_device_flow_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_COPILOT_DEVICE_CODE_URL", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_CLIENT_ID", raising=False)
    client: Final = MagicMock()
    response: Final = MagicMock()
    device_code: Final = {
        "device_code": "device-code",
        "user_code": "ABCD-EFGH",
        "verification_uri": "https://github.com/login/device",
    }
    response.json.return_value = device_code
    response.raise_for_status.return_value = None
    client.post.return_value = response

    with patch("litellm.llms.github_copilot.authenticator.get_httpx_client", return_value=client):
        assert Authenticator()._get_device_code() == device_code

    client.post.assert_called_once_with(
        DEVICE_CODE_URL,
        headers=github_api_headers(),
        json={"client_id": "Iv1.b507a08c87ecfe98", "scope": "read:user"},
    )


def test_poll_for_access_token_sends_device_code_and_grant_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_CLIENT_ID", raising=False)
    client: Final = MagicMock()
    response: Final = MagicMock()
    response.json.return_value = {"access_token": "github-access-token"}
    response.raise_for_status.return_value = None
    client.post.return_value = response

    with patch("litellm.llms.github_copilot.authenticator.get_httpx_client", return_value=client):
        assert Authenticator()._poll_for_access_token("device-code") == "github-access-token"

    client.post.assert_called_once_with(
        "https://github.com/login/oauth/access_token",
        headers=github_api_headers(),
        json={
            "client_id": "Iv1.b507a08c87ecfe98",
            "device_code": "device-code",
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        },
    )


def test_poll_for_access_token_uses_runtime_url_and_client_id() -> None:
    client: Final = MagicMock()
    response: Final = MagicMock()
    response.json.return_value = {"access_token": "github-token"}
    response.raise_for_status.return_value = None
    client.post.return_value = response
    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_COPILOT_ACCESS_TOKEN_URL": "https://custom.example/token",
                "GITHUB_COPILOT_CLIENT_ID": "custom-client",
            },
        ),
        patch("litellm.llms.github_copilot.authenticator.get_httpx_client", return_value=client),
        patch("time.sleep"),
    ):
        assert Authenticator()._poll_for_access_token("dc") == "github-token"
    assert client.post.call_args.args[0] == "https://custom.example/token"
    assert client.post.call_args.kwargs["json"]["client_id"] == "custom-client"


def test_login_requests_device_code_and_polls_for_access_token() -> None:
    auth: Final = Authenticator()
    device_code: Final = {
        "device_code": "device-code",
        "user_code": "ABCD-EFGH",
        "verification_uri": "https://github.com/login/device",
    }

    with (
        patch.object(auth, "_get_device_code", return_value=device_code) as get_device_code,
        patch.object(auth, "_poll_for_access_token", return_value="github-access-token") as poll,
        patch("builtins.print") as print_message,
    ):
        assert auth._login() == "github-access-token"

    get_device_code.assert_called_once()
    poll.assert_called_once_with("device-code")
    print_message.assert_called_once_with(
        "Please visit https://github.com/login/device and enter code ABCD-EFGH to authenticate.",
        flush=True,
    )


@pytest.mark.asyncio
async def test_async_shared_login_lookup_does_not_block_the_event_loop(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    loop_ran_during_lookup: Final = threading.Event()
    seen_by_lookup: Final[list[bool]] = []

    async def other_request() -> None:
        loop_ran_during_lookup.set()

    def lookup(_request: httpx.Request) -> httpx.Response:
        seen_by_lookup.append(loop_ran_during_lookup.wait(timeout=5))
        return httpx.Response(200, json={"endpoints": {"api": TENANT_API}})

    with respx.mock(assert_all_called=True) as router:
        route: Final = router.get(COPILOT_USER_URL).mock(side_effect=lookup)
        other: Final = asyncio.create_task(other_request())
        async with github_copilot_shared_login_api_base({}, "github_copilot/gpt-4o"):
            await other
            assert Authenticator().get_api_base() == TENANT_API

    assert seen_by_lookup == [True], "the GitHub lookup ran on the event loop and stalled the other request"
    assert route.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "model"),
    [
        ({}, "openai/gpt-4o"),
        ({"api_base": "https://copilot.example.com"}, "github_copilot/gpt-4o"),
        ({"base_url": "https://copilot.example.com"}, "github_copilot/gpt-4o"),
        (
            {"github_copilot_auth_type": "per_user_oauth", "litellm_credential_name": "copilot-per-user"},
            "github_copilot/gpt-4o",
        ),
    ],
)
async def test_async_call_that_never_reads_the_shared_login_endpoint_skips_the_lookup(
    logged_in_token_dir: tuple[Path, str], kwargs: dict[str, object], model: str
) -> None:
    with respx.mock(assert_all_called=False) as router:
        route: Final = router.get(COPILOT_USER_URL).mock(
            return_value=httpx.Response(200, json={"endpoints": {"api": TENANT_API}})
        )
        async with github_copilot_shared_login_api_base(kwargs, model):
            pass

    assert route.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_base", ["api_base", "base_url"])
async def test_async_messages_call_looks_up_the_endpoint_off_the_event_loop_even_with_an_explicit_base(
    logged_in_token_dir: tuple[Path, str], explicit_base: str
) -> None:
    loop_thread: Final = threading.current_thread()
    lookup_threads: Final[list[threading.Thread]] = []

    def lookup(_request: httpx.Request) -> httpx.Response:
        lookup_threads.append(threading.current_thread())
        return httpx.Response(200, json={"endpoints": {"api": TENANT_API}})

    with respx.mock(assert_all_called=True) as router:
        _ = router.get(COPILOT_USER_URL).mock(side_effect=lookup)
        async with github_copilot_shared_login_api_base(
            {explicit_base: "https://copilot.example.com"}, "github_copilot/claude-sonnet-4", "anthropic_messages"
        ):
            assert Authenticator().get_api_base() == TENANT_API

    assert len(lookup_threads) == 1
    assert loop_thread not in lookup_threads, "the messages call ran the GitHub lookup on the event loop"


@pytest.mark.asyncio
async def test_async_call_with_a_remembered_endpoint_does_not_wait_on_a_worker_thread(
    logged_in_token_dir: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with respx.mock(assert_all_called=True) as router:
        route: Final = router.get(COPILOT_USER_URL).mock(
            return_value=httpx.Response(200, json={"endpoints": {"api": TENANT_API}})
        )
        async with github_copilot_shared_login_api_base({}, "github_copilot/gpt-4o"):
            pass

        async def no_worker_thread(*_args: object) -> None:
            raise AssertionError("a remembered endpoint was read through a worker thread")

        monkeypatch.setattr(asyncio, "to_thread", no_worker_thread)
        async with github_copilot_shared_login_api_base({}, "github_copilot/gpt-4o"):
            assert Authenticator().get_api_base() == TENANT_API

    assert route.call_count == 1


@pytest.mark.asyncio
async def test_async_failed_shared_login_lookup_is_not_repeated_on_the_event_loop(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    with respx.mock(assert_all_called=True) as router:
        route: Final = router.get(COPILOT_USER_URL).mock(return_value=httpx.Response(503))
        async with github_copilot_shared_login_api_base({}, "github_copilot/gpt-4o"):
            assert Authenticator().get_api_base() is None

    assert route.call_count == 1


@pytest.mark.asyncio
async def test_failed_shared_login_lookup_is_retried_once_the_async_call_ends(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    with respx.mock(assert_all_called=True) as router:
        route: Final = router.get(COPILOT_USER_URL).mock(
            side_effect=[httpx.Response(503), httpx.Response(200, json={"endpoints": {"api": TENANT_API}})]
        )
        async with github_copilot_shared_login_api_base({}, "github_copilot/gpt-4o"):
            assert Authenticator().get_api_base() is None
        assert Authenticator().get_api_base() == TENANT_API

    assert route.call_count == 2


@pytest.mark.asyncio
async def test_sdk_retry_of_an_async_call_keeps_the_shared_login_lookup_off_the_event_loop(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    loop_thread: Final = threading.current_thread()
    lookup_threads: Final[list[threading.Thread]] = []
    attempts: Final[list[str | None]] = []

    def lookup(_request: httpx.Request) -> httpx.Response:
        lookup_threads.append(threading.current_thread())
        return httpx.Response(503)

    @litellm.utils.client
    async def acompletion(model: str, messages: list[dict[str, str]], **_kwargs: object) -> None:
        attempts.append(Authenticator().get_api_base())
        raise litellm.APIConnectionError(message="upstream down", llm_provider="github_copilot", model=model)

    with respx.mock(assert_all_called=True) as router:
        _ = router.get(COPILOT_USER_URL).mock(side_effect=lookup)
        with pytest.raises(litellm.APIConnectionError):
            await acompletion(
                model="github_copilot/gpt-4o", messages=[{"role": "user", "content": "hi"}], num_retries=1
            )

    assert len(attempts) > 1, "the call was never retried"
    assert lookup_threads, "the lookup never ran"
    assert loop_thread not in lookup_threads, "a retry ran the GitHub lookup on the event loop"


@pytest.mark.asyncio
async def test_concurrent_async_calls_share_one_shared_login_lookup(
    logged_in_token_dir: tuple[Path, str],
) -> None:
    all_calls_waiting: Final = threading.Event()
    resolved: Final[list[str | None]] = []

    def lookup(_request: httpx.Request) -> httpx.Response:
        _ = all_calls_waiting.wait(timeout=5)
        return httpx.Response(200, json={"endpoints": {"api": TENANT_API}})

    async def call() -> None:
        async with github_copilot_shared_login_api_base({}, "github_copilot/gpt-4o"):
            resolved.append(Authenticator().get_api_base())

    with respx.mock(assert_all_called=True) as router:
        route: Final = router.get(COPILOT_USER_URL).mock(side_effect=lookup)
        calls: Final = [asyncio.create_task(call()) for _ in range(5)]
        await asyncio.sleep(0)
        all_calls_waiting.set()
        _ = await asyncio.gather(*calls)

    assert resolved == [TENANT_API] * 5
    assert route.call_count == 1


@pytest.mark.parametrize(
    ("url", "reply", "login_step", "error"),
    [
        pytest.param(
            DEVICE_CODE_URL,
            ["CANARY-REPLY-TEXT"],
            Authenticator._get_device_code,
            GetDeviceCodeError,
            id="device-code-not-an-object",
        ),
        pytest.param(
            DEVICE_CODE_URL,
            {"device_code": ["CANARY-REPLY-TEXT"], "user_code": "UC", "verification_uri": "https://github.com/login"},
            Authenticator._get_device_code,
            GetDeviceCodeError,
            id="device-code-not-a-string",
        ),
        pytest.param(
            ACCESS_TOKEN_URL,
            ["CANARY-REPLY-TEXT"],
            lambda auth: auth._poll_for_access_token("device-code"),
            GetAccessTokenError,
            id="token-poll-not-an-object",
        ),
        pytest.param(
            ACCESS_TOKEN_URL,
            {"access_token": ["CANARY-REPLY-TEXT"]},
            lambda auth: auth._poll_for_access_token("device-code"),
            GetAccessTokenError,
            id="access-token-not-a-string",
        ),
    ],
)
def test_a_malformed_device_login_reply_raises_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    reply: object,
    login_step: Callable[[Authenticator], object],
    error: type[GetDeviceCodeError] | type[GetAccessTokenError],
) -> None:
    monkeypatch.delenv("GITHUB_COPILOT_DEVICE_CODE_URL", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", raising=False)
    with respx.mock(assert_all_called=True) as router:
        router.post(url).respond(json=reply)
        with pytest.raises(error) as raised:
            login_step(Authenticator())

    assert raised.value.status_code == 400
    assert "ValidationError" in str(raised.value)
    assert "CANARY-REPLY-TEXT" not in str(raised.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(raised.value))


def test_a_device_code_reply_missing_fields_names_them_without_logging_the_reply(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("GITHUB_COPILOT_DEVICE_CODE_URL", raising=False)
    with respx.mock(assert_all_called=True) as router, caplog.at_level("ERROR"):
        router.post(DEVICE_CODE_URL).respond(json={"device_code": "CANARY-REPLY-TEXT"})
        with pytest.raises(GetDeviceCodeError, match="Response missing required fields"):
            Authenticator()._get_device_code()

    assert "Response missing required fields: ['user_code', 'verification_uri']" in caplog.messages
    assert "CANARY-REPLY-TEXT" not in caplog.text


def test_an_unexpected_access_token_reply_is_logged_by_its_fields_without_its_values(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", raising=False)
    verbose_logger.addHandler(caplog.handler)
    try:
        with (
            respx.mock(assert_all_called=True) as router,
            caplog.at_level(logging.WARNING, logger=verbose_logger.name),
            patch("time.sleep"),
        ):
            router.post(ACCESS_TOKEN_URL).respond(json={"scope": "CANARY-REPLY-TEXT"})
            with pytest.raises(GetAccessTokenError, match="Timed out waiting"):
                Authenticator()._poll_for_access_token("device-code")
    finally:
        verbose_logger.removeHandler(caplog.handler)

    assert "Unexpected access token response, error=None, fields=['scope']" in caplog.messages
    assert "CANARY-REPLY-TEXT" not in caplog.text
