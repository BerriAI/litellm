import asyncio
import hashlib
import json
import os
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import (
    TYPE_CHECKING,
    Final,
    Protocol,
    cast,  # noqa: TID251  # pins untyped clients and caches to local Protocols
)

import httpx
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import GITHUB_COPILOT_DEFAULT_HOST, GITHUB_COPILOT_USER_SESSION_TTL_SECONDS
from litellm.litellm_core_utils.asyncify import can_block_current_thread
from litellm.llms.base_llm.unparseable_response import parse_failure_reason
from litellm.llms.custom_httpx.http_handler import get_httpx_client

from .common_utils import (
    DEFAULT_GITHUB_CLIENT_ID,
    GetAccessTokenError,
    GetDeviceCodeError,
)

if TYPE_CHECKING:
    from .github_host import GithubHostEndpoints

# Constants (default values — overridable via environment variables at call time)
DEFAULT_GITHUB_DEVICE_CODE_URL: Final = "https://github.com/login/device/code"
DEFAULT_GITHUB_ACCESS_TOKEN_URL: Final = "https://github.com/login/oauth/access_token"
DEFAULT_GITHUB_COPILOT_USER_URL: Final = "https://api.github.com/copilot_internal/user"


def _read_token_file(path: str) -> str:
    with open(path, "rb") as f:
        raw: Final = f.read()
    return raw.decode(json.detect_encoding(raw))


@with_config(ConfigDict(extra="allow", strict=True))
class _DeviceCode(TypedDict):
    device_code: ReadOnly[str]
    user_code: ReadOnly[object]
    verification_uri: ReadOnly[object]


@with_config(ConfigDict(extra="allow", strict=True))
class _AccessTokenPoll(TypedDict):
    access_token: ReadOnly[NotRequired[str]]
    error: ReadOnly[NotRequired[object]]


_JSON_OBJECT: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(
    Mapping[str, object], config=ConfigDict(strict=True)
)
_DEVICE_CODE: Final = TypeAdapter(_DeviceCode)
_ACCESS_TOKEN_POLL: Final = TypeAdapter(_AccessTokenPoll)


class _CopilotAPIBaseCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: str, ttl: float | None = None) -> object: ...


class _SyncGetClient(Protocol):
    def get(self, url: str, *, headers: Mapping[str, str]) -> httpx.Response: ...


_COPILOT_API_BASE_CACHE: Final[_CopilotAPIBaseCache] = cast(  # cast-ok: [LIT006] InMemoryCache methods lack type stubs
    _CopilotAPIBaseCache,
    InMemoryCache(
        max_size_in_memory=1000,
        default_ttl=GITHUB_COPILOT_USER_SESSION_TTL_SECONDS,
    ),
)


_REQUEST_API_BASE_LOOKUP: Final[ContextVar[tuple[str, str | None] | None]] = ContextVar(
    "github_copilot_request_api_base_lookup", default=None
)


_UNFINISHED_API_BASE_LOOKUPS: Final[  # mutable-ok: lookups in flight, added and removed as they start and finish
    dict[tuple[int, str], "asyncio.Future[str | None]"]
] = {}


def _api_base_cache_key(access_token: str, endpoints: "GithubHostEndpoints") -> str:
    return hashlib.sha256(f"{endpoints.host}\n{access_token}".encode()).hexdigest()


async def _alookup_api_base(access_token: str, endpoints: "GithubHostEndpoints") -> str | None:
    """Run the lookup in a worker thread, sharing one unfinished lookup between the calls waiting on the same login."""
    cache_key: Final = _api_base_cache_key(access_token, endpoints)
    cached_api_base: Final[object] = _COPILOT_API_BASE_CACHE.get_cache(cache_key)
    if isinstance(cached_api_base, str):
        return cached_api_base
    lookup_key: Final = (id(asyncio.get_running_loop()), cache_key)
    unfinished: Final = _UNFINISHED_API_BASE_LOOKUPS.get(lookup_key)
    if unfinished is not None:
        return await asyncio.shield(unfinished)
    lookup: Final = asyncio.ensure_future(asyncio.to_thread(_copilot_api_base_for_token, access_token, endpoints))
    _UNFINISHED_API_BASE_LOOKUPS[lookup_key] = lookup
    lookup.add_done_callback(lambda _finished: _UNFINISHED_API_BASE_LOOKUPS.pop(lookup_key, None))
    return await asyncio.shield(lookup)


def _copilot_api_base_for_token(access_token: str, endpoints: "GithubHostEndpoints") -> str | None:
    cache_key: Final = _api_base_cache_key(access_token, endpoints)
    cached_api_base: Final[object] = _COPILOT_API_BASE_CACHE.get_cache(cache_key)
    if isinstance(cached_api_base, str):
        return cached_api_base
    request_lookup: Final = _REQUEST_API_BASE_LOOKUP.get()
    if request_lookup is not None and request_lookup[0] == cache_key:
        return request_lookup[1]

    try:
        response: Final = cast(  # cast-ok: [LIT006] HTTPHandler.get has no return annotation
            _SyncGetClient,
            get_httpx_client(),
        ).get(
            endpoints.copilot_user_url,
            headers=github_api_headers(access_token),
        )
        if not response.is_success:
            return None
        payload: Final[Mapping[str, object]] = _JSON_OBJECT.validate_python(response.json())
        advertised: Final[Mapping[str, object]] = _JSON_OBJECT.validate_python(payload.get("endpoints"))
        api_base: Final[object] = advertised.get("api")
        if not isinstance(api_base, str):
            return None
        from .per_user_auth import validated_copilot_api_base

        validated: Final = validated_copilot_api_base(api_base, endpoints)
        if validated != api_base.rstrip("/"):
            return None
        _COPILOT_API_BASE_CACHE.set_cache(cache_key, validated)
    except Exception:
        return None
    else:
        return validated


def github_api_headers(
    access_token: str | None = None,
) -> dict[str, str]:  # mutable-ok: returned straight into httpx handlers whose headers params require dict
    headers: Final = {
        "accept": "application/json",
        "editor-version": "vscode/1.85.1",
        "editor-plugin-version": "copilot/1.155.0",
        "user-agent": "GithubCopilot/1.155.0",
        "accept-encoding": "gzip,deflate,br",
        "content-type": "application/json",
    }
    if access_token:
        headers["authorization"] = f"token {access_token}"
    return headers


class Authenticator:
    def __init__(self) -> None:
        """Initialize the GitHub Copilot authenticator with configurable token paths."""
        # Token storage paths
        self.token_dir = os.getenv(
            "GITHUB_COPILOT_TOKEN_DIR",
            os.path.expanduser("~/.config/litellm/github_copilot"),
        )
        self.access_token_file = os.path.join(
            self.token_dir,
            os.getenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token"),
        )
        self._ensure_token_dir()

    def get_access_token(self) -> str:
        """
        Login to Copilot with retry 3 times.

        Returns:
            str: The GitHub access token.

        Raises:
            GetAccessTokenError: If unable to obtain an access token after retries.
        """
        try:
            saved_token: Final = _read_token_file(self.access_token_file).strip()
            if saved_token:
                return saved_token
        except OSError:
            verbose_logger.warning("No existing access token found or error reading file")
        except ValueError as e:
            verbose_logger.warning("Ignoring %s, not a text access token: %s", self.access_token_file, e)

        if not can_block_current_thread():
            from .github_host import SHARED_LOGIN_URL_ENV_VARS

            raise GetAccessTokenError(
                message=(
                    "GitHub Copilot device-code login needs a human and cannot run inside a running event loop "
                    "or a worker thread (for example the LiteLLM proxy). Log in once outside the proxy with "
                    '`python -c "from litellm.llms.github_copilot.authenticator import Authenticator; '
                    'Authenticator().get_access_token()"` and mount the resulting access-token file into '
                    "the proxy, or set GITHUB_COPILOT_TOKEN_DIR to a directory that already holds it. The file "
                    "does not record where the login happened. For a GHE.com login, run that command with "
                    "GITHUB_COPILOT_DEVICE_CODE_URL=https://<tenant>.ghe.com/login/device/code and "
                    "GITHUB_COPILOT_ACCESS_TOKEN_URL=https://<tenant>.ghe.com/login/oauth/access_token, and keep "
                    f"{' or '.join(SHARED_LOGIN_URL_ENV_VARS)} set to that tenant on the proxy. Without them the "
                    "login and the proxy both use github.com."
                ),
                status_code=401,
            )

        for attempt in range(3):
            verbose_logger.debug("Access token acquisition attempt %s/3", attempt + 1)
            try:
                access_token = self._login()
                try:
                    with open(self.access_token_file, "w") as f:
                        f.write(access_token)
                except OSError:
                    verbose_logger.error("Error saving access token to file")
                return access_token
            except (GetDeviceCodeError, GetAccessTokenError) as e:
                verbose_logger.warning("Failed attempt %s: %s", attempt + 1, e)
                continue

        raise GetAccessTokenError(
            message="Failed to get access token after 3 attempts",
            status_code=401,
        )

    def get_api_key(self) -> str:
        """Return the stored GitHub access token, loading it with device flow when needed."""
        return self.get_access_token()

    def get_api_base(self) -> str | None:
        """Return the Copilot API endpoint for a stored token without starting device flow."""
        from .github_host import github_host_endpoints, shared_login_github_host

        endpoints: Final = github_host_endpoints(shared_login_github_host())
        access_token: Final = self._stored_access_token()
        looked_up: Final = None if access_token is None else _copilot_api_base_for_token(access_token, endpoints)
        if looked_up is not None or endpoints.host == GITHUB_COPILOT_DEFAULT_HOST:
            return looked_up
        return os.getenv("GITHUB_COPILOT_API_BASE") or endpoints.default_copilot_api_base

    @asynccontextmanager
    async def apinned_api_base(self) -> AsyncGenerator[None, None]:
        """Look up the Copilot endpoint in a worker thread and pin the outcome to the enclosed call, so the sync provider resolution inside it never does the lookup on the event loop."""
        from .github_host import github_host_endpoints, shared_login_github_host

        endpoints: Final = github_host_endpoints(shared_login_github_host())
        access_token: Final = self._stored_access_token()
        if access_token is None:
            yield
            return
        outer_lookup: Final = _REQUEST_API_BASE_LOOKUP.set(None)
        try:
            looked_up: Final = await _alookup_api_base(access_token, endpoints)
            _ = _REQUEST_API_BASE_LOOKUP.set((_api_base_cache_key(access_token, endpoints), looked_up))
            yield
        finally:
            _REQUEST_API_BASE_LOOKUP.reset(outer_lookup)

    def _stored_access_token(self) -> str | None:
        try:
            access_token: Final = _read_token_file(self.access_token_file).strip()
        except (OSError, ValueError):
            return None
        return access_token or None

    def _ensure_token_dir(self) -> None:
        """Ensure the token directory exists."""
        if not os.path.exists(self.token_dir):
            os.makedirs(self.token_dir, exist_ok=True)

    def _get_github_headers(self, access_token: str | None = None) -> dict[str, str]:
        """
        Generate standard GitHub headers for API requests.

        Args:
            access_token: Optional access token to include in the headers.

        Returns:
            Dict[str, str]: Headers for GitHub API requests.
        """
        return github_api_headers(access_token)

    def _get_device_code(self) -> _DeviceCode:
        """
        Get a device code for GitHub authentication.

        Returns:
            Dict[str, str]: Device code information.

        Raises:
            GetDeviceCodeError: If unable to get a device code.
        """
        try:
            sync_client: Final = get_httpx_client()
            device_code_url: Final = os.getenv("GITHUB_COPILOT_DEVICE_CODE_URL", DEFAULT_GITHUB_DEVICE_CODE_URL)
            client_id: Final = os.getenv("GITHUB_COPILOT_CLIENT_ID", DEFAULT_GITHUB_CLIENT_ID)
            resp: Final = sync_client.post(
                device_code_url,
                headers=self._get_github_headers(),
                json={"client_id": client_id, "scope": "read:user"},
            )
            resp.raise_for_status()
            resp_json: Final = _JSON_OBJECT.validate_python(resp.json())

            required_fields: Final = ("device_code", "user_code", "verification_uri")
            missing_fields: Final = [field for field in required_fields if field not in resp_json]
            if missing_fields:
                verbose_logger.error("Response missing required fields: %s", missing_fields)
                raise GetDeviceCodeError(
                    message="Response missing required fields",
                    status_code=400,
                )

            return _DEVICE_CODE.validate_python(resp_json)
        except httpx.HTTPStatusError as e:
            verbose_logger.error("HTTP error getting device code: %s", e)
            raise GetDeviceCodeError(
                message=f"Failed to get device code: {e}",
                status_code=400,
            )
        except json.JSONDecodeError as e:
            verbose_logger.error("Error decoding JSON response: %s", e)
            raise GetDeviceCodeError(
                message=f"Failed to decode device code response: {e}",
                status_code=400,
            )
        except ValidationError as e:
            raise GetDeviceCodeError(
                message=f"Failed to get device code: {parse_failure_reason(e)}",
                status_code=400,
            ) from None
        except Exception as e:
            verbose_logger.error("Unexpected error getting device code: %s", e)
            raise GetDeviceCodeError(
                message=f"Failed to get device code: {e}",
                status_code=400,
            )

    def _poll_for_access_token(self, device_code: str) -> str:
        """
        Poll for an access token after user authentication.

        Args:
            device_code: The device code to use for polling.

        Returns:
            str: The access token.

        Raises:
            GetAccessTokenError: If unable to get an access token.
        """
        sync_client: Final = get_httpx_client()
        max_attempts: Final = 12  # 1 minute (12 * 5 seconds)

        access_token_url: Final = os.getenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", DEFAULT_GITHUB_ACCESS_TOKEN_URL)
        client_id: Final = os.getenv("GITHUB_COPILOT_CLIENT_ID", DEFAULT_GITHUB_CLIENT_ID)

        for attempt in range(max_attempts):
            try:
                resp = sync_client.post(
                    access_token_url,
                    headers=self._get_github_headers(),
                    json={
                        "client_id": client_id,
                        "device_code": device_code,
                        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    },
                )
                resp.raise_for_status()
                resp_json = _JSON_OBJECT.validate_python(resp.json())
                poll_result = _ACCESS_TOKEN_POLL.validate_python(resp_json)

                if "access_token" in poll_result:
                    verbose_logger.info("Authentication successful!")
                    return poll_result["access_token"]
                elif "error" in poll_result and poll_result.get("error") == "authorization_pending":
                    verbose_logger.debug("Authorization pending (attempt %s/%s)", attempt + 1, max_attempts)
                else:
                    verbose_logger.warning(
                        "Unexpected access token response, error=%s, fields=%s",
                        poll_result.get("error"),
                        sorted(resp_json),
                    )
            except httpx.HTTPStatusError as e:
                verbose_logger.error("HTTP error polling for access token: %s", e)
                raise GetAccessTokenError(
                    message=f"Failed to get access token: {e}",
                    status_code=400,
                )
            except json.JSONDecodeError as e:
                verbose_logger.error("Error decoding JSON response: %s", e)
                raise GetAccessTokenError(
                    message=f"Failed to decode access token response: {e}",
                    status_code=400,
                )
            except ValidationError as e:
                raise GetAccessTokenError(
                    message=f"Failed to get access token: {parse_failure_reason(e)}",
                    status_code=400,
                ) from None
            except Exception as e:
                verbose_logger.error("Unexpected error polling for access token: %s", e)
                raise GetAccessTokenError(
                    message=f"Failed to get access token: {e}",
                    status_code=400,
                )

            time.sleep(5)

        raise GetAccessTokenError(
            message="Timed out waiting for user to authorize the device",
            status_code=400,
        )

    def _login(self) -> str:
        """
        Login to GitHub Copilot using device code flow.

        Returns:
            str: The GitHub access token.

        Raises:
            GetDeviceCodeError: If unable to get a device code.
            GetAccessTokenError: If unable to get an access token.
        """
        device_code_info: Final = self._get_device_code()

        device_code: Final = device_code_info["device_code"]
        user_code: Final = device_code_info["user_code"]
        verification_uri: Final = device_code_info["verification_uri"]

        print(  # noqa: T201
            f"Please visit {verification_uri} and enter code {user_code} to authenticate.",
            # When this is running in docker, it may not be flushed immediately
            # so we force flush to ensure the user sees the message
            flush=True,
        )

        return self._poll_for_access_token(device_code)
