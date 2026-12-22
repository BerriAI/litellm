import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.constants import HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS
from litellm.exceptions import Timeout
from litellm.litellm_core_utils.asyncify import can_block_current_thread, wait_for_a_human
from litellm.litellm_core_utils.request_timeout_resolver import get_configured_request_timeout
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # its params arg is a bare dict in http_handler
    get_httpx_client,
)

from .common_utils import (
    CHATGPT_API_BASE,
    CHATGPT_AUTH_BASE,
    CHATGPT_CLIENT_ID,
    CHATGPT_DEVICE_CODE_URL,
    CHATGPT_DEVICE_TOKEN_URL,
    CHATGPT_DEVICE_VERIFY_URL,
    CHATGPT_OAUTH_TOKEN_URL,
    ChatGPTAuthError,
    GetAccessTokenError,
    GetDeviceCodeError,
    JsonObject,
    RefreshAccessTokenError,
    decode_jwt_claims,
    extract_chatgpt_account_id,
)

if TYPE_CHECKING:
    from litellm.types.router import GenericLiteLLMParams

TOKEN_EXPIRY_SKEW_SECONDS: Final = 60
TOKEN_REFRESH_TIMEOUT_SECONDS: Final = 30
DEVICE_CODE_TIMEOUT_SECONDS: Final = 15 * 60
DEVICE_CODE_COOLDOWN_SECONDS: Final = 5 * 60
DEVICE_CODE_POLL_SLEEP_SECONDS: Final = 5

_JSON_OBJECT_ADAPTER: Final = TypeAdapter(JsonObject)


def _optional_str(value: JsonValue | None) -> str | None:
    return value if isinstance(value, str) else None


def access_token_expires_at(token: str) -> int | None:
    exp: Final = decode_jwt_claims(token).get("exp")
    if isinstance(exp, (int, float)):
        return int(exp)
    return None


def get_chatgpt_auth_file(
    litellm_params: "Mapping[str, object] | GenericLiteLLMParams | None",
) -> str | None:
    if litellm_params is None:
        return None
    value: Final = (
        litellm_params.get("chatgpt_auth_file")
        if isinstance(litellm_params, Mapping)
        else litellm_params.chatgpt_auth_file
    )
    if not isinstance(value, str) or not value:
        return None
    return os.path.abspath(os.path.expanduser(value))


@lru_cache(maxsize=128)
def get_cached_authenticator(auth_file: str) -> "Authenticator":
    return Authenticator(auth_file=auth_file)


def resolve_chatgpt_authenticator(
    litellm_params: "Mapping[str, object] | GenericLiteLLMParams | None", default: "Authenticator"
) -> "Authenticator":
    auth_file: Final = get_chatgpt_auth_file(litellm_params)
    return get_cached_authenticator(auth_file) if auth_file else default


def _token_refresh_timeout() -> httpx.Timeout:
    configured: Final = get_configured_request_timeout()
    seconds: Final = (
        TOKEN_REFRESH_TIMEOUT_SECONDS if configured is None else min(configured, TOKEN_REFRESH_TIMEOUT_SECONDS)
    )
    return httpx.Timeout(seconds, connect=HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS)


class Authenticator:
    def __init__(self, auth_file: str | None = None) -> None:
        default_auth_file: Final = os.path.join(
            os.getenv("CHATGPT_TOKEN_DIR", os.path.expanduser("~/.config/litellm/chatgpt")),
            os.getenv("CHATGPT_AUTH_FILE", "auth.json"),
        )
        self.auth_file = os.path.abspath(os.path.expanduser(auth_file or default_auth_file))
        self.token_dir = os.path.dirname(self.auth_file)

    def get_api_base(self) -> str:
        return os.getenv("CHATGPT_API_BASE") or os.getenv("OPENAI_CHATGPT_API_BASE") or CHATGPT_API_BASE

    def get_access_token(self) -> str:
        auth_data: Final = self._read_auth_file()
        if auth_data:
            access_token: Final = _optional_str(auth_data.get("access_token"))
            if access_token and not self._is_token_expired(auth_data, access_token):
                return access_token
            refresh_token: Final = _optional_str(auth_data.get("refresh_token"))
            if refresh_token:
                try:
                    refreshed: Final = self._refresh_tokens(refresh_token)
                    return refreshed["access_token"]
                except RefreshAccessTokenError as exc:
                    verbose_logger.warning("ChatGPT refresh token failed, re-login required: %s", exc)

        if not can_block_current_thread():
            raise GetAccessTokenError(
                message=(
                    "ChatGPT device-code login needs a human and cannot run inside a running event loop "
                    "or a worker thread (for example the LiteLLM proxy). Log in once outside the proxy with "
                    '`python -c "from litellm.llms.chatgpt.authenticator import Authenticator; '
                    'Authenticator().get_access_token()"` and mount the resulting auth.json into the proxy, '
                    "or set CHATGPT_TOKEN_DIR to a directory that already holds it."
                ),
                status_code=401,
            )

        cooldown_remaining: Final = self._get_device_code_cooldown_remaining(auth_data)
        if cooldown_remaining > 0:
            token: Final = wait_for_a_human(lambda: self._wait_for_access_token(cooldown_remaining))
            if token:
                return token

        tokens: Final = wait_for_a_human(self._login_device_code)
        return tokens["access_token"]

    def get_account_id(self, access_token: str | None = None) -> str | None:
        return self._account_id(access_token, persist_derived=True)

    def read_account_id(self, access_token: str | None = None) -> str | None:
        return self._account_id(access_token, persist_derived=False)

    def _account_id(self, access_token: str | None, persist_derived: bool) -> str | None:
        auth_data: Final = self._read_auth_file()
        if access_token and (not auth_data or auth_data.get("access_token") != access_token):
            return extract_chatgpt_account_id(access_token)
        if not auth_data:
            return None
        account_id: Final = _optional_str(auth_data.get("account_id"))
        if account_id:
            return account_id
        id_token: Final = auth_data.get("id_token")
        saved_access_token: Final = auth_data.get("access_token")
        derived: Final = extract_chatgpt_account_id(_optional_str(id_token or saved_access_token))
        if derived and persist_derived:
            self._write_auth_file({**auth_data, "account_id": derived})
        return derived

    def _ensure_token_dir(self) -> None:
        if not os.path.exists(self.token_dir):
            os.makedirs(self.token_dir, exist_ok=True)

    def _read_auth_file(self) -> JsonObject | None:
        try:
            with open(self.auth_file, "r") as f:
                return _JSON_OBJECT_ADAPTER.validate_python(json.load(f))
        except OSError:
            return None
        except (json.JSONDecodeError, ValidationError) as exc:
            verbose_logger.warning("Invalid ChatGPT auth file: %s", exc)
            return None

    def _write_auth_file(self, data: JsonObject) -> None:
        try:
            self._ensure_token_dir()
            with open(self.auth_file, "w") as f:
                json.dump(data, f)
        except OSError as exc:
            verbose_logger.error("Failed to write ChatGPT auth file: %s", exc)

    def _is_token_expired(self, auth_data: JsonObject, access_token: str) -> bool:
        stored_expires_at: Final = auth_data.get("expires_at")
        if isinstance(stored_expires_at, (int, float)):
            return time.time() >= float(stored_expires_at) - TOKEN_EXPIRY_SKEW_SECONDS
        derived_expires_at: Final = self._get_expires_at(access_token)
        if derived_expires_at:
            self._write_auth_file({**auth_data, "expires_at": derived_expires_at})
        if derived_expires_at is None:
            return True
        return time.time() >= float(derived_expires_at) - TOKEN_EXPIRY_SKEW_SECONDS

    def _get_expires_at(self, token: str) -> int | None:
        return access_token_expires_at(token)

    def _login_device_code(self) -> dict[str, str]:
        cooldown_remaining: Final = self._get_device_code_cooldown_remaining(self._read_auth_file())
        if cooldown_remaining > 0:
            token: Final = self._wait_for_access_token(cooldown_remaining)
            if token:
                return {"access_token": token}

        device_code: Final = self._request_device_code()
        self._record_device_code_request()
        print(  # noqa: T201
            "Sign in with ChatGPT using device code:\n"
            f"1) Visit {CHATGPT_DEVICE_VERIFY_URL}\n"
            f"2) Enter code: {device_code['user_code']}\n"
            "Device codes are a common phishing target. Never share this code.",
            flush=True,
        )
        auth_code: Final = self._poll_for_authorization_code(device_code)
        tokens: Final = self._exchange_code_for_tokens(auth_code)
        auth_data: Final = self._build_auth_record(tokens)
        self._write_auth_file(auth_data)
        return tokens

    def _request_device_code(self) -> dict[str, str]:
        try:
            client: Final = get_httpx_client()
            resp: Final = client.post(
                CHATGPT_DEVICE_CODE_URL,
                json={"client_id": CHATGPT_CLIENT_ID},
            )
            resp.raise_for_status()
            data: Final = _JSON_OBJECT_ADAPTER.validate_python(resp.json())
        except httpx.HTTPStatusError as exc:
            raise GetDeviceCodeError(
                message=f"Failed to request device code: {exc}",
                status_code=exc.response.status_code,
            )
        except Exception as exc:
            raise GetDeviceCodeError(
                message=f"Failed to request device code: {exc}",
                status_code=400,
            )

        device_auth_id: Final = _optional_str(data.get("device_auth_id"))
        user_code: Final = _optional_str(data.get("user_code") or data.get("usercode"))
        interval: Final = data.get("interval")
        if not device_auth_id or not user_code:
            raise GetDeviceCodeError(
                message="Device code response is missing device_auth_id or user_code",
                status_code=400,
            )
        return {
            "device_auth_id": device_auth_id,
            "user_code": user_code,
            "interval": str(interval or "5"),
        }

    def _poll_for_authorization_code(self, device_code: dict[str, str]) -> dict[str, str]:
        client: Final = get_httpx_client()
        interval: Final = int(device_code.get("interval", "5"))
        start_time: Final = time.time()
        while time.time() - start_time < DEVICE_CODE_TIMEOUT_SECONDS:
            try:
                resp = client.post(
                    CHATGPT_DEVICE_TOKEN_URL,
                    json={
                        "device_auth_id": device_code["device_auth_id"],
                        "user_code": device_code["user_code"],
                    },
                )
                if resp.status_code == 200:
                    data = _JSON_OBJECT_ADAPTER.validate_python(resp.json())
                    authorization_code = _optional_str(data.get("authorization_code"))
                    code_challenge = _optional_str(data.get("code_challenge"))
                    code_verifier = _optional_str(data.get("code_verifier"))
                    if authorization_code and code_challenge and code_verifier:
                        return {
                            "authorization_code": authorization_code,
                            "code_challenge": code_challenge,
                            "code_verifier": code_verifier,
                        }
                if resp.status_code in (403, 404):
                    time.sleep(max(interval, DEVICE_CODE_POLL_SLEEP_SECONDS))
                    continue
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response else None
                if status_code in (403, 404):
                    time.sleep(max(interval, DEVICE_CODE_POLL_SLEEP_SECONDS))
                    continue
                raise GetAccessTokenError(
                    message=f"Polling failed: {exc}",
                    status_code=exc.response.status_code,
                )
            except Exception as exc:
                raise GetAccessTokenError(
                    message=f"Polling failed: {exc}",
                    status_code=400,
                )
            time.sleep(max(interval, DEVICE_CODE_POLL_SLEEP_SECONDS))

        raise GetAccessTokenError(
            message="Timed out waiting for device authorization",
            status_code=408,
        )

    def _exchange_code_for_tokens(self, code_data: dict[str, str]) -> dict[str, str]:
        try:
            client: Final = get_httpx_client()
            redirect_uri: Final = f"{CHATGPT_AUTH_BASE}/deviceauth/callback"
            body: Final = (
                "grant_type=authorization_code"
                f"&code={code_data['authorization_code']}"
                f"&redirect_uri={redirect_uri}"
                f"&client_id={CHATGPT_CLIENT_ID}"
                f"&code_verifier={code_data['code_verifier']}"
            )
            resp: Final = client.post(
                CHATGPT_OAUTH_TOKEN_URL,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                content=body,
            )
            resp.raise_for_status()
            data: Final = _JSON_OBJECT_ADAPTER.validate_python(resp.json())
        except httpx.HTTPStatusError as exc:
            raise GetAccessTokenError(
                message=f"Token exchange failed: {exc}",
                status_code=exc.response.status_code,
            )
        except Exception as exc:
            raise GetAccessTokenError(
                message=f"Token exchange failed: {exc}",
                status_code=400,
            )

        access_token: Final = _optional_str(data.get("access_token"))
        refresh_token: Final = _optional_str(data.get("refresh_token"))
        id_token: Final = _optional_str(data.get("id_token"))
        if not access_token or not refresh_token or not id_token:
            raise GetAccessTokenError(
                message="Token exchange response is missing access_token, refresh_token, or id_token",
                status_code=400,
            )
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "id_token": id_token,
        }

    def _refresh_tokens(self, refresh_token: str) -> dict[str, str]:
        try:
            client: Final = get_httpx_client()
            resp: Final = client.post(
                CHATGPT_OAUTH_TOKEN_URL,
                json={
                    "client_id": CHATGPT_CLIENT_ID,
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "scope": "openid profile email",
                },
                timeout=_token_refresh_timeout(),
            )
            resp.raise_for_status()
            data: Final = _JSON_OBJECT_ADAPTER.validate_python(resp.json())
        except httpx.HTTPStatusError as exc:
            raise RefreshAccessTokenError(
                message=f"Refresh token failed: {exc}",
                status_code=exc.response.status_code,
            )
        except Exception as exc:
            raise RefreshAccessTokenError(
                message=f"Refresh token failed: {exc}",
                status_code=400,
            )

        access_token: Final = _optional_str(data.get("access_token"))
        id_token: Final = _optional_str(data.get("id_token"))
        if not access_token or not id_token:
            raise RefreshAccessTokenError(
                message="Refresh response is missing access_token or id_token",
                status_code=400,
            )

        refreshed: Final = {
            "access_token": access_token,
            "refresh_token": _optional_str(data.get("refresh_token")) or refresh_token,
            "id_token": id_token,
        }
        account_id: Final = self.get_account_id()
        auth_data: Final = self._build_auth_record(refreshed)
        self._write_auth_file({**auth_data, "account_id": account_id} if account_id else auth_data)
        return refreshed

    def _build_auth_record(self, tokens: dict[str, str]) -> JsonObject:
        access_token: Final = tokens.get("access_token")
        id_token: Final = tokens.get("id_token")
        expires_at: Final = self._get_expires_at(access_token) if access_token else None
        account_id: Final = extract_chatgpt_account_id(id_token or access_token)
        return {
            "access_token": access_token,
            "refresh_token": tokens.get("refresh_token"),
            "id_token": id_token,
            "expires_at": expires_at,
            "account_id": account_id,
        }

    def _get_device_code_cooldown_remaining(self, auth_data: JsonObject | None) -> float:
        if not auth_data:
            return 0.0
        requested_at: Final = auth_data.get("device_code_requested_at")
        if not isinstance(requested_at, (int, float, str)):
            return 0.0
        try:
            requested_seconds: Final = float(requested_at)
        except (TypeError, ValueError):
            return 0.0
        elapsed: Final = time.time() - requested_seconds
        remaining: Final = DEVICE_CODE_COOLDOWN_SECONDS - elapsed
        return max(0.0, remaining)

    def _record_device_code_request(self) -> None:
        auth_data: Final = self._read_auth_file() or {}
        self._write_auth_file({**auth_data, "device_code_requested_at": time.time()})

    def _wait_for_access_token(self, timeout_seconds: float) -> str | None:
        deadline: Final = time.time() + timeout_seconds
        while time.time() < deadline:
            auth_data = self._read_auth_file()
            if auth_data:
                access_token = _optional_str(auth_data.get("access_token"))
                if access_token and not self._is_token_expired(auth_data, access_token):
                    return access_token
            sleep_for = min(DEVICE_CODE_POLL_SLEEP_SECONDS, max(0.0, deadline - time.time()))
            if sleep_for <= 0:
                break
            time.sleep(sleep_for)
        return None


class ChatGPTOAuthClient(Protocol):
    async def post(
        self,
        url: str,
        data: dict[str, str] | str | bytes | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        json: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        params: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        headers: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response: ...


@dataclass(frozen=True, slots=True)
class ChatGPTDeviceLogin:
    device_auth_id: str
    user_code: str
    interval: int


@dataclass(frozen=True, slots=True, repr=False)
class ChatGPTAuthorizationCode:
    authorization_code: str
    code_verifier: str


@dataclass(frozen=True, slots=True, repr=False)
class ChatGPTTokens:
    access_token: str
    refresh_token: str
    id_token: str


def new_chatgpt_oauth_client() -> ChatGPTOAuthClient:
    return get_async_httpx_client("chatgpt")


async def _apost_json_object(
    client: ChatGPTOAuthClient,
    url: str,
    failure: str,
    error_type: type[ChatGPTAuthError],
    json: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
    data: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
) -> JsonObject:
    try:
        response: Final = await client.post(url, json=json, data=data, timeout=_token_refresh_timeout())
    except httpx.HTTPStatusError as exc:
        raise error_type(
            message=f"{failure} with status {exc.response.status_code}", status_code=exc.response.status_code
        ) from None
    except (httpx.HTTPError, Timeout) as exc:
        raise error_type(message=f"{failure} ({type(exc).__name__})", status_code=502) from None
    try:
        return _JSON_OBJECT_ADAPTER.validate_python(response.json())
    except ValueError:
        raise error_type(message=f"{failure}: the response was not a JSON object", status_code=502) from None


async def astart_chatgpt_device_login(client: ChatGPTOAuthClient) -> ChatGPTDeviceLogin:
    data: Final = await _apost_json_object(
        client,
        CHATGPT_DEVICE_CODE_URL,
        "ChatGPT device code request failed",
        GetDeviceCodeError,
        json={"client_id": CHATGPT_CLIENT_ID},
    )
    device_auth_id: Final = _optional_str(data.get("device_auth_id"))
    user_code: Final = _optional_str(data.get("user_code") or data.get("usercode"))
    if not device_auth_id or not user_code:
        raise GetDeviceCodeError(message="Device code response is missing device_auth_id or user_code", status_code=502)
    return ChatGPTDeviceLogin(
        device_auth_id=device_auth_id, user_code=user_code, interval=_poll_interval_seconds(data.get("interval"))
    )


def _poll_interval_seconds(raw: JsonValue | None) -> int:
    try:
        return max(int(str(raw)), DEVICE_CODE_POLL_SLEEP_SECONDS)
    except ValueError:
        return DEVICE_CODE_POLL_SLEEP_SECONDS


async def apoll_chatgpt_device_login(
    client: ChatGPTOAuthClient, device_auth_id: str, user_code: str
) -> ChatGPTAuthorizationCode | None:
    try:
        response: Final = await client.post(
            CHATGPT_DEVICE_TOKEN_URL,
            json={"device_auth_id": device_auth_id, "user_code": user_code},
            timeout=_token_refresh_timeout(),
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (403, 404):
            return None
        raise GetAccessTokenError(
            message=f"ChatGPT device login poll failed with status {exc.response.status_code}",
            status_code=exc.response.status_code,
        ) from None
    except (httpx.HTTPError, Timeout) as exc:
        raise GetAccessTokenError(
            message=f"ChatGPT device login poll failed ({type(exc).__name__})", status_code=502
        ) from None
    if response.status_code in (403, 404):
        return None
    try:
        data: Final = _JSON_OBJECT_ADAPTER.validate_python(response.json())
    except ValueError:
        return None
    authorization_code: Final = _optional_str(data.get("authorization_code"))
    code_verifier: Final = _optional_str(data.get("code_verifier"))
    if not authorization_code or not code_verifier:
        return None
    return ChatGPTAuthorizationCode(authorization_code=authorization_code, code_verifier=code_verifier)


async def aexchange_chatgpt_authorization_code(
    client: ChatGPTOAuthClient, code: ChatGPTAuthorizationCode
) -> ChatGPTTokens:
    data: Final = await _apost_json_object(
        client,
        CHATGPT_OAUTH_TOKEN_URL,
        "ChatGPT token exchange failed",
        GetAccessTokenError,
        data={
            "grant_type": "authorization_code",
            "code": code.authorization_code,
            "redirect_uri": f"{CHATGPT_AUTH_BASE}/deviceauth/callback",
            "client_id": CHATGPT_CLIENT_ID,
            "code_verifier": code.code_verifier,
        },
    )
    access_token: Final = _optional_str(data.get("access_token"))
    refresh_token: Final = _optional_str(data.get("refresh_token"))
    id_token: Final = _optional_str(data.get("id_token"))
    if not access_token or not refresh_token or not id_token:
        raise GetAccessTokenError(
            message="Token exchange response is missing access_token, refresh_token, or id_token", status_code=502
        )
    return ChatGPTTokens(access_token=access_token, refresh_token=refresh_token, id_token=id_token)


async def arefresh_chatgpt_tokens(client: ChatGPTOAuthClient, refresh_token: str) -> ChatGPTTokens:
    data: Final = await _apost_json_object(
        client,
        CHATGPT_OAUTH_TOKEN_URL,
        "ChatGPT token refresh failed",
        RefreshAccessTokenError,
        json={
            "client_id": CHATGPT_CLIENT_ID,
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "scope": "openid profile email",
        },
    )
    access_token: Final = _optional_str(data.get("access_token"))
    id_token: Final = _optional_str(data.get("id_token"))
    if not access_token or not id_token:
        raise RefreshAccessTokenError(message="Refresh response is missing access_token or id_token", status_code=502)
    return ChatGPTTokens(
        access_token=access_token,
        refresh_token=_optional_str(data.get("refresh_token")) or refresh_token,
        id_token=id_token,
    )


def chatgpt_login_values(tokens: ChatGPTTokens) -> Mapping[str, str]:
    expires_at: Final = access_token_expires_at(tokens.access_token)
    account_id: Final = extract_chatgpt_account_id(tokens.id_token or tokens.access_token)
    return MappingProxyType(
        {
            "chatgpt_access_token": tokens.access_token,
            "chatgpt_refresh_token": tokens.refresh_token,
            "chatgpt_id_token": tokens.id_token,
            **({"chatgpt_account_id": account_id} if account_id else {}),
            **({"chatgpt_expires_at": str(expires_at)} if expires_at is not None else {}),
        }
    )
