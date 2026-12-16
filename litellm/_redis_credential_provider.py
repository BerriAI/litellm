from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as ReadStillRunning
from typing import TYPE_CHECKING, Final, Protocol
from urllib.parse import urlencode

from redis.credentials import CredentialProvider
from redis.exceptions import AuthenticationError

from litellm._logging import verbose_logger

if TYPE_CHECKING:
    from botocore.credentials import Credentials

# Azure AD scope for Redis Cache for Azure.
AZURE_REDIS_SCOPE: Final = "https://redis.azure.com/.default"

# GCP IAM tokens are valid for 1 hour. Cache for 55 minutes to refresh before expiry.
_GCP_IAM_TOKEN_TTL_SECONDS: Final = 3300

# Module-level cache shared across all GCPIAMCredentialProvider instances for the
# same service account, so multiple Redis connections on the same pod share one token.
# Keyed by service_account → (token, expiry_monotonic_timestamp).
_token_cache: Final[dict[str, tuple[str, float]]] = {}
_token_cache_lock: Final = threading.Lock()


class AzureAccessToken(Protocol):
    """The ``azure.core.credentials.AccessToken`` shape this module reads."""

    @property
    def token(self) -> str: ...


class AzureCredential(Protocol):
    """The ``azure-identity`` credential surface this module calls."""

    def get_token(self, *scopes: str) -> AzureAccessToken: ...


def generate_gcp_iam_access_token(service_account: str) -> str:
    """
    Generate GCP IAM access token for Redis authentication.

    Args:
        service_account: GCP service account in format 'projects/-/serviceAccounts/name@project.iam.gserviceaccount.com'

    Returns:
        Access token string for GCP IAM authentication
    """
    try:
        from google.cloud import iam_credentials_v1
    except ImportError:
        raise ImportError(
            "google-cloud-iam is required for GCP IAM Redis authentication. "
            "Install it with: pip install google-cloud-iam"
        )

    client: Final = iam_credentials_v1.IAMCredentialsClient()
    request: Final = iam_credentials_v1.GenerateAccessTokenRequest(
        name=service_account,
        scope=["https://www.googleapis.com/auth/cloud-platform"],
    )
    response: Final = client.generate_access_token(request=request)
    return str(response.access_token)


_generate_gcp_iam_access_token = generate_gcp_iam_access_token


def _get_cached_gcp_iam_token(service_account: str) -> str:
    """
    Return a cached GCP IAM token, refreshing only when expired.

    Uses a module-level cache shared across all GCPIAMCredentialProvider
    instances for the same service account. The threading.Lock ensures only
    one thread performs the network round-trip on expiry; all others wait
    briefly and read the fresh token (double-checked locking pattern).

    This avoids N concurrent blocking IAM refreshes when N Redis connections
    are established simultaneously (e.g. during health checks or pool warm-up),
    which would otherwise serialise inside Python's async event loop and cause
    cascading request latency.
    """
    cached = _token_cache.get(service_account)
    if cached is not None:
        token, expiry = cached
        if time.monotonic() < expiry:
            return token

    with _token_cache_lock:
        # Re-check inside the lock: another thread may have refreshed already.
        cached = _token_cache.get(service_account)
        if cached is not None:
            token, expiry = cached
            if time.monotonic() < expiry:
                return token

        token = generate_gcp_iam_access_token(service_account)
        _token_cache[service_account] = (
            token,
            time.monotonic() + _GCP_IAM_TOKEN_TTL_SECONDS,
        )
        return token


class GCPIAMCredentialProvider(CredentialProvider):
    """
    redis.credentials.CredentialProvider implementation that supplies GCP IAM tokens
    for Redis authentication, with module-level caching per service account.

    Tokens are cached for _GCP_IAM_TOKEN_TTL_SECONDS (55 min) so that repeated
    connection establishments — e.g. during connection pool warm-up or health checks —
    do not each trigger a synchronous network round-trip that would block Python's
    async event loop and cause cascading request latency.
    """

    def __init__(self, gcp_service_account: str) -> None:
        self._gcp_service_account = gcp_service_account

    def get_credentials(self) -> tuple[str]:
        token: Final = _get_cached_gcp_iam_token(self._gcp_service_account)
        return (token,)

    async def get_credentials_async(self) -> tuple[str]:
        token: Final = await asyncio.to_thread(_get_cached_gcp_iam_token, self._gcp_service_account)
        return (token,)


_SLOW_READ_WAIT_SECONDS: Final = 1.0
_LONGEST_READ_WAIT_SECONDS: Final = 20.0


class _ReadThread(threading.local):
    repeats_a_failed_read: bool = False


_READ_THREAD: Final = _ReadThread()


class _OneLogPerOutage(logging.Filter):
    """Drops what a secret manager client logs while a password refresh repeats a read that already failed."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not _READ_THREAD.repeats_a_failed_read


verbose_logger.addFilter(_OneLogPerOutage())


class RefreshingPasswordCredentialProvider(CredentialProvider):
    """Re-reads a static Redis password by its secret name, so a rotated password reaches every new connection.

    A password is reused for `refresh_seconds`. One read runs at a time, on its own thread. A connection waits for
    it at most `read_wait_seconds` before it goes on with the last password read, and at most
    `longest_read_wait_seconds` when no password was read yet. A read that fails or finds nothing keeps the last
    password read, and an outage is logged once. `longest_read_wait_seconds` stays under the native client's
    30-second fetch timeout, so a hung read never holds more than one of its threads.
    """

    def __init__(
        self,
        secret_name: str,
        read: Callable[[str], str | None],
        refresh_seconds: float,
        username: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        read_wait_seconds: float = _SLOW_READ_WAIT_SECONDS,
        longest_read_wait_seconds: float = _LONGEST_READ_WAIT_SECONDS,
    ) -> None:
        self._secret_name: Final = secret_name
        self._read: Final = read
        self._refresh_seconds: Final = refresh_seconds
        self._username: Final = username
        self._clock: Final = clock
        self._read_wait_seconds: Final = read_wait_seconds
        self._longest_read_wait_seconds: Final = longest_read_wait_seconds
        self._lock: Final = threading.Lock()
        self._held: tuple[str, float] | None = None
        self._read_is_failing: bool = False
        self._reading: Future[str] | None = None

    def seed(self, password: str) -> None:
        """Start from a password the caller already read, unless one is held."""
        with self._lock:
            if self._held is None:
                self._held = (password, self._clock() + self._refresh_seconds)

    def _fresh_password(self) -> str | None:
        held: Final = self._held
        return held[0] if held is not None and self._clock() < held[1] else None

    def _read_outcome(self) -> tuple[str | None, str]:
        _READ_THREAD.repeats_a_failed_read = self._read_is_failing
        try:
            return self._read(self._secret_name) or None, "the read returned no value"
        except Exception as error:  # noqa: BLE001  # each secret manager client raises its own SDK's errors
            return None, type(error).__name__
        finally:
            _READ_THREAD.repeats_a_failed_read = False

    def _kept(self, read: str | None, problem: str) -> str:
        with self._lock:
            if read is None and not self._read_is_failing:
                verbose_logger.warning(
                    "Redis password refresh could not read secret %s (%s). %s",
                    self._secret_name,
                    problem,
                    "Keeping the last password read."
                    if self._held is not None
                    else "No password was read yet, so new Redis connections fail until a read works.",
                )
            self._read_is_failing = read is None
            password: Final = read if read is not None else (None if self._held is None else self._held[0])
            if password is None:
                raise AuthenticationError(f"Unable to read the Redis password from secret {self._secret_name}")
            self._held = (password, self._clock() + self._refresh_seconds)
            return password

    def _run_read(self, reading: Future[str]) -> None:
        try:
            reading.set_result(self._kept(*self._read_outcome()))
        except AuthenticationError as error:
            reading.set_exception(error)
        finally:
            with self._lock:
                self._reading = None

    def _started_read(self) -> Future[str]:
        """Start a read on its own thread and publish it once the thread runs, with the lock held."""
        reading: Final = Future[str]()
        threading.Thread(target=self._run_read, args=(reading,), name="redis-password-refresh", daemon=True).start()
        self._reading = reading
        return reading

    def _password(self) -> str:
        fresh: Final = self._fresh_password()
        if fresh is not None:
            return fresh
        with self._lock:
            fresh_now: Final = self._fresh_password()
            if fresh_now is not None:
                return fresh_now
            held: Final = self._held
            reading: Final = self._reading or self._started_read()
        return self._waited(reading, held, self._longest_read_wait_seconds if held is None else self._read_wait_seconds)

    def _waited(self, reading: Future[str], held: tuple[str, float] | None, wait_seconds: float) -> str:
        try:
            return reading.result(timeout=wait_seconds)
        except ReadStillRunning:
            if held is None:
                raise AuthenticationError(
                    f"Reading the Redis password from secret {self._secret_name} did not finish in time"
                ) from None
            return held[0]

    def _credentials(self, password: str) -> tuple[str] | tuple[str, str]:
        return (self._username, password) if self._username else (password,)

    @property
    def username(self) -> str | None:
        return self._username

    @property
    def refresh_seconds(self) -> float:
        return self._refresh_seconds

    def read_credentials(self) -> tuple[str] | tuple[str, str]:
        """Credentials from a read made now, or the last password read while that read hangs, for a client that asks
        on a timer instead of once per connection."""
        with self._lock:
            held: Final = self._held
            reading: Final = self._reading or self._started_read()
        return self._credentials(self._waited(reading, held, self._longest_read_wait_seconds))

    def get_credentials(self) -> tuple[str] | tuple[str, str]:
        return self._credentials(self._password())

    async def get_credentials_async(self) -> tuple[str] | tuple[str, str]:
        return await asyncio.to_thread(self.get_credentials)


_ELASTICACHE_SERVICE_NAME: Final = "elasticache"
_ELASTICACHE_TOKEN_TTL_SECONDS: Final = 900
_ELASTICACHE_SERVERLESS_RESOURCE_TYPE: Final = "ServerlessCache"


class ElastiCacheIAMCredentialProvider(CredentialProvider):
    def __init__(
        self,
        user_name: str,
        cache_name: str,
        region: str,
        is_serverless: bool = False,
        credentials_resolver: Callable[[], Credentials | None] | None = None,
        token_lifetime_seconds: int = _ELASTICACHE_TOKEN_TTL_SECONDS,
    ) -> None:
        self._user_name = user_name
        self._cache_name = cache_name.lower()
        self._region = region
        self._is_serverless = is_serverless
        self._credentials_resolver = credentials_resolver or self._resolve_credentials
        self._credentials: Credentials | None = None
        self._token_lifetime_seconds = token_lifetime_seconds

    @staticmethod
    def _resolve_credentials() -> Credentials | None:
        try:
            import botocore.session
        except ImportError as e:
            raise ImportError(
                "botocore is required for ElastiCache IAM Redis authentication. Install it with: pip install boto3"
            ) from e

        return botocore.session.get_session().get_credentials()

    def _get_credentials(self) -> tuple[str, str]:
        credentials: Final = self._credentials if self._credentials is not None else self._credentials_resolver()
        if credentials is None:
            raise RuntimeError("Unable to resolve AWS credentials for ElastiCache IAM Redis authentication")
        self._credentials = credentials

        frozen_credentials: Final = credentials.get_frozen_credentials()

        try:
            from botocore.auth import SigV4QueryAuth
            from botocore.awsrequest import AWSRequest
        except ImportError as e:
            raise ImportError(
                "botocore is required for ElastiCache IAM Redis authentication. Install it with: pip install boto3"
            ) from e

        query: Final = urlencode(
            (
                ("Action", "connect"),
                ("User", self._user_name),
                *((("ResourceType", _ELASTICACHE_SERVERLESS_RESOURCE_TYPE),) if self._is_serverless else ()),
            )
        )
        request: Final = AWSRequest(method="GET", url=f"https://{self._cache_name}/?{query}")
        SigV4QueryAuth(
            frozen_credentials,
            _ELASTICACHE_SERVICE_NAME,
            self._region,
            expires=self._token_lifetime_seconds,
        ).add_auth(request)
        signed_url: Final = request.url
        if signed_url is None:
            raise RuntimeError("Unable to generate AWS ElastiCache IAM credentials")
        return self._user_name, signed_url.removeprefix("https://")

    def get_credentials(self) -> tuple[str, str]:
        return self._get_credentials()

    async def get_credentials_async(self) -> tuple[str, str]:
        return await asyncio.to_thread(self._get_credentials)


class AzureADCredentialProvider(CredentialProvider):
    """
    redis.credentials.CredentialProvider implementation that supplies Azure AD
    tokens for Redis authentication.

    Wraps an azure-identity credential object so the Azure SDK's internal token
    cache and silent refresh are honoured on every Redis connection. This avoids
    the static-token-baked-in-pool issue where pool-managed connections would
    fail authentication after the initial token expired (~1 hour TTL).
    """

    def __init__(self, credential: AzureCredential, username: str | None = None) -> None:
        self._credential = credential
        self._username = username

    def get_credentials(self) -> tuple[str] | tuple[str, str]:
        token: Final = self._credential.get_token(AZURE_REDIS_SCOPE).token
        if self._username:
            return (self._username, token)
        return (token,)

    async def get_credentials_async(self) -> tuple[str] | tuple[str, str]:
        token_obj: Final = await asyncio.to_thread(self._credential.get_token, AZURE_REDIS_SCOPE)
        if self._username:
            return (self._username, token_obj.token)
        return (token_obj.token,)
