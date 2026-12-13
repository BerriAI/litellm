import asyncio
import builtins
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from redis.exceptions import AuthenticationError

from litellm._logging import verbose_logger
from litellm._redis_credential_provider import ElastiCacheIAMCredentialProvider, RefreshingPasswordCredentialProvider


class _FakeCredentials:
    def __init__(self, access_key: str) -> None:
        self.access_key = access_key
        self.secret_key = "synthetic-secret"
        self.token = "synthetic-session-token"

    def get_frozen_credentials(self):
        return self


class _RotatingFakeCredentials:
    def __init__(self) -> None:
        self.calls = 0

    def __bool__(self) -> bool:
        return False

    def get_frozen_credentials(self):
        self.calls += 1
        return SimpleNamespace(
            access_key=f"AKIA-SYNTHETIC-{self.calls}",
            secret_key="synthetic-secret",
            token="synthetic-session-token",
        )


class _FakeResolver:
    def __init__(self, credentials: _FakeCredentials | _RotatingFakeCredentials | None) -> None:
        self.credentials = credentials
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.credentials


def test_elasticache_provider_signs_expected_query():
    resolver = _FakeResolver(_FakeCredentials("AKIA-SYNTHETIC"))
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="cache.example.com",
        region="us-east-1",
        credentials_resolver=resolver,
    )

    user_name, token = provider.get_credentials()
    parsed = urlsplit("https://" + token)
    query = parse_qs(parsed.query)

    assert user_name == "iam-user"
    assert parsed.netloc == "cache.example.com"
    assert query["Action"] == ["connect"]
    assert query["User"] == ["iam-user"]
    assert query["X-Amz-Expires"] == ["900"]
    assert "elasticache" in query["X-Amz-Credential"][0]
    assert query["X-Amz-Credential"][0].split("/")[2] == "us-east-1"
    assert not token.startswith("https://")


def test_elasticache_provider_resolves_credentials_once_but_refreshes_signature():
    rotating_credentials = _RotatingFakeCredentials()
    resolver = _FakeResolver(rotating_credentials)
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="cache.example.com",
        region="us-east-1",
        credentials_resolver=resolver,
    )

    first = provider.get_credentials()
    second = provider.get_credentials()
    async_result = asyncio.run(provider.get_credentials_async())

    assert first[0] == second[0] == async_result[0] == "iam-user"
    assert first[1] != second[1]
    assert async_result[1] != second[1]
    assert resolver.calls == 1
    assert rotating_credentials.calls == 3


def test_elasticache_provider_uses_botocore_session_credentials(monkeypatch):
    credentials = _FakeCredentials("AKIA-SYNTHETIC")
    monkeypatch.setattr("botocore.session.get_session", lambda: SimpleNamespace(get_credentials=lambda: credentials))
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="cache.example.com",
        region="us-east-1",
    )

    user_name, token = provider.get_credentials()

    assert user_name == "iam-user"
    assert "AKIA-SYNTHETIC" in token


def test_elasticache_provider_reports_missing_botocore(monkeypatch):
    original_import = builtins.__import__

    def import_without_botocore(name, *args, **kwargs):
        if name == "botocore.session":
            raise ImportError("synthetic missing dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "botocore.session", raising=False)
    monkeypatch.setattr(builtins, "__import__", import_without_botocore)
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="cache.example.com",
        region="us-east-1",
    )

    with pytest.raises(ImportError, match="pip install boto3"):
        provider.get_credentials()


def test_elasticache_provider_reports_missing_credentials():
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="cache.example.com",
        region="us-east-1",
        credentials_resolver=_FakeResolver(None),
    )

    with pytest.raises(RuntimeError, match="Unable to resolve AWS credentials"):
        provider.get_credentials()


def test_elasticache_provider_reports_missing_signing_dependency(monkeypatch):
    original_import = builtins.__import__

    def import_without_botocore_auth(name, *args, **kwargs):
        if name == "botocore.auth":
            raise ImportError("synthetic missing dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "botocore.auth", raising=False)
    monkeypatch.setattr(builtins, "__import__", import_without_botocore_auth)
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="cache.example.com",
        region="us-east-1",
        credentials_resolver=_FakeResolver(_FakeCredentials("AKIA-SYNTHETIC")),
    )

    with pytest.raises(ImportError, match="pip install boto3"):
        provider.get_credentials()


def test_elasticache_provider_recovers_after_a_failed_resolution():
    resolver = _FakeResolver(None)
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="cache.example.com",
        region="us-east-1",
        credentials_resolver=resolver,
    )

    with pytest.raises(RuntimeError, match="Unable to resolve AWS credentials"):
        provider.get_credentials()

    resolver.credentials = _FakeCredentials("AKIA-SYNTHETIC")
    user_name, token = provider.get_credentials()

    assert user_name == "iam-user"
    assert token
    assert resolver.calls == 2


@pytest.mark.parametrize(
    "provider_kwargs, expected_operation_params",
    [
        pytest.param({}, frozenset({"Action", "User"}), id="default_is_self_designed"),
        pytest.param({"is_serverless": False}, frozenset({"Action", "User"}), id="self_designed"),
        pytest.param({"is_serverless": True}, frozenset({"Action", "User", "ResourceType"}), id="serverless"),
    ],
)
def test_elasticache_provider_signs_resource_type_only_for_serverless(provider_kwargs, expected_operation_params):
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="cache-name",
        region="us-east-1",
        credentials_resolver=_FakeResolver(_FakeCredentials("AKIA-SYNTHETIC")),
        **provider_kwargs,
    )

    _, token = provider.get_credentials()
    query_string = urlsplit("https://" + token).query
    param_names = tuple(pair.split("=", 1)[0] for pair in query_string.split("&"))
    first_auth_param = next(i for i, name in enumerate(param_names) if name.startswith("X-Amz-"))
    query = parse_qs(query_string)

    assert frozenset(param_names[:first_auth_param]) == expected_operation_params
    assert all(name.startswith("X-Amz-") for name in param_names[first_auth_param:])
    assert query.get("ResourceType") == (["ServerlessCache"] if "ResourceType" in expected_operation_params else None)
    assert query["X-Amz-Signature"]


def test_elasticache_provider_lowercases_the_cache_name():
    provider = ElastiCacheIAMCredentialProvider(
        user_name="iam-user",
        cache_name="Mixed-Case-Cache",
        region="us-east-1",
        credentials_resolver=_FakeResolver(_FakeCredentials("AKIA-SYNTHETIC")),
    )

    _, token = provider.get_credentials()

    assert urlsplit("https://" + token).netloc == "mixed-case-cache"


def test_elasticache_provider_encodes_reserved_characters_in_the_user_name():
    user_name = "iam user/with+reserved&chars"
    provider = ElastiCacheIAMCredentialProvider(
        user_name=user_name,
        cache_name="cache-name",
        region="us-east-1",
        credentials_resolver=_FakeResolver(_FakeCredentials("AKIA-SYNTHETIC")),
    )

    returned_user_name, token = provider.get_credentials()
    query = parse_qs(urlsplit("https://" + token).query)

    assert returned_user_name == user_name
    assert query["User"] == [user_name]
    assert query["Action"] == ["connect"]


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Secret:
    """A secret store whose value can rotate or whose read can fail."""

    def __init__(self, value: str | None) -> None:
        self.value = value
        self.error: Exception | None = None
        self.asked: list[str] = []

    def __call__(self, secret_name: str) -> str | None:
        self.asked.append(secret_name)
        if self.error is not None:
            raise self.error
        return self.value


def _refreshing_provider(
    secret: _Secret, clock: _Clock, username: str | None = None
) -> RefreshingPasswordCredentialProvider:
    return RefreshingPasswordCredentialProvider(
        secret_name="CACHE_PASSWORD",
        read=secret,
        refresh_seconds=30.0,
        username=username,
        clock=clock,
        read_wait_seconds=30.0,
    )


def test_refreshing_password_provider_picks_up_a_rotated_password_after_the_reuse_window() -> None:
    secret, clock = _Secret("before-rotation"), _Clock()
    provider = _refreshing_provider(secret, clock)

    first = provider.get_credentials()
    secret.value = "after-rotation"
    clock.now += 29.0
    inside_window = provider.get_credentials()
    clock.now += 1.0
    after_window = provider.get_credentials()

    assert (first, inside_window, after_window, secret.asked) == (
        ("before-rotation",),
        ("before-rotation",),
        ("after-rotation",),
        ["CACHE_PASSWORD", "CACHE_PASSWORD"],
    )


@pytest.mark.parametrize(
    ("failure", "value"),
    [(RuntimeError("secret manager is down"), None), (None, None), (None, "")],
    ids=["read raises", "no secret", "empty secret"],
)
def test_refreshing_password_provider_keeps_the_last_password_until_a_read_works_again(
    failure: Exception | None, value: str | None
) -> None:
    secret, clock = _Secret("last-good"), _Clock()
    provider = _refreshing_provider(secret, clock)
    provider.get_credentials()

    secret.value, secret.error = value, failure
    clock.now += 30.0
    during_outage = provider.get_credentials()
    still_inside_window = provider.get_credentials()
    secret.value, secret.error = "rotated", None
    clock.now += 30.0
    after_recovery = provider.get_credentials()

    assert (during_outage, still_inside_window, after_recovery, len(secret.asked)) == (
        ("last-good",),
        ("last-good",),
        ("rotated",),
        3,
    )


def test_refreshing_password_provider_warns_once_per_outage_and_never_logs_the_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret, clock = _Secret("last-good-password"), _Clock()
    provider = _refreshing_provider(secret, clock)
    provider.get_credentials()
    secret.error = RuntimeError("denied for last-good-password")

    with caplog.at_level("WARNING", logger="LiteLLM"):
        for _ in range(3):
            clock.now += 30.0
            provider.get_credentials()

    warnings = [record.getMessage() for record in caplog.records if "password refresh" in record.getMessage()]
    assert len(warnings) == 1
    assert "CACHE_PASSWORD" in warnings[0]
    assert "last-good-password" not in caplog.text


def test_refreshing_password_provider_fails_the_connection_when_no_password_was_ever_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = _refreshing_provider(_Secret(None), _Clock())

    with caplog.at_level("WARNING", logger="LiteLLM"), pytest.raises(AuthenticationError, match="CACHE_PASSWORD"):
        provider.get_credentials()

    assert "No password was read yet" in caplog.text, caplog.text
    assert "Keeping the last password" not in caplog.text, caplog.text


def test_refreshing_password_provider_seed_is_used_first_and_never_replaces_a_read_password() -> None:
    secret, clock = _Secret("from-secret-manager"), _Clock()
    provider = _refreshing_provider(secret, clock)

    provider.seed("read-at-startup")
    seeded = provider.get_credentials()
    clock.now += 30.0
    refreshed = provider.get_credentials()
    provider.seed("stale-startup-value")

    assert (seeded, refreshed, provider.get_credentials(), len(secret.asked)) == (
        ("read-at-startup",),
        ("from-secret-manager",),
        ("from-secret-manager",),
        1,
    )


def test_refreshing_password_provider_sends_the_username_with_the_password() -> None:
    provider = _refreshing_provider(_Secret("secret-value"), _Clock(), username="cache-user")

    assert provider.get_credentials() == ("cache-user", "secret-value")
    assert asyncio.run(provider.get_credentials_async()) == ("cache-user", "secret-value")


def test_refreshing_password_provider_reads_once_for_connections_opened_together() -> None:
    release = threading.Event()
    asked: list[str] = []

    def slow_read(secret_name: str) -> str:
        asked.append(secret_name)
        release.wait(timeout=5)
        return "shared-password"

    provider = RefreshingPasswordCredentialProvider(
        secret_name="CACHE_PASSWORD", read=slow_read, refresh_seconds=30.0, clock=_Clock()
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        connections = [pool.submit(provider.get_credentials) for _ in range(8)]
        release.set()
        credentials = [connection.result(timeout=5) for connection in connections]

    assert credentials == [("shared-password",)] * 8
    assert asked == ["CACHE_PASSWORD"]


def test_refreshing_password_provider_gives_connections_opened_during_a_read_the_password_it_returns() -> None:
    release, read_started = threading.Event(), threading.Event()
    secret, clock = _Secret("retired"), _Clock()

    def read(secret_name: str) -> str | None:
        if secret.asked:
            read_started.set()
            release.wait(timeout=5)
        return secret(secret_name)

    provider = RefreshingPasswordCredentialProvider(
        secret_name="CACHE_PASSWORD", read=read, refresh_seconds=30.0, clock=clock, read_wait_seconds=5.0
    )
    provider.get_credentials()
    secret.value = "rotated"
    clock.now += 31.0
    with ThreadPoolExecutor(max_workers=8) as pool:
        first = pool.submit(provider.get_credentials)
        started = read_started.wait(timeout=5)
        during_the_read = [pool.submit(provider.get_credentials) for _ in range(7)]
        time.sleep(0.2)
        release.set()
        credentials = [connection.result(timeout=5) for connection in (first, *during_the_read)]

    assert started, "the read never began"
    assert credentials == [("rotated",)] * 8
    assert len(secret.asked) == 2


def test_refreshing_password_provider_reads_again_after_a_read_thread_fails_to_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret, clock = _Secret("retired"), _Clock()
    provider = _refreshing_provider(secret, clock)
    provider.get_credentials()
    secret.value = "rotated"
    clock.now += 31.0

    def no_thread(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", no_thread)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            provider.get_credentials()

    assert (provider.get_credentials(), provider.read_credentials()) == (("rotated",), ("rotated",))


def test_refreshing_password_provider_stops_waiting_for_a_slow_read_and_uses_the_last_password() -> None:
    release = threading.Event()
    secret, clock = _Secret("last-good"), _Clock()

    def read(secret_name: str) -> str | None:
        if secret.asked:
            release.wait(timeout=5)
        return secret(secret_name)

    provider = RefreshingPasswordCredentialProvider(
        secret_name="CACHE_PASSWORD", read=read, refresh_seconds=30.0, clock=clock, read_wait_seconds=0.0
    )
    provider.get_credentials()
    secret.value = "rotated"
    clock.now += 30.0

    while_the_read_hangs = provider.get_credentials()
    release.set()

    assert (while_the_read_hangs, provider.read_credentials()) == (("last-good",), ("rotated",))


def test_refreshing_password_provider_stops_waiting_for_a_hung_first_read_with_an_authentication_error() -> None:
    release, read_started = threading.Event(), threading.Event()

    def hung_read(secret_name: str) -> str:
        read_started.set()
        release.wait(timeout=5)
        return "late-password"

    provider = RefreshingPasswordCredentialProvider(
        secret_name="CACHE_PASSWORD",
        read=hung_read,
        refresh_seconds=30.0,
        clock=_Clock(),
        longest_read_wait_seconds=0.0,
    )
    try:
        with pytest.raises(AuthenticationError, match="did not finish"):
            provider.get_credentials()
        with pytest.raises(AuthenticationError, match="did not finish"):
            provider.read_credentials()
    finally:
        release.set()

    assert read_started.wait(timeout=5), "the read never began"


def test_refreshing_password_provider_answers_a_timed_read_with_the_last_password_while_a_read_hangs() -> None:
    release = threading.Event()

    def hung_read(secret_name: str) -> str:
        release.wait(timeout=5)
        return "rotated"

    provider = RefreshingPasswordCredentialProvider(
        secret_name="CACHE_PASSWORD",
        read=hung_read,
        refresh_seconds=30.0,
        clock=_Clock(),
        longest_read_wait_seconds=0.0,
    )
    provider.seed("last-good")
    try:
        while_the_read_hangs = provider.read_credentials()
    finally:
        release.set()

    assert while_the_read_hangs == ("last-good",)


def test_refreshing_password_provider_logs_a_secret_manager_outage_once(caplog: pytest.LogCaptureFixture) -> None:
    secret, clock = _Secret("last-good"), _Clock()

    def read(secret_name: str) -> str | None:
        if secret.error is not None:
            verbose_logger.error("secret manager client could not reach the service for %s", secret_name)
        return secret(secret_name)

    provider = RefreshingPasswordCredentialProvider(
        secret_name="CACHE_PASSWORD", read=read, refresh_seconds=30.0, clock=clock, read_wait_seconds=30.0
    )
    provider.get_credentials()
    secret.error = RuntimeError("connection refused")

    with caplog.at_level("WARNING", logger="LiteLLM"):
        for _ in range(4):
            clock.now += 30.0
            provider.get_credentials()
        secret.error = None
        clock.now += 30.0
        provider.get_credentials()
        secret.error = RuntimeError("connection refused")
        clock.now += 30.0
        provider.get_credentials()

    client_errors = [record for record in caplog.records if "could not reach the service" in record.getMessage()]
    refresh_warnings = [record for record in caplog.records if "password refresh could not read" in record.getMessage()]
    assert (len(client_errors), len(refresh_warnings), len(secret.asked)) == (2, 2, 7)


def test_refreshing_password_provider_reads_now_for_a_client_that_asks_on_a_timer() -> None:
    secret, clock = _Secret("before-rotation"), _Clock()
    provider = _refreshing_provider(secret, clock)
    provider.get_credentials()
    secret.value = "after-rotation"

    timed_read = provider.read_credentials()
    secret.error = RuntimeError("secret manager is down")

    assert (timed_read, provider.read_credentials(), provider.get_credentials()) == (
        ("after-rotation",),
        ("after-rotation",),
        ("after-rotation",),
    )
    assert provider.refresh_seconds == 30.0
