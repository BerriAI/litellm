import asyncio
from typing import Final

import pytest
from redis.credentials import CredentialProvider

from litellm._redis_credential_provider import RefreshingPasswordCredentialProvider
from litellm.rust_bridge.host.redis_credentials import credentials, refresh_seconds


class _SyncOnly(CredentialProvider):
    def __init__(self, answer: tuple[str] | tuple[str, str]) -> None:
        self.answer: Final = answer

    def get_credentials(self) -> tuple[str] | tuple[str, str]:
        return self.answer


class _AsyncOnly(CredentialProvider):
    def get_credentials(self) -> tuple[str, str]:
        raise AssertionError("redis-py's async connection asks get_credentials_async")

    async def get_credentials_async(self) -> tuple[str, str]:
        await asyncio.sleep(0)
        return "async-user", "async-password"


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        (_SyncOnly(("token",)), (None, "token")),
        (_SyncOnly(("user", "password")), ("user", "password")),
        (_AsyncOnly(), ("async-user", "async-password")),
    ],
)
def test_credentials_are_what_redis_py_would_authenticate_with(
    provider: CredentialProvider, expected: tuple[str | None, str]
) -> None:
    assert credentials(provider) == expected


def test_a_refreshing_password_is_read_again_on_every_ask_and_names_its_interval() -> None:
    passwords: Final = iter(("before-rotation", "after-rotation"))
    provider: Final = RefreshingPasswordCredentialProvider(
        secret_name="CACHE_PASSWORD", read=lambda _name: next(passwords), refresh_seconds=30.0, username="cache-user"
    )

    asked: Final = (credentials(provider), credentials(provider))

    assert asked == (("cache-user", "before-rotation"), ("cache-user", "after-rotation"))
    assert refresh_seconds(provider) == 30.0


def test_a_provider_that_names_no_interval_is_asked_on_the_rust_clients_own_schedule() -> None:
    assert refresh_seconds(_SyncOnly(("token",))) is None
