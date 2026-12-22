"""Credentials from a redis-py ``CredentialProvider`` an SDK caller passed in ``cache_kwargs``, asked the way
redis-py's async connection asks it."""

from __future__ import annotations

import asyncio
from typing import Protocol

from litellm._redis_credential_provider import RefreshingPasswordCredentialProvider


class CredentialProvider(Protocol):
    async def get_credentials_async(self) -> tuple[str] | tuple[str, str]: ...


def refresh_seconds(provider: CredentialProvider) -> float | None:
    """How often to ask the provider again, or None for a provider that does not say. The Rust client keeps the
    credentials it was given between asks, where redis-py asks for every connection."""
    return provider.refresh_seconds if isinstance(provider, RefreshingPasswordCredentialProvider) else None


def credentials(provider: CredentialProvider) -> tuple[str | None, str]:
    match (
        provider.read_credentials()
        if isinstance(provider, RefreshingPasswordCredentialProvider)
        else asyncio.run(provider.get_credentials_async())
    ):
        case (password,):
            return None, password
        case (username, password):
            return username, password
