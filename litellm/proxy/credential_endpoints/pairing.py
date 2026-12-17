"""Use the admin-connected Moyai origin as the root of trust for credential assertions."""

import asyncio
import hashlib
import hmac
import time
from dataclasses import dataclass, field
from typing import Final
from urllib.parse import urlsplit

import httpx2
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from litellm.proxy.common_utils.encrypt_decrypt_utils import get_salt_key


class PublicKey(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    publicKey: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class Connection:
    url: str
    installation: str
    public_key: str
    signing_key: str = field(repr=False)


def derive_connection(url: str, peer: PublicKey, secret: str) -> Connection:
    installation: Final = hashlib.sha256(f"{url}@{peer.publicKey}".encode()).hexdigest()
    seed: Final = hmac.digest(secret.encode(), b"litellm-credentials-x25519-v1", "sha256")
    private: Final = X25519PrivateKey.from_private_bytes(seed)
    shared: Final = private.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(peer.publicKey)))
    key: Final = HKDF(
        algorithm=hashes.SHA256(), length=32, salt=installation.encode(), info=b"litellm-scoped-credentials-v1"
    ).derive(shared)
    return Connection(url, installation, private.public_key().public_bytes_raw().hex(), key.hex())


_KEY_CACHE: Final[dict[str, tuple[float, PublicKey]]] = {}  # mutable-ok: one public key under _KEY_LOCK
_KEY_LOCK: Final = asyncio.Lock()


async def _public_key(url: str) -> PublicKey:
    async with _KEY_LOCK:
        cached: Final = _KEY_CACHE.get(url)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        async with httpx2.AsyncClient(timeout=2.0, trust_env=False, follow_redirects=False) as client:
            response: Final = await client.get(f"{url}/api/internal/credentials/public-key")
            response.raise_for_status()
        peer: Final = PublicKey.model_validate_json(response.content)
        _KEY_CACHE.clear()
        _KEY_CACHE.update({url: (time.monotonic() + 60, peer)})
        return peer


async def connection() -> Connection:
    from litellm.proxy.proxy_server import prisma_client
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import ui_setting_from_primary

    secret: Final = get_salt_key()
    if prisma_client is None or not secret:
        raise HTTPException(503, "Credential storage unavailable")
    configured: Final = await ui_setting_from_primary(prisma_client, "moyai_url")
    if not isinstance(configured, str) or not configured:
        raise HTTPException(403, "Connect Moyai in the gateway settings")
    url: Final = configured.rstrip("/")
    parsed: Final = urlsplit(url)
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not (
            parsed.scheme == "https"
            or (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"})
        )
    ):
        raise HTTPException(503, "Secure Moyai connection required")
    try:
        return derive_connection(url, await _public_key(url), secret)
    except (httpx2.HTTPError, ValueError) as error:
        raise HTTPException(503, "Moyai connection unavailable") from error
