import base64
import binascii
import hashlib
import json
import os
from collections.abc import AsyncIterator, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Final

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_private_key
from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import BadRequestError
from litellm.zero_data_retention import ZeroDataRetentionPolicy

_RECORD: Final = TypeAdapter(dict[str, object])
_DIGEST_KEY: Final = "litellm.zdr.outbound_digest"


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode(value: str) -> bytes:
    return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)


@dataclass(frozen=True)
class RetentionReceipt:
    call_id: str
    model: str
    provider: str
    controls: str
    outbound_sha256: str
    timestamp: str
    scope: str = "outbound_request_controls"


class RetentionReceiptSigner:
    def __init__(self, key: Ed25519PrivateKey) -> None:
        self._key = key
        self._public_key = key.public_key()
        self._raw_public_key = self._public_key.public_bytes(Encoding.Raw, PublicFormat.Raw)
        self._kid = _encode(hashlib.sha256(self._raw_public_key).digest())
        self._protected = _encode(json.dumps({"alg": "EdDSA", "kid": self._kid}, separators=(",", ":")).encode())

    def public_key(self) -> Mapping[str, str]:
        return {"kty": "OKP", "crv": "Ed25519", "alg": "EdDSA", "kid": self._kid, "x": _encode(self._raw_public_key)}

    def sign(self, receipt: RetentionReceipt) -> str:
        payload: Final = _encode(json.dumps(asdict(receipt), separators=(",", ":")).encode())
        message: Final = f"{self._protected}.{payload}"
        return f"{message}.{_encode(self._key.sign(message.encode('ascii')))}"

    def verify(self, receipt: str) -> Mapping[str, object] | None:
        try:
            header, payload, signature = receipt.split(".")
            if header != self._protected:
                return None
            raw_signature: Final = _decode(signature)
            if _encode(raw_signature) != signature:
                return None
            self._public_key.verify(raw_signature, f"{header}.{payload}".encode("ascii"))
            return _RECORD.validate_json(_decode(payload))
        except (ValueError, InvalidSignature, binascii.Error, ValidationError):
            return None


@lru_cache(maxsize=1)
def receipt_signer() -> RetentionReceiptSigner:
    pem: Final = os.getenv("LITELLM_ZDR_SIGNING_KEY")
    if pem is None:
        verbose_proxy_logger.warning(
            "LITELLM_ZDR_SIGNING_KEY is unset; ZDR receipts use a temporary signing key for this process."
        )
        return RetentionReceiptSigner(Ed25519PrivateKey.generate())
    try:
        key: Final = load_pem_private_key(pem.encode(), password=None)
    except (ValueError, TypeError):
        raise ValueError(
            "LITELLM_ZDR_SIGNING_KEY must contain an unencrypted Ed25519 private key in PEM format"
        ) from None
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError("LITELLM_ZDR_SIGNING_KEY must contain an Ed25519 private key")
    return RetentionReceiptSigner(key)


@dataclass
class _ReceiptCapture:
    controls: str
    digest: str | None = None

    def sign(self, *, call_id: str, model: str, provider: str) -> str | None:
        if self.digest is None:
            return None
        return receipt_signer().sign(
            RetentionReceipt(
                call_id, model, provider, self.controls, self.digest, datetime.now(timezone.utc).isoformat()
            )
        )


_CAPTURE: Final[ContextVar[_ReceiptCapture | None]] = ContextVar("litellm_zdr_capture", default=None)


def capturing_outbound_request() -> bool:
    return _CAPTURE.get() is not None


def outbound_retention_controls() -> str | None:
    state: Final = _CAPTURE.get()
    return None if state is None else state.controls


@contextmanager
def capture_outbound_request(controls: str | None) -> Generator[_ReceiptCapture | None]:
    state: Final = _ReceiptCapture(controls) if controls is not None else None
    token: Final = _CAPTURE.set(state)
    try:
        yield state
    finally:
        _CAPTURE.reset(token)


class _HashingStream(httpx.AsyncByteStream):
    def __init__(self, original: httpx.AsyncByteStream, url: bytes) -> None:
        self._original = original
        self._prefix = len(url).to_bytes(8, "big") + url
        self.digest: str | None = None

    async def __aiter__(self) -> AsyncIterator[bytes]:
        hasher: Final = hashlib.sha256(self._prefix)
        async for chunk in self._original:
            hasher.update(chunk)
            yield chunk
        self.digest = hasher.hexdigest()

    async def aclose(self) -> None:
        await self._original.aclose()


async def hash_retention_request(request: httpx.Request) -> None:
    state: Final = _CAPTURE.get()
    if state is None:
        return

    def refuse(reason: str) -> BadRequestError:
        return BadRequestError(
            message=f"Zero Data Retention: {reason}", model="", llm_provider=state.controls.partition(":")[0]
        )

    if state.controls.endswith(":no-explicit-cache-or-grounding"):
        _reject_vertex_outbound_retention(request, state.controls.partition(":")[0])
    if request.method != "POST" or not isinstance(request.stream, httpx.AsyncByteStream):
        raise refuse("cannot verify this outbound request")
    if state.controls == "elevenlabs:enable_logging=false" and request.url.params.get_list("enable_logging") != [
        "false"
    ]:
        raise refuse("outbound request must set enable_logging=false")
    try:
        content: Final = request.content
    except httpx.RequestNotRead:
        if state.controls.endswith(":store=false"):
            raise refuse("cannot verify store=false in the outbound request body") from None
        stream: Final = _HashingStream(request.stream, str(request.url).encode())
        request.stream = stream  # rebind-ok: HTTPX consumes this stream to transmit multipart content
        request.extensions[_DIGEST_KEY] = stream  # rebind-ok: associate evidence with this specific outbound request
        return
    if state.controls.endswith(":store=false"):
        _require_store_false(content, state.controls.partition(":")[0])
    url: Final = str(request.url).encode()
    digest: Final = hashlib.sha256(len(url).to_bytes(8, "big") + url)
    digest.update(content)
    request.extensions[_DIGEST_KEY] = digest.hexdigest()  # rebind-ok: associate evidence with this outbound request


def _require_store_false(content: bytes, provider: str) -> None:
    try:
        body: Final = _RECORD.validate_json(content)
    except ValidationError:
        raise BadRequestError(
            message="Zero Data Retention: cannot verify store=false in the outbound request body",
            model="",
            llm_provider=provider,
        ) from None
    if body.get("store") is not False:
        raise BadRequestError(
            message="Zero Data Retention: outbound request must set store=false", model="", llm_provider=provider
        )


def _reject_vertex_outbound_retention(request: httpx.Request, provider: str) -> None:
    try:
        if "cachedContents" not in request.url.path.split("/") and (
            request.method != "POST"
            or not ZeroDataRetentionPolicy.has_vertex_retention_feature(_RECORD.validate_json(request.content))
        ):
            return
    except (httpx.RequestNotRead, ValidationError):
        raise BadRequestError(
            message="Zero Data Retention: could not verify the outbound request body", model="", llm_provider=provider
        ) from None
    raise BadRequestError(
        message="Zero Data Retention: explicit context caching and Google Search or Maps grounding are not supported",
        model="",
        llm_provider=provider,
    )


async def accept_retention_response(response: httpx.Response) -> None:
    state: Final = _CAPTURE.get()
    if state is None:
        return
    if response.has_redirect_location:
        response.raise_for_status()
    if response.is_success:
        evidence: Final = response.request.extensions.get(_DIGEST_KEY)
        state.digest = (
            evidence.digest if isinstance(evidence, _HashingStream) else evidence if isinstance(evidence, str) else None
        )
