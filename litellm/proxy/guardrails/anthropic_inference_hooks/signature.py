import base64
import hmac
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from litellm.types.proxy.guardrails.anthropic_inference_hooks import signing_key

SIGNATURE_TOLERANCE_SECONDS: Final = 300


@dataclass(frozen=True, slots=True)
class SignatureHeaders:
    webhook_id: str
    timestamp: str
    signatures: str


def recent_signature_headers(headers: Mapping[str, str], now: float) -> SignatureHeaders | None:
    """The Standard Webhooks headers of a request sent within 5 minutes of ``now``, or None when no body could make
    the request valid. ``headers`` must look names up case-insensitively."""
    webhook_id: Final = headers.get("webhook-id")
    timestamp: Final = headers.get("webhook-timestamp")
    signatures: Final = headers.get("webhook-signature")
    if not webhook_id or not timestamp or not signatures:
        return None
    try:
        signed_at: Final = int(timestamp)
    except ValueError:
        return None
    if abs(int(now) - signed_at) > SIGNATURE_TOLERANCE_SECONDS:
        return None
    return SignatureHeaders(webhook_id, timestamp, signatures)


def _signature(key: bytes, payload: bytes) -> bytes:
    return b"v1," + base64.b64encode(hmac.digest(key, payload, "sha256"))


def is_signed(secrets: Iterable[str], signed: SignatureHeaders, body: bytes) -> bool:
    payload: Final = f"{signed.webhook_id}.{signed.timestamp}.".encode() + body
    keys: Final = tuple(key for key in map(signing_key, secrets) if key is not None)
    expected: Final = tuple(_signature(key, payload) for key in keys)
    candidates: Final = tuple(candidate.encode() for candidate in signed.signatures.split())
    return any(any(hmac.compare_digest(candidate, value) for value in expected) for candidate in candidates)
