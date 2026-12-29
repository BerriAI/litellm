import base64
import hmac
from collections.abc import Iterable, Mapping
from typing import Final

from litellm.types.proxy.guardrails.anthropic_inference_hooks import signing_key

SIGNATURE_TOLERANCE_SECONDS: Final = 300


def _signature(key: bytes, payload: bytes) -> bytes:
    return b"v1," + base64.b64encode(hmac.digest(key, payload, "sha256"))


def is_signed(secrets: Iterable[str], headers: Mapping[str, str], body: bytes, now: float) -> bool:
    """Whether Anthropic signed ``body`` with one of ``secrets`` (Standard Webhooks) within the last 5 minutes.
    ``headers`` must look names up case-insensitively."""
    webhook_id: Final = headers.get("webhook-id")
    timestamp: Final = headers.get("webhook-timestamp")
    signatures: Final = headers.get("webhook-signature")
    if not webhook_id or not timestamp or not signatures:
        return False
    try:
        signed_at: Final = int(timestamp)
    except ValueError:
        return False
    if abs(int(now) - signed_at) > SIGNATURE_TOLERANCE_SECONDS:
        return False
    payload: Final = f"{webhook_id}.{timestamp}.".encode() + body
    keys: Final = tuple(key for key in map(signing_key, secrets) if key is not None)
    expected: Final = tuple(_signature(key, payload) for key in keys)
    candidates: Final = tuple(candidate.encode() for candidate in signatures.split())
    return any(any(hmac.compare_digest(candidate, value) for value in expected) for candidate in candidates)
