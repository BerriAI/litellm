"""Opt-in Ed25519-signed inference receipts for verifiable model identity,
routing/fallback decisions, and intervention disclosure per proxy response.

Receipts are disabled by default (zero overhead). Operators opt in by setting
``LITELLM_INFERENCE_RECEIPT_PRIVATE_KEY`` (PEM-encoded or base64 raw 32-byte
Ed25519 private key) and optionally ``LITELLM_INFERENCE_RECEIPT_KEY_ID``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

RECEIPT_PRIVATE_KEY_ENV: Final = "LITELLM_INFERENCE_RECEIPT_PRIVATE_KEY"
RECEIPT_KEY_ID_ENV: Final = "LITELLM_INFERENCE_RECEIPT_KEY_ID"

RECEIPT_HEADER: Final = "x-litellm-receipt"
RECEIPT_SIGNATURE_HEADER: Final = "x-litellm-receipt-signature"
RECEIPT_KEY_ID_HEADER: Final = "x-litellm-receipt-key-id"
RECEIPT_VERSION: Final = "1"

INTERVENTION_NONE: Final = "none"
INTERVENTION_GUARDRAIL_APPLIED: Final = "guardrail_applied"
INTERVENTION_PROVIDER_FILTERING: Final = "provider_managed_filtering"
INTERVENTION_RAG_INJECTED: Final = "rag_injected"


@dataclass(frozen=True, slots=True)
class InferenceReceipt:
    """Canonical per-response attestation payload signed by the gateway."""

    version: str
    call_id: str | None
    requested_model: str | None
    served_model: str | None
    served_deployment_id: str | None
    attempted_fallbacks: int
    fallback_chain: tuple[str, ...]
    intervention_disclosure: tuple[str, ...]
    response_digest: str | None
    timestamp: int

    def to_canonical_json_bytes(self) -> bytes:
        payload: Final[dict[str, object]] = {
            "version": self.version,
            "call_id": self.call_id,
            "requested_model": self.requested_model,
            "served_model": self.served_model,
            "served_deployment_id": self.served_deployment_id,
            "attempted_fallbacks": self.attempted_fallbacks,
            "fallback_chain": list(self.fallback_chain),
            "intervention_disclosure": list(self.intervention_disclosure),
            "response_digest": self.response_digest,
            "timestamp": self.timestamp,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_canonical_json_bytes(cls, raw: bytes) -> InferenceReceipt:
        data: Final = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError("Inference receipt payload must be a JSON object")
        fallback_chain = data.get("fallback_chain", [])
        interventions = data.get("intervention_disclosure", [INTERVENTION_NONE])
        if not isinstance(fallback_chain, list) or not all(isinstance(x, str) for x in fallback_chain):
            raise ValueError("Invalid fallback_chain in inference receipt")
        if not isinstance(interventions, list) or not all(isinstance(x, str) for x in interventions):
            raise ValueError("Invalid intervention_disclosure in inference receipt")
        attempted = data.get("attempted_fallbacks", 0)
        timestamp = data.get("timestamp")
        if not isinstance(attempted, int) or isinstance(attempted, bool):
            raise TypeError("Invalid attempted_fallbacks in inference receipt")
        if not isinstance(timestamp, int) or isinstance(timestamp, bool):
            raise TypeError("Invalid timestamp in inference receipt")
        return cls(
            version=str(data.get("version", "")),
            call_id=data.get("call_id") if isinstance(data.get("call_id"), str) else None,
            requested_model=data.get("requested_model") if isinstance(data.get("requested_model"), str) else None,
            served_model=data.get("served_model") if isinstance(data.get("served_model"), str) else None,
            served_deployment_id=(
                data.get("served_deployment_id") if isinstance(data.get("served_deployment_id"), str) else None
            ),
            attempted_fallbacks=attempted,
            fallback_chain=tuple(fallback_chain),
            intervention_disclosure=tuple(interventions),
            response_digest=data.get("response_digest") if isinstance(data.get("response_digest"), str) else None,
            timestamp=timestamp,
        )


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding: Final = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def compute_response_digest(response_payload: bytes | str) -> str:
    """Compute a deterministic ``sha256:<hex>`` digest for a response body."""
    raw: Final = response_payload.encode("utf-8") if isinstance(response_payload, str) else response_payload
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def load_ed25519_private_key(raw_key: str) -> Ed25519PrivateKey:
    """Load an Ed25519 private key from PEM text or base64-encoded 32 raw bytes.

    Fails closed with ``ValueError`` without echoing key material.
    """
    stripped: Final = raw_key.strip()
    if not stripped:
        raise ValueError(f"{RECEIPT_PRIVATE_KEY_ENV} is empty")
    if "BEGIN" in stripped:
        try:
            loaded = serialization.load_pem_private_key(stripped.encode("utf-8"), password=None)
        except Exception as exc:  # noqa: BLE001  # fail closed without leaking key contents
            raise ValueError("Invalid PEM Ed25519 private key for inference receipts") from exc
        if not isinstance(loaded, Ed25519PrivateKey):
            raise ValueError("Inference receipt signing key must be an Ed25519 private key")
        return loaded
    try:
        key_bytes: Final = base64.b64decode(stripped, validate=True)
        return Ed25519PrivateKey.from_private_bytes(key_bytes)
    except Exception as exc:  # noqa: BLE001  # fail closed without leaking key contents
        raise ValueError("Invalid base64 Ed25519 private key for inference receipts") from exc


def load_ed25519_public_key(raw_key: bytes | str | Ed25519PublicKey) -> Ed25519PublicKey:
    """Load an Ed25519 public key from an instance, PEM text/bytes, or 32 raw bytes."""
    if isinstance(raw_key, Ed25519PublicKey):
        return raw_key
    raw_bytes: Final = raw_key.encode("utf-8") if isinstance(raw_key, str) else raw_key
    if b"BEGIN" in raw_bytes:
        loaded = serialization.load_pem_public_key(raw_bytes)
        if not isinstance(loaded, Ed25519PublicKey):
            raise ValueError("Verification key must be an Ed25519 public key")
        return loaded
    if len(raw_bytes) == 32:
        return Ed25519PublicKey.from_public_bytes(raw_bytes)
    decoded: Final = base64.b64decode(raw_bytes, validate=True)
    return Ed25519PublicKey.from_public_bytes(decoded)


def sign_inference_receipt(
    receipt: InferenceReceipt,
    private_key: Ed25519PrivateKey,
    *,
    key_id: str | None = None,
) -> dict[str, str]:
    """Encode and Ed25519-sign ``receipt`` into HTTP response headers."""
    canonical_bytes: Final = receipt.to_canonical_json_bytes()
    signature: Final = private_key.sign(canonical_bytes)
    headers: dict[str, str] = {
        RECEIPT_HEADER: _b64url_encode(canonical_bytes),
        RECEIPT_SIGNATURE_HEADER: _b64url_encode(signature),
    }
    if key_id:
        headers[RECEIPT_KEY_ID_HEADER] = key_id
    return headers


def verify_inference_receipt(
    receipt_header: str,
    signature_header: str,
    public_key: bytes | str | Ed25519PublicKey,
) -> InferenceReceipt:
    """Verify an Ed25519 inference receipt offline using only the gateway's public key.

    Raises ``InvalidSignature`` if tampered or signed by a different key, or ``ValueError``
    if the header encoding/payload is malformed.
    """
    pub: Final = load_ed25519_public_key(public_key)
    try:
        canonical_bytes: Final = _b64url_decode(receipt_header)
        signature_bytes: Final = _b64url_decode(signature_header)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Malformed base64url encoding in inference receipt headers") from exc
    pub.verify(signature_bytes, canonical_bytes)
    return InferenceReceipt.from_canonical_json_bytes(canonical_bytes)


def _extract_attempted_fallbacks(
    hidden_params: Mapping[str, object],
    extra_headers: Mapping[str, object],
) -> int:
    additional = hidden_params.get("additional_headers")
    candidates: list[object] = [extra_headers.get("x-litellm-attempted-fallbacks")]
    if isinstance(additional, Mapping):
        candidates.append(additional.get("x-litellm-attempted-fallbacks"))
    for raw in candidates:
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            return raw
        if isinstance(raw, str):
            try:
                parsed = int(raw)
                if parsed >= 0:
                    return parsed
            except ValueError:
                continue
    return 0


def _extract_fallback_chain(
    request_data: Mapping[str, object],
    hidden_params: Mapping[str, object],
    litellm_logging_obj: object,
) -> tuple[str, ...]:
    sources: list[object] = [hidden_params.get("fallback_chain")]
    metadata = request_data.get("metadata")
    if isinstance(metadata, Mapping):
        sources.append(metadata.get("attempted_fallbacks_list"))
    model_call_details = getattr(litellm_logging_obj, "model_call_details", None)
    if isinstance(model_call_details, Mapping):
        sources.append(model_call_details.get("fallback_chain"))
    for candidate in sources:
        if isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
            items = tuple(str(item) for item in candidate if item)
            if items:
                return items
    return ()


def _extract_interventions(
    request_data: Mapping[str, object],
    hidden_params: Mapping[str, object],
    litellm_logging_obj: object,
) -> tuple[str, ...]:
    disclosures: list[str] = []
    guardrails_info = hidden_params.get("guardrail_information")
    if guardrails_info or request_data.get("guardrails"):
        disclosures.append(INTERVENTION_GUARDRAIL_APPLIED)
    else:
        model_call_details = getattr(litellm_logging_obj, "model_call_details", None)
        if isinstance(model_call_details, Mapping) and model_call_details.get("standard_logging_guardrail_information"):
            disclosures.append(INTERVENTION_GUARDRAIL_APPLIED)

    metadata = request_data.get("metadata")
    if isinstance(metadata, Mapping):
        if metadata.get("provider_managed_filtering") is True:
            disclosures.append(INTERVENTION_PROVIDER_FILTERING)
        if metadata.get("rag_injected") is True:
            disclosures.append(INTERVENTION_RAG_INJECTED)

    if hidden_params.get("provider_managed_filtering") is True and INTERVENTION_PROVIDER_FILTERING not in disclosures:
        disclosures.append(INTERVENTION_PROVIDER_FILTERING)
    if hidden_params.get("rag_injected") is True and INTERVENTION_RAG_INJECTED not in disclosures:
        disclosures.append(INTERVENTION_RAG_INJECTED)

    return tuple(disclosures) if disclosures else (INTERVENTION_NONE,)


def build_inference_receipt_headers(
    *,
    call_id: object = None,
    requested_model: str | None = None,
    served_model: str | None = None,
    served_deployment_id: object = None,
    hidden_params: Mapping[str, object] | None = None,
    request_data: Mapping[str, object] | None = None,
    litellm_logging_obj: object = None,
    extra_headers: Mapping[str, object] | None = None,
    response_digest: str | None = None,
    now: int | None = None,
) -> dict[str, str]:
    """Build signed inference receipt headers when ``LITELLM_INFERENCE_RECEIPT_PRIVATE_KEY`` is set.

    Returns ``{}`` with zero cryptographic work when the feature is not opted in.
    """
    raw_key: Final = os.getenv(RECEIPT_PRIVATE_KEY_ENV)
    if raw_key is None:
        return {}
    private_key: Final = load_ed25519_private_key(raw_key)
    key_id: Final = (os.getenv(RECEIPT_KEY_ID_ENV) or "").strip() or None

    hp: Final[Mapping[str, object]] = hidden_params or {}
    rd: Final[Mapping[str, object]] = request_data or {}
    eh: Final[Mapping[str, object]] = extra_headers or {}

    resolved_requested = requested_model
    if resolved_requested is None and isinstance(rd.get("model"), str):
        resolved_requested = str(rd["model"])

    receipt: Final = InferenceReceipt(
        version=RECEIPT_VERSION,
        call_id=str(call_id) if call_id not in (None, "") else None,
        requested_model=resolved_requested,
        served_model=served_model,
        served_deployment_id=str(served_deployment_id) if served_deployment_id not in (None, "") else None,
        attempted_fallbacks=_extract_attempted_fallbacks(hp, eh),
        fallback_chain=_extract_fallback_chain(rd, hp, litellm_logging_obj),
        intervention_disclosure=_extract_interventions(rd, hp, litellm_logging_obj),
        response_digest=response_digest,
        timestamp=int(time.time()) if now is None else now,
    )
    return sign_inference_receipt(receipt, private_key, key_id=key_id)


__all__ = [
    "INTERVENTION_GUARDRAIL_APPLIED",
    "INTERVENTION_NONE",
    "INTERVENTION_PROVIDER_FILTERING",
    "INTERVENTION_RAG_INJECTED",
    "RECEIPT_HEADER",
    "RECEIPT_KEY_ID_ENV",
    "RECEIPT_KEY_ID_HEADER",
    "RECEIPT_PRIVATE_KEY_ENV",
    "RECEIPT_SIGNATURE_HEADER",
    "RECEIPT_VERSION",
    "InferenceReceipt",
    "InvalidSignature",
    "build_inference_receipt_headers",
    "compute_response_digest",
    "load_ed25519_private_key",
    "load_ed25519_public_key",
    "sign_inference_receipt",
    "verify_inference_receipt",
]
