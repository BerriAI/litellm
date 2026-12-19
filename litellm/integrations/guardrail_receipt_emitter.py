"""Opt-in callback that emits a signed, offline-verifiable receipt for every guardrail decision.

Enable by setting LITELLM_GUARDRAIL_RECEIPT_SIGNING_KEY to a base64url-encoded Ed25519 private
key seed (32 bytes).  Generate a keypair:

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import base64
    key = Ed25519PrivateKey.generate()
    seed = key.private_bytes_raw()
    print("Private (set as env var):", base64.urlsafe_b64encode(seed).decode())
    pub = key.public_key().public_bytes_raw()
    print("Public  (distribute):", base64.urlsafe_b64encode(pub).decode())

Each receipt is a JSON file written to the directory named by LITELLM_GUARDRAIL_RECEIPT_DIR
(default: ./guardrail_receipts/).  A third party verifies a receipt with only the public key
and the receipt file — no access to the proxy is needed.

Receipt schema:
  request_id       string   LiteLLM call_id
  guardrail_name   string   name of the guardrail that produced this decision
  status           string   GuardrailStatus value (guardrail_flagged / guardrail_intervened / …)
  request_sha256   string   hex SHA-256 of the canonical request JSON sent to the guardrail
  timestamp_utc    string   ISO-8601 UTC timestamp of the decision
  public_key_b64   string   base64url-encoded Ed25519 public key
  signature_b64    string   base64url-encoded Ed25519 signature over the canonical payload JSON

The signed payload is the canonical JSON (sorted keys, no extra whitespace) of the receipt
minus the signature_b64 field itself.
"""

import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import StandardLoggingGuardrailInformation, StandardLoggingPayload


def _canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _load_private_key(b64_seed: str):  # pyright: ignore[reportUnknownReturnType]  # returns Ed25519PrivateKey; avoid importing type at module level
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    seed: Final = base64.urlsafe_b64decode(b64_seed + "==")
    return Ed25519PrivateKey.from_private_bytes(seed)


class GuardrailReceiptEmitter(CustomLogger):
    def __init__(
        self,
        signing_key_b64: str | None = None,
        receipt_dir: str | None = None,
    ) -> None:
        super().__init__()
        self._signing_key_b64: Final = signing_key_b64 or os.environ.get(
            "LITELLM_GUARDRAIL_RECEIPT_SIGNING_KEY"
        )
        self._receipt_dir: Final = Path(
            receipt_dir or os.environ.get("LITELLM_GUARDRAIL_RECEIPT_DIR", "guardrail_receipts")
        )

    def _emit(self, standard_logging_object: "StandardLoggingPayload") -> None:
        signing_key_b64: Final = self._signing_key_b64
        if signing_key_b64 is None:
            return
        entries: Final = standard_logging_object.get("guardrail_information") or []
        if not entries:
            return
        request_id: Final = str(standard_logging_object.get("id") or "")
        timestamp: Final = datetime.now(timezone.utc).isoformat()
        private_key: Final = _load_private_key(signing_key_b64)
        public_key_bytes: Final = private_key.public_key().public_bytes_raw()
        public_key_b64: Final = base64.urlsafe_b64encode(public_key_bytes).decode()
        self._receipt_dir.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            self._write_receipt(entry, request_id, timestamp, private_key, public_key_b64)

    def _write_receipt(
        self,
        entry: "StandardLoggingGuardrailInformation",
        request_id: str,
        timestamp: str,
        private_key: object,
        public_key_b64: str,
    ) -> None:
        request_preimage: Final = entry.get("guardrail_request")
        request_sha256: Final = hashlib.sha256(
            _canonical(request_preimage)
        ).hexdigest()
        payload: Final = {
            "request_id": request_id,
            "guardrail_name": entry.get("guardrail_name") or "",
            "status": entry.get("guardrail_status") or "",
            "request_sha256": request_sha256,
            "timestamp_utc": timestamp,
            "public_key_b64": public_key_b64,
        }
        signature: Final = private_key.sign(_canonical(payload))  # pyright: ignore[reportAttributeAccessIssue]  # dynamic Ed25519PrivateKey
        receipt: Final = {**payload, "signature_b64": base64.urlsafe_b64encode(signature).decode()}
        guardrail_slug: Final = (entry.get("guardrail_name") or "unknown").replace("/", "-")
        filename: Final = f"{request_id}_{guardrail_slug}.json"
        (self._receipt_dir / filename).write_text(
            json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8"
        )
        verbose_logger.debug("guardrail_receipt_emitter: wrote receipt %s", filename)

    async def async_log_success_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        standard_logging_object: Final = (
            kwargs.get("standard_logging_object")  # pyright: ignore[reportAttributeAccessIssue]  # kwargs arrives as a bare dict
            if isinstance(kwargs, dict)
            else None
        )
        if standard_logging_object is None:
            return
        self._emit(standard_logging_object)

    async def async_log_failure_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        standard_logging_object: Final = (
            kwargs.get("standard_logging_object")  # pyright: ignore[reportAttributeAccessIssue]  # kwargs arrives as a bare dict
            if isinstance(kwargs, dict)
            else None
        )
        if standard_logging_object is None:
            return
        self._emit(standard_logging_object)
