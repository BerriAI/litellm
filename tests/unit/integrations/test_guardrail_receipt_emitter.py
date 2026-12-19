"""Regression tests for GuardrailReceiptEmitter.

Mutation targets:
- Removing the signature means the receipt cannot be verified -> test_receipt_signature_is_valid fails
- Dropping the request_sha256 field -> test_receipt_contains_expected_fields fails
- Using unsorted JSON for signing -> test_receipt_signature_is_valid fails (signature over different bytes)
- Skipping emission when no guardrail_information -> test_no_receipt_when_no_guardrail_information passes
"""

import base64
import hashlib
import json
import os
from pathlib import Path

import pytest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from litellm.integrations.guardrail_receipt_emitter import GuardrailReceiptEmitter, _canonical


def _make_keypair():
    private_key = Ed25519PrivateKey.generate()
    seed = private_key.private_bytes_raw()
    signing_key_b64 = base64.urlsafe_b64encode(seed).decode()
    public_key_bytes = private_key.public_key().public_bytes_raw()
    return signing_key_b64, public_key_bytes


def _standard_logging_object(guardrail_name: str, status: str, request: object) -> dict:
    return {
        "id": "call-abc123",
        "guardrail_information": [
            {
                "guardrail_name": guardrail_name,
                "guardrail_status": status,
                "guardrail_request": request,
            }
        ],
    }


def _read_receipt(receipt_dir: Path, request_id: str, guardrail_name: str) -> dict:
    slug = guardrail_name.replace("/", "-")
    path = receipt_dir / f"{request_id}_{slug}.json"
    return json.loads(path.read_text())


class TestGuardrailReceiptEmitter:
    def test_receipt_contains_expected_fields(self, tmp_path: Path) -> None:
        signing_key_b64, _ = _make_keypair()
        emitter = GuardrailReceiptEmitter(signing_key_b64=signing_key_b64, receipt_dir=str(tmp_path))
        slo = _standard_logging_object("my-pii-guard", "guardrail_flagged", {"text": "secret"})
        emitter._emit(slo)  # pyright: ignore[reportArgumentType]  # test-only direct call

        receipt = _read_receipt(tmp_path, "call-abc123", "my-pii-guard")
        assert receipt["request_id"] == "call-abc123"
        assert receipt["guardrail_name"] == "my-pii-guard"
        assert receipt["status"] == "guardrail_flagged"
        assert len(receipt["request_sha256"]) == 64
        assert "timestamp_utc" in receipt
        assert "public_key_b64" in receipt
        assert "signature_b64" in receipt

    def test_receipt_signature_is_valid(self, tmp_path: Path) -> None:
        signing_key_b64, public_key_bytes = _make_keypair()
        emitter = GuardrailReceiptEmitter(signing_key_b64=signing_key_b64, receipt_dir=str(tmp_path))
        slo = _standard_logging_object("guard-x", "guardrail_intervened", "hello world")
        emitter._emit(slo)  # pyright: ignore[reportArgumentType]  # test-only direct call

        receipt = _read_receipt(tmp_path, "call-abc123", "guard-x")
        signature = base64.urlsafe_b64decode(receipt.pop("signature_b64") + "==")
        payload_bytes = _canonical(receipt)

        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pub = Ed25519PublicKey.from_public_bytes(public_key_bytes)
        pub.verify(signature, payload_bytes)

    def test_request_sha256_matches_canonical_request(self, tmp_path: Path) -> None:
        signing_key_b64, _ = _make_keypair()
        emitter = GuardrailReceiptEmitter(signing_key_b64=signing_key_b64, receipt_dir=str(tmp_path))
        request_data = {"messages": [{"role": "user", "content": "hi"}]}
        slo = _standard_logging_object("g", "success", request_data)
        emitter._emit(slo)  # pyright: ignore[reportArgumentType]  # test-only direct call

        receipt = _read_receipt(tmp_path, "call-abc123", "g")
        expected = hashlib.sha256(_canonical(request_data)).hexdigest()
        assert receipt["request_sha256"] == expected

    def test_tampered_receipt_fails_verification(self, tmp_path: Path) -> None:
        signing_key_b64, public_key_bytes = _make_keypair()
        emitter = GuardrailReceiptEmitter(signing_key_b64=signing_key_b64, receipt_dir=str(tmp_path))
        slo = _standard_logging_object("guard-y", "guardrail_flagged", "sensitive")
        emitter._emit(slo)  # pyright: ignore[reportArgumentType]  # test-only direct call

        receipt = _read_receipt(tmp_path, "call-abc123", "guard-y")
        signature = base64.urlsafe_b64decode(receipt.pop("signature_b64") + "==")
        receipt["status"] = "success"
        tampered_bytes = _canonical(receipt)

        from cryptography.hazmat.primitives.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pub = Ed25519PublicKey.from_public_bytes(public_key_bytes)
        with pytest.raises(InvalidSignature):
            pub.verify(signature, tampered_bytes)

    def test_no_receipt_when_no_guardrail_information(self, tmp_path: Path) -> None:
        signing_key_b64, _ = _make_keypair()
        emitter = GuardrailReceiptEmitter(signing_key_b64=signing_key_b64, receipt_dir=str(tmp_path))
        emitter._emit({"id": "call-xyz", "guardrail_information": []})  # pyright: ignore[reportArgumentType]  # test-only direct call
        assert list(tmp_path.iterdir()) == []

    def test_no_receipt_when_signing_key_unset(self, tmp_path: Path) -> None:
        emitter = GuardrailReceiptEmitter(signing_key_b64=None, receipt_dir=str(tmp_path))
        slo = _standard_logging_object("g", "guardrail_flagged", "data")
        emitter._emit(slo)  # pyright: ignore[reportArgumentType]  # test-only direct call
        assert list(tmp_path.iterdir()) == []

    def test_one_receipt_file_per_guardrail_entry(self, tmp_path: Path) -> None:
        signing_key_b64, _ = _make_keypair()
        emitter = GuardrailReceiptEmitter(signing_key_b64=signing_key_b64, receipt_dir=str(tmp_path))
        slo = {
            "id": "call-multi",
            "guardrail_information": [
                {"guardrail_name": "guard-a", "guardrail_status": "success", "guardrail_request": "x"},
                {"guardrail_name": "guard-b", "guardrail_status": "guardrail_flagged", "guardrail_request": "y"},
            ],
        }
        emitter._emit(slo)  # pyright: ignore[reportArgumentType]  # test-only direct call
        files = {p.name for p in tmp_path.iterdir()}
        assert files == {"call-multi_guard-a.json", "call-multi_guard-b.json"}
