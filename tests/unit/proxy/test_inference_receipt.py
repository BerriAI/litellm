import base64
from types import SimpleNamespace

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from litellm.proxy.inference_receipt import (
    INTERVENTION_GUARDRAIL_APPLIED,
    INTERVENTION_NONE,
    INTERVENTION_PROVIDER_FILTERING,
    INTERVENTION_RAG_INJECTED,
    RECEIPT_HEADER,
    RECEIPT_KEY_ID_ENV,
    RECEIPT_KEY_ID_HEADER,
    RECEIPT_PRIVATE_KEY_ENV,
    RECEIPT_SIGNATURE_HEADER,
    InferenceReceipt,
    build_inference_receipt_headers,
    compute_response_digest,
    sign_inference_receipt,
    verify_inference_receipt,
)


def _generate_keypair() -> tuple[Ed25519PrivateKey, str, bytes]:
    private_key = Ed25519PrivateKey.generate()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_key, private_pem, public_pem


def test_signed_inference_receipt_roundtrip_and_offline_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    _, private_pem, public_pem = _generate_keypair()
    monkeypatch.setenv(RECEIPT_PRIVATE_KEY_ENV, private_pem)
    monkeypatch.setenv(RECEIPT_KEY_ID_ENV, "gw-key-2026-01")

    digest = compute_response_digest('{"id":"chatcmpl-1","choices":[{"message":{"content":"hello"}}]}')
    headers = build_inference_receipt_headers(
        call_id="call-123",
        served_model="anthropic/claude-sonnet-4-5",
        served_deployment_id="dep-abc",
        request_data={"model": "prod-chat", "guardrails": ["pii-guard"]},
        hidden_params={
            "additional_headers": {"x-litellm-attempted-fallbacks": 1},
            "fallback_chain": ["openai/gpt-5", "anthropic/claude-sonnet-4-5"],
            "rag_injected": True,
        },
        response_digest=digest,
        now=1_735_400_000,
    )

    assert RECEIPT_HEADER in headers
    assert RECEIPT_SIGNATURE_HEADER in headers
    assert headers[RECEIPT_KEY_ID_HEADER] == "gw-key-2026-01"

    verified = verify_inference_receipt(headers[RECEIPT_HEADER], headers[RECEIPT_SIGNATURE_HEADER], public_pem)
    assert verified == InferenceReceipt(
        version="1",
        call_id="call-123",
        requested_model="prod-chat",
        served_model="anthropic/claude-sonnet-4-5",
        served_deployment_id="dep-abc",
        attempted_fallbacks=1,
        fallback_chain=("openai/gpt-5", "anthropic/claude-sonnet-4-5"),
        intervention_disclosure=(INTERVENTION_GUARDRAIL_APPLIED, INTERVENTION_RAG_INJECTED),
        response_digest=digest,
        timestamp=1_735_400_000,
    )


def test_raw_base64_ed25519_key_and_default_none_intervention(monkeypatch: pytest.MonkeyPatch) -> None:
    private_key, _, _ = _generate_keypair()
    raw_priv = private_key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    raw_pub = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    monkeypatch.setenv(RECEIPT_PRIVATE_KEY_ENV, base64.b64encode(raw_priv).decode("ascii"))
    monkeypatch.delenv(RECEIPT_KEY_ID_ENV, raising=False)

    headers = build_inference_receipt_headers(
        call_id="call-raw",
        requested_model="gpt-5",
        served_model="openai/gpt-5",
        served_deployment_id="dep-1",
        now=1_735_400_001,
    )
    assert RECEIPT_KEY_ID_HEADER not in headers

    verified = verify_inference_receipt(headers[RECEIPT_HEADER], headers[RECEIPT_SIGNATURE_HEADER], raw_pub)
    assert verified.intervention_disclosure == (INTERVENTION_NONE,)
    assert verified.attempted_fallbacks == 0
    assert verified.fallback_chain == ()
    assert verified.response_digest is None


def test_tampered_receipt_or_wrong_public_key_fails_verification() -> None:
    private_key, _, public_pem = _generate_keypair()
    _, _, other_public_pem = _generate_keypair()

    receipt = InferenceReceipt(
        version="1",
        call_id="call-tamper",
        requested_model="model-a",
        served_model="model-b",
        served_deployment_id="dep-b",
        attempted_fallbacks=1,
        fallback_chain=("model-a", "model-b"),
        intervention_disclosure=(INTERVENTION_PROVIDER_FILTERING,),
        response_digest=compute_response_digest("original"),
        timestamp=1_735_400_002,
    )
    headers = sign_inference_receipt(receipt, private_key)

    tampered = InferenceReceipt(
        version="1",
        call_id="call-tamper",
        requested_model="model-a",
        served_model="model-a",
        served_deployment_id="dep-b",
        attempted_fallbacks=0,
        fallback_chain=(),
        intervention_disclosure=(INTERVENTION_NONE,),
        response_digest=compute_response_digest("original"),
        timestamp=1_735_400_002,
    )
    tampered_header = base64.urlsafe_b64encode(tampered.to_canonical_json_bytes()).rstrip(b"=").decode("ascii")

    with pytest.raises(InvalidSignature):
        verify_inference_receipt(tampered_header, headers[RECEIPT_SIGNATURE_HEADER], public_pem)

    with pytest.raises(InvalidSignature):
        verify_inference_receipt(headers[RECEIPT_HEADER], headers[RECEIPT_SIGNATURE_HEADER], other_public_pem)


def test_disabled_by_default_and_invalid_key_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RECEIPT_PRIVATE_KEY_ENV, raising=False)
    assert build_inference_receipt_headers(call_id="call-off", served_model="gpt-5") == {}

    monkeypatch.setenv(RECEIPT_PRIVATE_KEY_ENV, "not-a-valid-ed25519-key")
    with pytest.raises(ValueError, match="Ed25519 private key"):
        build_inference_receipt_headers(call_id="call-bad", served_model="gpt-5")


def test_extracts_guardrail_intervention_from_logging_obj(monkeypatch: pytest.MonkeyPatch) -> None:
    _, private_pem, public_pem = _generate_keypair()
    monkeypatch.setenv(RECEIPT_PRIVATE_KEY_ENV, private_pem)
    logging_obj = SimpleNamespace(
        model_call_details={
            "standard_logging_guardrail_information": [{"guardrail_name": "lakera"}],
            "fallback_chain": ["primary", "backup"],
        }
    )

    headers = build_inference_receipt_headers(
        call_id="call-log",
        served_model="backup",
        request_data={"model": "primary", "metadata": {"provider_managed_filtering": True}},
        litellm_logging_obj=logging_obj,
        extra_headers={"x-litellm-attempted-fallbacks": "1"},
        now=1_735_400_003,
    )
    verified = verify_inference_receipt(headers[RECEIPT_HEADER], headers[RECEIPT_SIGNATURE_HEADER], public_pem)
    assert verified.attempted_fallbacks == 1
    assert verified.fallback_chain == ("primary", "backup")
    assert verified.intervention_disclosure == (INTERVENTION_GUARDRAIL_APPLIED, INTERVENTION_PROVIDER_FILTERING)
