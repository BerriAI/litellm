import base64
import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import HTTPException

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail, log_guardrail_information
from litellm.integrations.guardrail_receipt_emitter import GuardrailReceiptEmitter
from litellm.litellm_core_utils.custom_logger_registry import CustomLoggerRegistry
from litellm.litellm_core_utils.litellm_logging import _init_custom_logger_compatible_class
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import ModelResponse

_KEY: Final = Ed25519PrivateKey.generate()
_SEED_B64: Final = base64.urlsafe_b64encode(_KEY.private_bytes_raw()).decode()
_MESSAGES: Final = ({"role": "user", "content": "héllo, my card is 4111"},)


def _sha256_of(value: object) -> str:
    text: Final = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _verify(receipt: Mapping[str, object]) -> None:
    unsigned: Final = {key: value for key, value in receipt.items() if key != "signature_b64"}
    message: Final = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    _KEY.public_key().verify(base64.urlsafe_b64decode(str(receipt["signature_b64"])), message)


class _Guardrail(CustomGuardrail):
    def __init__(self, name: str = "pii-guard", *, block: bool = False) -> None:
        super().__init__(guardrail_name=name, event_hook=GuardrailEventHooks.pre_call)
        self.block: Final = block

    @log_guardrail_information
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if self.block:
            raise HTTPException(status_code=400, detail="blocked")
        data["messages"][0]["content"] = "masked"
        return data

    @log_guardrail_information
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        return response

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        return {**inputs, "texts": ["masked"]}


def _request(request_id: str = "call-1") -> dict[str, object]:
    return {
        "litellm_call_id": request_id,
        "model": "m",
        "messages": [dict(message) for message in _MESSAGES],
        "metadata": {},
    }


async def _pre_call(guardrail: _Guardrail, data: dict[str, object]) -> None:
    await guardrail.async_pre_call_hook(user_api_key_dict=None, cache=None, data=data, call_type="completion")


@pytest.fixture
def receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], tuple[dict[str, object], ...]]]:
    emitter: Final = GuardrailReceiptEmitter(_SEED_B64, str(tmp_path / "receipts"))
    monkeypatch.setattr(litellm, "callbacks", [emitter])

    def written() -> tuple[dict[str, object], ...]:
        emitter.close()
        return tuple(json.loads(path.read_text("utf-8")) for path in sorted((tmp_path / "receipts").glob("*.json")))

    yield written
    emitter.close()


async def test_a_masked_request_gets_a_verifiable_receipt_of_what_the_guardrail_saw(receipts):
    await _pre_call(_Guardrail("pii-gärd"), _request())
    (receipt,) = receipts()
    _verify(receipt)
    assert receipt["request_id"] == "call-1"
    assert receipt["guardrail_name"] == "pii-gärd"
    assert receipt["guardrail_mode"] == "pre_call"
    assert (receipt["status"], receipt["verdict"]) == ("success", "mask")
    assert receipt["input_scope"] == "request"
    assert receipt["input_sha256"] == _sha256_of({"messages": _MESSAGES})


async def test_a_blocked_request_gets_a_receipt(receipts):
    with pytest.raises(HTTPException):
        await _pre_call(_Guardrail(block=True), _request())
    (receipt,) = receipts()
    _verify(receipt)
    assert receipt["status"] == "guardrail_intervened"
    assert receipt["input_sha256"] == _sha256_of({"messages": _MESSAGES})


async def test_apply_guardrail_is_hashed_over_the_inputs_it_was_given(receipts):
    await _Guardrail().apply_guardrail(inputs={"texts": ["secret"]}, request_data=_request(), input_type="request")
    (receipt,) = receipts()
    assert receipt["input_scope"] == "guardrail_inputs"
    assert receipt["input_sha256"] == _sha256_of({"texts": ["secret"]})


async def test_a_post_call_check_is_hashed_over_the_request_and_the_response(receipts):
    response: Final = ModelResponse()
    await _Guardrail().async_post_call_success_hook(data=_request(), user_api_key_dict=None, response=response)
    (receipt,) = receipts()
    assert receipt["input_scope"] == "request_and_response"
    assert receipt["input_sha256"] == _sha256_of(
        {"request": {"messages": _MESSAGES}, "response": response.model_dump(mode="json", exclude_none=True)}
    )


async def test_every_decision_of_one_guardrail_on_one_request_keeps_its_own_receipt(receipts):
    data: Final = _request()
    await _pre_call(_Guardrail(), data)
    await _Guardrail().async_post_call_success_hook(data=data, user_api_key_dict=None, response=ModelResponse())
    assert {receipt["guardrail_mode"] for receipt in receipts()} == {"pre_call", "post_call"}


@pytest.mark.parametrize("request_id", ["../../escaped", "..\\..\\escaped", "/etc/escaped", "C:\\escaped", "a" * 5000])
async def test_a_caller_chosen_request_id_cannot_leave_the_receipt_folder(receipts, tmp_path, request_id):
    await _pre_call(_Guardrail(), _request(request_id))
    (receipt,) = receipts()
    assert receipt["request_id"] == request_id
    assert {path.parent for path in tmp_path.rglob("*") if path.is_file()} == {tmp_path / "receipts"}


async def test_a_changed_receipt_fails_verification(receipts):
    await _pre_call(_Guardrail(), _request())
    (receipt,) = receipts()
    with pytest.raises(InvalidSignature):
        _verify({**receipt, "status": "guardrail_intervened"})


async def test_an_input_that_cannot_be_hashed_is_reported_as_missing_and_the_guardrail_still_runs(receipts):
    data: Final = {**_request(), "tools": [object()]}
    await _pre_call(_Guardrail(), data)
    (receipt,) = receipts()
    _verify(receipt)
    assert receipt["input_sha256"] is None
    assert data["messages"] == [{"role": "user", "content": "masked"}]


async def test_a_streamed_response_is_left_unread(receipts):
    stream: Final = iter(("a", "b"))
    await _Guardrail().async_post_call_success_hook(data=_request(), user_api_key_dict=None, response=stream)
    assert tuple(stream) == ("a", "b")
    assert receipts()[0]["input_sha256"] is None


async def test_a_folder_that_cannot_be_written_does_not_break_the_guardrail(tmp_path, monkeypatch):
    blocked: Final = tmp_path / "a-file"
    blocked.write_text("")
    emitter: Final = GuardrailReceiptEmitter(_SEED_B64, str(blocked))
    monkeypatch.setattr(litellm, "callbacks", [emitter])
    data: Final = _request()
    await _pre_call(_Guardrail(), data)
    emitter.close()
    assert data["messages"] == [{"role": "user", "content": "masked"}]


async def test_nothing_is_written_when_the_callback_is_not_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITELLM_GUARDRAIL_RECEIPT_SIGNING_KEY", _SEED_B64)
    monkeypatch.setattr(litellm, "callbacks", [])
    await _pre_call(_Guardrail(), _request())
    assert tuple(tmp_path.iterdir()) == ()


def test_a_missing_signing_key_is_an_error_instead_of_silently_writing_nothing(monkeypatch):
    monkeypatch.delenv("LITELLM_GUARDRAIL_RECEIPT_SIGNING_KEY", raising=False)
    with pytest.raises(ValueError, match="LITELLM_GUARDRAIL_RECEIPT_SIGNING_KEY"):
        GuardrailReceiptEmitter()


def test_the_config_name_builds_one_emitter(monkeypatch):
    monkeypatch.setenv("LITELLM_GUARDRAIL_RECEIPT_SIGNING_KEY", _SEED_B64)
    first: Final = _init_custom_logger_compatible_class("guardrail_receipts", None, None, {})
    assert isinstance(first, GuardrailReceiptEmitter)
    assert _init_custom_logger_compatible_class("guardrail_receipts", None, None, {}) is first
    assert CustomLoggerRegistry.get_callback_str_from_class_type(GuardrailReceiptEmitter) == "guardrail_receipts"
