"""Opt-in callback that writes a signed receipt for every guardrail decision.

Set `callbacks: ["guardrail_receipts"]` and `LITELLM_GUARDRAIL_RECEIPT_SIGNING_KEY`, a base64url Ed25519 seed:

    import base64
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()
    print("signing key:", base64.urlsafe_b64encode(key.private_bytes_raw()).decode())
    print("public key: ", base64.urlsafe_b64encode(key.public_key().public_bytes_raw()).decode())

The signature covers the receipt without `signature_b64`, as UTF-8 JSON with sorted keys and no whitespace. Verify it
with a public key obtained from the operator, since the copy inside the receipt only says which key was used. A receipt
shows what the guardrail decided. It does not show what happened to the request afterwards.

`input_sha256` hashes the same JSON form of what the guardrail was given, named by `input_scope`:
    request               the prompt fields of the request body, such as {"messages": [...]}
    request_and_response  {"request": <prompt fields>, "response": <response body without null fields>}
    guardrail_inputs      the inputs given to apply_guardrail, such as {"texts": [...]}
Both are null when the guardrail records its decision outside a logged hook or the input cannot be written as JSON.
"""

import base64
import contextvars
import hashlib
import json
import os
import re
from collections.abc import AsyncIterator, Generator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, Literal, TypeAlias
from uuid import uuid4

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.secret_managers.main import get_secret_str

SIGNING_KEY_ENV: Final = "LITELLM_GUARDRAIL_RECEIPT_SIGNING_KEY"
RECEIPT_DIR_ENV: Final = "LITELLM_GUARDRAIL_RECEIPT_DIR"

InputScope: TypeAlias = Literal["guardrail_inputs", "request", "request_and_response"]

_VERDICTS: Final = frozenset({"allow", "mask", "deny"})
_UNSAFE_IN_FILENAME: Final = re.compile(r"[^A-Za-z0-9_-]")


@dataclass(frozen=True, slots=True)
class GuardrailInputDigest:
    scope: InputScope
    sha256: str


_input_digest: Final[contextvars.ContextVar[GuardrailInputDigest | None]] = contextvars.ContextVar(
    "litellm_guardrail_input_digest", default=None
)


def canonical_json(value: object) -> bytes:
    return json.dumps(
        to_jsonable_python(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _digest(scope: InputScope, guardrail_input: object) -> GuardrailInputDigest:
    return GuardrailInputDigest(scope, hashlib.sha256(canonical_json(guardrail_input)).hexdigest())


def _response_body(response: object) -> object:
    if isinstance(response, BaseModel):
        return response.model_dump(mode="json", exclude_none=True)
    return None if isinstance(response, (Iterator, AsyncIterator)) else response


def _digest_of_call(
    method_name: str, kwargs: Mapping[str, object], request_content: Mapping[str, object]
) -> GuardrailInputDigest | None:
    if method_name == "apply_guardrail":
        inputs: Final = kwargs.get("inputs")
        return None if inputs is None else _digest("guardrail_inputs", inputs)
    if not method_name.startswith("async_post_call"):
        return _digest("request", request_content) if request_content else None
    response: Final = _response_body(kwargs.get("response"))
    if response is None:
        return None
    return _digest("request_and_response", {"request": request_content, "response": response})


class GuardrailReceiptEmitter(CustomLogger):
    def __init__(self, signing_key_b64: str | None = None, receipt_dir: str | None = None) -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        super().__init__()
        seed: Final = signing_key_b64 or get_secret_str(SIGNING_KEY_ENV)
        if not seed:
            raise ValueError(f"guardrail_receipts needs {SIGNING_KEY_ENV} to be set")
        self._private_key: Final[Ed25519PrivateKey] = Ed25519PrivateKey.from_private_bytes(
            base64.urlsafe_b64decode(seed + "==")
        )
        self._public_key_b64: Final = base64.urlsafe_b64encode(
            self._private_key.public_key().public_bytes_raw()
        ).decode()
        self._receipt_dir: Final = Path(receipt_dir or os.getenv(RECEIPT_DIR_ENV) or "guardrail_receipts")
        self._writer: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="guardrail-receipts")

    def record(self, entry: Mapping[str, object], request_id: str, input_digest: GuardrailInputDigest | None) -> None:
        response: Final = entry.get("guardrail_response")
        payload: Final[Mapping[str, object]] = {
            "version": 1,
            "receipt_id": uuid4().hex,
            "request_id": request_id,
            "guardrail_name": entry.get("guardrail_name"),
            "guardrail_mode": to_jsonable_python(entry.get("guardrail_mode")),
            "status": entry.get("guardrail_status"),
            "verdict": response if isinstance(response, str) and response in _VERDICTS else None,
            "input_scope": None if input_digest is None else input_digest.scope,
            "input_sha256": None if input_digest is None else input_digest.sha256,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "public_key_b64": self._public_key_b64,
        }
        self._writer.submit(self._sign_and_write, payload)

    def close(self) -> None:
        self._writer.shutdown(wait=True)

    def _sign_and_write(self, payload: Mapping[str, object]) -> None:
        try:
            signature: Final = base64.urlsafe_b64encode(self._private_key.sign(canonical_json(payload))).decode()
            request_slug: Final = _UNSAFE_IN_FILENAME.sub("-", str(payload["request_id"]))[:64]
            target: Final = self._receipt_dir / f"{request_slug}_{payload['receipt_id']}.json"
            partial: Final = target.with_suffix(".tmp")
            self._receipt_dir.mkdir(parents=True, exist_ok=True)
            partial.write_text(
                json.dumps({**payload, "signature_b64": signature}, indent=2, sort_keys=True), encoding="utf-8"
            )
            partial.replace(target)
        except (OSError, ValueError) as e:
            verbose_logger.exception("guardrail_receipts: a receipt was not written: %s", e)


def _active_emitters() -> tuple[GuardrailReceiptEmitter, ...]:
    return tuple(callback for callback in litellm.callbacks if isinstance(callback, GuardrailReceiptEmitter))


def _digest_or_none(
    method_name: str, kwargs: Mapping[str, object], request_content: Mapping[str, object]
) -> GuardrailInputDigest | None:
    try:
        return _digest_of_call(method_name, kwargs, request_content)
    except (TypeError, ValueError, RecursionError) as e:
        verbose_logger.warning("guardrail_receipts: the guardrail input could not be hashed: %s", type(e).__name__)
        return None


@contextmanager
def guardrail_input_for_receipts(
    method_name: str, kwargs: Mapping[str, object], request_content: Mapping[str, object]
) -> Generator[None]:
    """Hash what the guardrail is about to check, before the guardrail can change it."""
    digest: Final = _digest_or_none(method_name, kwargs, request_content) if _active_emitters() else None
    token: Final = _input_digest.set(digest)
    try:
        yield
    finally:
        _input_digest.reset(token)


def emit_guardrail_receipts(entry: Mapping[str, object], request_id: str) -> None:
    for emitter in _active_emitters():
        try:
            emitter.record(entry, request_id, _input_digest.get())
        except (RuntimeError, ValueError) as e:
            verbose_logger.exception("guardrail_receipts: a decision was not recorded: %s", e)
