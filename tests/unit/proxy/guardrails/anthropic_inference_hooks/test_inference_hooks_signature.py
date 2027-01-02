import base64
import hashlib
import hmac
from typing import Final

import pytest
from starlette.datastructures import Headers

from litellm.proxy.guardrails.anthropic_inference_hooks.signature import is_signed, recent_signature_headers

_NOW: Final = 1_798_500_000
_BODY: Final = b'{"type":"prompt","messages":[]}'
_SECRET: Final = "whsec_+/v7+/v7+/v7+/v7+/v7+/v7+/v7+/v7"
# Computed with openssl dgst -sha256 over b"msg_1.1798500000." + _BODY, independently of the code under test
_SIGNATURE: Final = "v1,C9tFv1euPk5UpTXbdpZQBsfiB/fo+xGSMGnLD8KqV14="


def _accepts(secrets: tuple[str, ...], headers: Headers, body: bytes, now: float) -> bool:
    signed: Final = recent_signature_headers(headers, now)
    return signed is not None and is_signed(secrets, signed, body)


def _headers(**changed: str) -> Headers:
    signed: Final = {"webhook-id": "msg_1", "webhook-timestamp": str(_NOW), "webhook-signature": _SIGNATURE}
    return Headers({**signed, **{name.replace("_", "-"): value for name, value in changed.items()}})


def test_a_body_signed_with_the_secret_is_accepted() -> None:
    assert _accepts((_SECRET,), _headers(), _BODY, _NOW)


def test_header_names_match_in_any_case() -> None:
    recased: Final = Headers({name.title(): value for name, value in _headers().items()})
    assert _accepts((_SECRET,), recased, _BODY, _NOW)


def test_either_of_two_secrets_is_accepted_during_a_rotation() -> None:
    newer: Final = "whsec_" + base64.b64encode(b"a newer synthetic signing key").decode()
    assert _accepts((newer, _SECRET), _headers(), _BODY, _NOW)
    assert not _accepts((newer,), _headers(), _BODY, _NOW)


def test_any_one_of_several_signatures_is_enough() -> None:
    assert _accepts((_SECRET,), _headers(webhook_signature=f"v1,AAAA v2,é {_SIGNATURE}"), _BODY, _NOW)


@pytest.mark.parametrize("skew", [-300, 300])
def test_a_timestamp_five_minutes_off_is_accepted(skew: int) -> None:
    assert _accepts((_SECRET,), _headers(), _BODY, _NOW + skew)


@pytest.mark.parametrize("skew", [-301, 301])
def test_an_older_or_newer_timestamp_is_rejected(skew: int) -> None:
    assert not _accepts((_SECRET,), _headers(), _BODY, _NOW + skew)


@pytest.mark.parametrize(
    "changed",
    [
        {"webhook_id": "msg_2"},
        {"webhook_id": ""},
        {"webhook_timestamp": str(_NOW + 1)},
        {"webhook_timestamp": "yesterday"},
        {"webhook_timestamp": "9" * 400},
        {"webhook_signature": ""},
        {"webhook_signature": _SIGNATURE.removeprefix("v1,")},
        {"webhook_signature": "v1,"},
    ],
)
def test_a_request_whose_signed_parts_were_changed_is_rejected(changed: dict[str, str]) -> None:
    assert not _accepts((_SECRET,), _headers(**changed), _BODY, _NOW)


def test_a_changed_body_is_rejected() -> None:
    assert not _accepts((_SECRET,), _headers(), _BODY + b" ", _NOW)


@pytest.mark.parametrize("missing", ["webhook-id", "webhook-timestamp", "webhook-signature"])
def test_an_unsigned_request_is_rejected(missing: str) -> None:
    kept: Final = Headers({name: value for name, value in _headers().items() if name != missing})
    assert not _accepts((_SECRET,), kept, _BODY, _NOW)


def _signed_with(key: bytes) -> Headers:
    digest: Final = hmac.new(key, f"msg_1.{_NOW}.".encode() + _BODY, hashlib.sha256).digest()
    return _headers(webhook_signature=f"v1,{base64.b64encode(digest).decode()}")


@pytest.mark.parametrize(
    ("secret", "key"),
    [
        ("", b""),
        ("whsec_", b""),
        ("whsec_YQ==", b"a"),
        ("whsec_-_v7+/v7+/v7+/v7+/v7+/v7", base64.b64decode("-_v7+/v7+/v7+/v7+/v7+/v7", altchars=b"-_")),
    ],
    ids=["empty", "only_the_prefix", "one_byte", "url_safe_alphabet"],
)
def test_a_secret_without_a_usable_key_accepts_nothing_even_signed_with_that_key(secret: str, key: bytes) -> None:
    assert not _accepts((secret,), _signed_with(key), _BODY, _NOW)
    assert _accepts((_SECRET,), _signed_with(base64.b64decode(_SECRET.removeprefix("whsec_"))), _BODY, _NOW)
