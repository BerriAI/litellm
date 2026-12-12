import _hashlib
import contextlib
import hmac
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from traceback import walk_tb
from typing import Final
from unittest.mock import MagicMock, Mock

import botocore.auth
import botocore.session
import jwt
import pytest
from botocore.auth import BaseSigner, S3SigV4Auth, S3SigV4QueryAuth, SigV4Auth, SigV4QueryAuth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from cryptography.exceptions import InternalError
from cryptography.hazmat.bindings._rust import openssl as rust_openssl
from cryptography.hazmat.primitives import hashes
from jwt.algorithms import HMACAlgorithm
from pydantic import SecretStr

from litellm.proxy.auth.login_utils import encode_ui_session_jwt
from litellm.proxy.common_utils.fips import (
    FipsModeError,
    cryptography_enforces_fips,
    enforce_fips_mode,
    fips_mode_active,
    fips_mode_refusal,
    key_derivation_key,
    openssl_enforces_fips,
)
from litellm.proxy.common_utils.fips_sigv4 import compute_sigv4_hmac_in_fips_provider
from litellm.types.proxy.ui_sso import ReturnedUITokenObject

_HEX_SALT_KEY: Final = "sk-" + bytes(range(32)).hex()


@pytest.fixture(autouse=True)
def _fips_mode_off_after_each_test() -> Iterator[None]:
    yield
    enforce_fips_mode({}, master_key=None)


def _fake_openssl(monkeypatch: pytest.MonkeyPatch, *, fips_flag: int, scrypt_refused: bool) -> None:
    monkeypatch.setattr(_hashlib, "get_fips_mode", lambda: fips_flag)
    if scrypt_refused:
        monkeypatch.setattr(_hashlib, "scrypt", Mock(side_effect=ValueError("[digital envelope routines] unsupported")))
    else:
        monkeypatch.setattr(_hashlib, "scrypt", Mock(return_value=b"\0" * 16))


@pytest.mark.parametrize(
    "fips_flag, scrypt_refused, enforces",
    [(1, True, True), (0, True, False), (1, False, False)],
    ids=["fips", "fips-flag-off", "scrypt-allowed"],
)
def test_openssl_enforces_fips_needs_the_fips_flag_and_a_refused_scrypt(
    monkeypatch: pytest.MonkeyPatch, fips_flag: int, scrypt_refused: bool, enforces: bool
) -> None:
    _fake_openssl(monkeypatch, fips_flag=fips_flag, scrypt_refused=scrypt_refused)
    assert openssl_enforces_fips() is enforces


def test_openssl_enforces_fips_while_md5_is_still_served_for_non_security_use(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_openssl(monkeypatch, fips_flag=1, scrypt_refused=True)
    monkeypatch.setattr(_hashlib, "new", Mock(return_value=Mock()))
    assert openssl_enforces_fips() is True


def test_openssl_without_get_fips_mode_does_not_enforce_fips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(_hashlib, "get_fips_mode")
    assert openssl_enforces_fips() is False


@pytest.mark.parametrize(
    "fips_enabled, sha256_broken, enforces",
    [(True, False, True), (False, False, False), (True, True, False)],
    ids=["fips", "fips-flag-off", "sha256-broken"],
)
def test_cryptography_enforces_fips_needs_the_fips_flag_and_a_working_sha256(
    monkeypatch: pytest.MonkeyPatch, fips_enabled: bool, sha256_broken: bool, enforces: bool
) -> None:
    monkeypatch.setattr(rust_openssl, "is_fips_enabled", lambda: fips_enabled)
    if sha256_broken:
        monkeypatch.setattr(hashes, "Hash", Mock(side_effect=InternalError("Unknown OpenSSL error", [])))
    assert cryptography_enforces_fips() is enforces


def test_cryptography_without_is_fips_enabled_does_not_enforce_fips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(rust_openssl, "is_fips_enabled")
    assert cryptography_enforces_fips() is False


def test_this_runners_python_openssl_does_not_enforce_fips() -> None:
    if _hashlib.get_fips_mode() == 1:
        pytest.skip("this runner's Python OpenSSL is in FIPS mode")
    assert openssl_enforces_fips() is False


def test_this_runners_cryptography_openssl_does_not_enforce_fips() -> None:
    if rust_openssl.is_fips_enabled():
        pytest.skip("this runner's cryptography OpenSSL is in FIPS mode")
    assert cryptography_enforces_fips() is False


@pytest.mark.parametrize(
    "general_settings, openssl_fips, cryptography_fips, refusal",
    [
        ({}, False, False, None),
        ({"fips_mode": False}, False, False, None),
        ({"fips_mode": "false"}, False, False, None),
        ({"fips_mode": True}, True, True, None),
        ({"fips_mode": "true"}, True, True, None),
        ({"fips_mode": True}, False, True, "general_settings.fips_mode is on but OpenSSL does not enforce FIPS"),
        ({"fips_mode": " TRUE "}, False, True, "general_settings.fips_mode is on but OpenSSL does not enforce FIPS"),
        ({"fips_mode": True}, True, False, "cryptography library's OpenSSL has no working FIPS provider"),
        ({"fips_mode": "enforced"}, True, True, "general_settings.fips_mode='enforced' is not a boolean"),
        ({"fips_mode": 1}, True, True, "general_settings.fips_mode=1 is not a boolean"),
        ({"fips_mode": None}, True, True, "general_settings.fips_mode has no value"),
    ],
    ids=[
        "unset",
        "false",
        "false-from-a-string",
        "fips",
        "fips-from-a-string",
        "openssl-not-fips",
        "openssl-not-fips-from-a-padded-string",
        "cryptography-not-fips",
        "not-a-boolean",
        "a-number",
        "no-value",
    ],
)
def test_enforce_fips_mode(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: Mapping[str, object],
    openssl_fips: bool,
    cryptography_fips: bool,
    refusal: str | None,
) -> None:
    _fake_openssl(monkeypatch, fips_flag=int(openssl_fips), scrypt_refused=openssl_fips)
    monkeypatch.setattr(rust_openssl, "is_fips_enabled", lambda: cryptography_fips)
    monkeypatch.setenv("LITELLM_SALT_KEY", _HEX_SALT_KEY)

    with pytest.raises(FipsModeError, match=refusal) if refusal else nullcontext():
        enforce_fips_mode(general_settings, master_key=None)


@pytest.mark.parametrize(
    "general_settings, active",
    [({"fips_mode": True}, True), ({"fips_mode": "true"}, True), ({"fips_mode": False}, False), ({}, False)],
    ids=["on", "on-from-a-string", "off", "unset"],
)
def test_fips_mode_active_follows_the_setting_the_gate_accepted(
    monkeypatch: pytest.MonkeyPatch, general_settings: Mapping[str, object], active: bool
) -> None:
    _fake_openssl(monkeypatch, fips_flag=1, scrypt_refused=True)
    monkeypatch.setattr(rust_openssl, "is_fips_enabled", lambda: True)
    monkeypatch.setenv("LITELLM_SALT_KEY", _HEX_SALT_KEY)
    enforce_fips_mode(general_settings, master_key=None)
    assert fips_mode_active() is active


def test_fips_mode_stays_inactive_on_a_refused_boot(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_openssl(monkeypatch, fips_flag=0, scrypt_refused=False)
    with pytest.raises(FipsModeError):
        enforce_fips_mode({"fips_mode": True}, master_key=None)
    assert fips_mode_active() is False


def test_a_fips_openssl_alone_does_not_activate_fips_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_openssl(monkeypatch, fips_flag=1, scrypt_refused=True)
    assert fips_mode_active() is False


@pytest.fixture
def fips_openssl_on_both_sides(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_openssl(monkeypatch, fips_flag=1, scrypt_refused=True)
    monkeypatch.setattr(rust_openssl, "is_fips_enabled", lambda: True)


_SHORT_SALT_KEYS: Final = ("thirteen-byte", "é" * 6 + "x", "sk-0a1b2c3d4e", "")
_SHORT_SALT_KEY_IDS: Final = ("13-ascii-bytes", "13-utf8-bytes-in-7-characters", "sk-and-10-hex-digits", "empty")


@pytest.mark.parametrize(
    "salt_key, key",
    [
        (_HEX_SALT_KEY, _HEX_SALT_KEY.encode()),
        ("fourteen-bytes", b"fourteen-bytes"),
        ("é" * 7, "é".encode() * 7),
        ("\udcff" * 14, b"\xff" * 14),
    ],
    ids=[
        "hex-is-not-decoded",
        "14-ascii-bytes",
        "14-utf8-bytes-in-7-characters",
        "environment-bytes-that-are-not-utf8",
    ],
)
def test_key_derivation_key_is_the_utf8_bytes_of_the_salt_key(salt_key: str, key: bytes) -> None:
    assert key_derivation_key(salt_key) == key


@pytest.mark.parametrize(
    "salt_key", (*_SHORT_SALT_KEYS, "\udcff" * 13), ids=(*_SHORT_SALT_KEY_IDS, "13-environment-bytes")
)
def test_key_derivation_key_refuses_a_salt_key_under_112_bits(salt_key: str) -> None:
    assert key_derivation_key(salt_key) is None


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
@pytest.mark.parametrize(
    "salt_key",
    [_HEX_SALT_KEY, "fourteen-bytes", "é" * 7],
    ids=["openssl-rand-hex-32", "14-ascii-bytes", "14-utf8-bytes-in-7-characters"],
)
def test_fips_mode_starts_with_a_salt_key_of_at_least_112_bits(monkeypatch: pytest.MonkeyPatch, salt_key: str) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)
    enforce_fips_mode({"fips_mode": True}, master_key=None)
    assert fips_mode_active() is True


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
@pytest.mark.parametrize("salt_key", _SHORT_SALT_KEYS, ids=_SHORT_SALT_KEY_IDS)
def test_fips_mode_refuses_to_start_with_a_salt_key_under_112_bits(
    monkeypatch: pytest.MonkeyPatch, salt_key: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)
    with pytest.raises(FipsModeError) as refused:
        enforce_fips_mode({"fips_mode": True}, master_key=None)
    assert str(refused.value) == (
        "general_settings.fips_mode is on but LITELLM_SALT_KEY is too short. fips_mode derives its encryption keys "
        "from it, so it must be at least 112 bits (14 bytes). Set LITELLM_SALT_KEY=sk-$(openssl rand -hex 32), or "
        "turn general_settings.fips_mode off."
    )
    assert fips_mode_active() is False


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
def test_fips_mode_refuses_to_start_without_a_salt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    with pytest.raises(FipsModeError) as refused:
        enforce_fips_mode({"fips_mode": True}, master_key=None)
    assert str(refused.value) == (
        "general_settings.fips_mode is on but LITELLM_SALT_KEY is not set. fips_mode derives its encryption keys "
        "from it and never from the master key, which also signs tokens. Set "
        "LITELLM_SALT_KEY=sk-$(openssl rand -hex 32), or turn general_settings.fips_mode off."
    )
    assert fips_mode_active() is False


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
@pytest.mark.parametrize("salt_key", _SHORT_SALT_KEYS[:3], ids=_SHORT_SALT_KEY_IDS[:3])
def test_the_fips_mode_salt_key_refusal_does_not_print_the_key(monkeypatch: pytest.MonkeyPatch, salt_key: str) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)
    with pytest.raises(FipsModeError) as refused:
        enforce_fips_mode({"fips_mode": True}, master_key=None)
    assert salt_key not in str(refused.value)
    assert salt_key[3:] not in str(refused.value)


_FRAME_SECRET: Final = "frame-secret"


@pytest.mark.parametrize(
    "openssl_fips, cryptography_fips",
    [(True, True), (False, True), (True, False)],
    ids=["salt-key-under-112-bits", "openssl-not-fips", "cryptography-not-fips"],
)
def test_a_refused_fips_mode_boot_leaves_the_salt_key_in_no_frame_local(
    monkeypatch: pytest.MonkeyPatch, openssl_fips: bool, cryptography_fips: bool
) -> None:
    _fake_openssl(monkeypatch, fips_flag=int(openssl_fips), scrypt_refused=openssl_fips)
    monkeypatch.setattr(rust_openssl, "is_fips_enabled", lambda: cryptography_fips)
    monkeypatch.setenv("LITELLM_SALT_KEY", _FRAME_SECRET)
    with pytest.raises(FipsModeError) as refused:
        enforce_fips_mode({"fips_mode": True}, master_key=None)
    held_by: Final = tuple(
        frame.f_code.co_name for frame, _ in walk_tb(refused.tb) if _FRAME_SECRET in repr(frame.f_locals)
    )
    assert held_by == ()


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
@pytest.mark.parametrize("general_settings", [{}, {"fips_mode": False}], ids=["unset", "off"])
@pytest.mark.parametrize(
    "salt_key",
    [_HEX_SALT_KEY, "thirteen-byte", "", None],
    ids=["openssl-rand-hex-32", "13-bytes", "empty", "no-key"],
)
def test_standard_mode_starts_whatever_the_salt_key_looks_like(
    monkeypatch: pytest.MonkeyPatch, general_settings: Mapping[str, object], salt_key: str | None
) -> None:
    if salt_key is None:
        monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    else:
        monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)
    enforce_fips_mode(general_settings, master_key=None)
    assert fips_mode_active() is False


_HMAC_KEY: Final = "k" * 64
_SHORT_HMAC_KEY: Final = "thirteen-byte"
_UI_TOKEN: Final = ReturnedUITokenObject(
    user_id="u",
    key="sk-1",
    user_email=None,
    user_role="proxy_admin",
    login_method="username_password",
    premium_user=False,
    auth_header_name="Authorization",
    disabled_non_admin_personal_key_creation=False,
    server_root_path="",
    password_reset_required=False,
)


@pytest.fixture
def hmac_digest(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    digest: Final = MagicMock(wraps=hmac.digest)
    monkeypatch.setattr("litellm.proxy.common_utils.fips_jwt.hmac", MagicMock(digest=digest))
    return digest


@pytest.mark.parametrize("algorithm, digest_name", [("HS256", "sha256"), ("HS384", "sha384"), ("HS512", "sha512")])
def test_fips_mode_computes_every_jwt_hmac_with_hmac_digest_and_the_same_bytes(
    fips_mode: None, hmac_digest: MagicMock, algorithm: str, digest_name: str
) -> None:
    token: Final = jwt.encode({"sub": "u"}, _HMAC_KEY, algorithm=algorithm)

    assert token == jwt.PyJWT().encode({"sub": "u"}, _HMAC_KEY, algorithm=algorithm)
    assert jwt.decode(token, _HMAC_KEY, algorithms=[algorithm]) == {"sub": "u"}
    assert [call.args[2] for call in hmac_digest.call_args_list] == [digest_name, digest_name]


def test_fips_mode_refuses_a_jwt_hmac_key_under_112_bits(fips_mode: None) -> None:
    token: Final = jwt.PyJWT().encode({"sub": "u"}, _SHORT_HMAC_KEY, algorithm="HS256")

    with pytest.raises(jwt.InvalidKeyError, match="at least 112 bits"):
        jwt.encode({"sub": "u"}, _SHORT_HMAC_KEY, algorithm="HS256")
    with pytest.raises(jwt.InvalidKeyError, match="at least 112 bits"):
        jwt.decode(token, _SHORT_HMAC_KEY, algorithms=["HS256"])


_SHORT_MASTER_KEYS: Final = ("sk-1234", "sk-short-key!", "é" * 6 + "x", "")
_SHORT_MASTER_KEY_IDS: Final = ("sk-1234", "13-ascii-bytes", "13-utf8-bytes-in-7-characters", "empty")


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
@pytest.mark.parametrize("master_key", _SHORT_MASTER_KEYS, ids=_SHORT_MASTER_KEY_IDS)
def test_fips_mode_refuses_to_start_with_a_master_key_under_112_bits(
    monkeypatch: pytest.MonkeyPatch, master_key: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", _HEX_SALT_KEY)
    with pytest.raises(FipsModeError) as refused:
        enforce_fips_mode({"fips_mode": True}, master_key=SecretStr(master_key))
    assert str(refused.value) == (
        "general_settings.fips_mode is on but the master key is too short. It signs dashboard sessions with HMAC, so "
        "fips_mode needs it to be at least 112 bits (14 bytes). Set a new master key such as "
        "sk-$(openssl rand -hex 32), or turn general_settings.fips_mode off. Stored secrets stay readable, since "
        "fips_mode encrypts them with LITELLM_SALT_KEY."
    )
    assert fips_mode_active() is False


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
@pytest.mark.parametrize(
    "master_key",
    ["sk-14-byte-key", "é" * 7, _HEX_SALT_KEY],
    ids=["14-ascii-bytes", "14-utf8-bytes-in-7-characters", "openssl-rand-hex-32"],
)
def test_every_master_key_fips_mode_starts_with_signs_a_dashboard_session(
    monkeypatch: pytest.MonkeyPatch, master_key: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", _HEX_SALT_KEY)
    enforce_fips_mode({"fips_mode": True}, master_key=SecretStr(master_key))

    token: Final = encode_ui_session_jwt(_UI_TOKEN, master_key)

    assert jwt.decode(token, master_key, algorithms=["HS256"])["user_id"] == "u"


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
def test_fips_mode_leaves_an_unset_master_key_to_the_master_key_boot_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", _HEX_SALT_KEY)
    enforce_fips_mode({"fips_mode": True}, master_key=None)
    assert fips_mode_active() is True


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
@pytest.mark.parametrize("general_settings", [{}, {"fips_mode": False}], ids=["unset", "off"])
@pytest.mark.parametrize("master_key", _SHORT_MASTER_KEYS, ids=_SHORT_MASTER_KEY_IDS)
def test_standard_mode_starts_whatever_the_master_key_looks_like(
    general_settings: Mapping[str, object], master_key: str
) -> None:
    enforce_fips_mode(general_settings, master_key=SecretStr(master_key))
    assert fips_mode_active() is False


@pytest.mark.usefixtures("fips_openssl_on_both_sides")
def test_a_master_key_refusal_neither_prints_the_key_nor_leaves_it_in_a_frame_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", _HEX_SALT_KEY)
    with pytest.raises(FipsModeError) as refused:
        enforce_fips_mode({"fips_mode": True}, master_key=SecretStr(_FRAME_SECRET))
    held_by: Final = tuple(
        frame.f_code.co_name for frame, _ in walk_tb(refused.tb) if _FRAME_SECRET in repr(frame.f_locals)
    )
    assert _FRAME_SECRET not in str(refused.value)
    assert held_by == ()


def test_turning_fips_mode_off_gives_jwt_its_own_hmac_back(fips_mode: None, hmac_digest: MagicMock) -> None:
    enforce_fips_mode({}, master_key=None)

    token: Final = jwt.encode({"sub": "u"}, _SHORT_HMAC_KEY, algorithm="HS256")

    assert jwt.decode(token, _SHORT_HMAC_KEY, algorithms=["HS256"]) == {"sub": "u"}
    hmac_digest.assert_not_called()


_AWS_SECRET_KEY: Final = "s" * 40
_SHORT_AWS_SECRET_KEY: Final = "nine-char"
_SIGV4_STRING_TO_SIGN: Final = (
    "AWS4-HMAC-SHA256\n20261208T000000Z\n20261208/us-east-1/bedrock/aws4_request\n" + "0" * 64
)


def _sigv4_signature(secret_key: str) -> str:
    request: Final = AWSRequest(method="POST", url="https://bedrock-runtime.us-east-1.amazonaws.com/model/m/invoke")
    request.context["timestamp"] = "20261208T000000Z"
    signer: Final = SigV4Auth(Credentials("AKIDEXAMPLE", secret_key), "bedrock", "us-east-1")
    return signer.signature(_SIGV4_STRING_TO_SIGN, request)


@pytest.fixture
def sigv4_hmac_digest(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    digest: Final = MagicMock(wraps=hmac.digest)
    monkeypatch.setattr("litellm.proxy.common_utils.fips_sigv4.hmac", MagicMock(digest=digest))
    return digest


def test_fips_mode_computes_every_sigv4_hmac_with_hmac_digest_and_the_same_signature(
    fips_mode: None, sigv4_hmac_digest: MagicMock
) -> None:
    signature: Final = _sigv4_signature(_AWS_SECRET_KEY)
    enforce_fips_mode({}, master_key=None)

    assert signature == _sigv4_signature(_AWS_SECRET_KEY)
    assert [call.args[2] for call in sigv4_hmac_digest.call_args_list] == ["sha256"] * 5


def test_fips_mode_refuses_a_sigv4_secret_key_under_112_bits(fips_mode: None) -> None:
    with pytest.raises(ValueError, match="at least 10 characters"):
        _sigv4_signature(_SHORT_AWS_SECRET_KEY)


_V4_SIGNER_NAMES: Final = ("v4", "v4-query", "s3v4", "s3v4-query")


class _CrtSigner(BaseSigner):
    """Stands in for botocore's CRT signers, which botocore maps v4 and s3v4 to when awscrt is installed."""


class _SentRequest(Exception):
    def __init__(self, request: AWSRequest) -> None:
        super().__init__()
        self.request: Final = request


@pytest.fixture
def crt_signers(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _V4_SIGNER_NAMES:
        monkeypatch.setitem(botocore.auth.AUTH_TYPE_MAPS, name, _CrtSigner)


def _send(request: AWSRequest, **_: object) -> None:
    raise _SentRequest(request)


def test_fips_mode_signs_boto3_requests_with_hmac_digest_where_botocore_picked_crt(
    crt_signers: None, fips_mode: None, sigv4_hmac_digest: MagicMock
) -> None:
    client: Final = botocore.session.get_session().create_client(
        "sts", region_name="us-east-1", aws_access_key_id="AKIDEXAMPLE", aws_secret_access_key=_AWS_SECRET_KEY
    )
    client.meta.events.register("before-send", _send)

    with pytest.raises(_SentRequest) as sent:
        client.get_caller_identity()

    assert b"Signature=" in sent.value.request.headers["Authorization"]
    assert [botocore.auth.AUTH_TYPE_MAPS[name] for name in _V4_SIGNER_NAMES] == [
        SigV4Auth,
        SigV4QueryAuth,
        S3SigV4Auth,
        S3SigV4QueryAuth,
    ]
    assert [call.args[2] for call in sigv4_hmac_digest.call_args_list] == ["sha256"] * 5


def test_turning_fips_mode_off_gives_botocore_its_crt_signers_and_its_own_hmac_back(
    crt_signers: None, fips_mode: None, sigv4_hmac_digest: MagicMock
) -> None:
    enforce_fips_mode({}, master_key=None)

    assert [botocore.auth.AUTH_TYPE_MAPS[name] for name in _V4_SIGNER_NAMES] == [_CrtSigner] * 4
    assert len(_sigv4_signature(_SHORT_AWS_SECRET_KEY)) == 64
    sigv4_hmac_digest.assert_not_called()


@pytest.fixture
def fips_mode_env_var(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LITELLM_FIPS_MODE", "true")
    yield
    monkeypatch.delenv("LITELLM_FIPS_MODE")
    enforce_fips_mode({}, master_key=None)


def _signs_with_hmac_digest(sigv4_hmac_digest: MagicMock) -> bool:
    sigv4_hmac_digest.reset_mock()
    _sigv4_signature(_AWS_SECRET_KEY)
    return sigv4_hmac_digest.call_count == 5


class _RdsClient:
    def __init__(self, sigv4_hmac_digest: MagicMock) -> None:
        self.sigv4_hmac_digest: Final = sigv4_hmac_digest
        self.provider_hmac_when_signing: Final[list[bool]] = []

    def generate_db_auth_token(self, *, DBHostname: str, Port: str, DBUsername: str, Region: str | None) -> str:
        self.provider_hmac_when_signing.append(_signs_with_hmac_digest(self.sigv4_hmac_digest))
        return "token"


@pytest.mark.parametrize("env, provider_hmac", [("true", True), ("false", False), (None, False)])
def test_the_rds_iam_token_is_signed_with_hmac_digest_when_the_fips_mode_environment_variable_is_on(
    monkeypatch: pytest.MonkeyPatch, sigv4_hmac_digest: MagicMock, env: str | None, provider_hmac: bool
) -> None:
    from litellm.proxy.auth.rds_iam_token import generate_iam_auth_token

    client: Final = _RdsClient(sigv4_hmac_digest)
    with monkeypatch.context() as environment:
        if env is not None:
            environment.setenv("LITELLM_FIPS_MODE", env)
        try:
            generate_iam_auth_token("db.us-east-1.rds.amazonaws.com", "5432", "user", client)
        finally:
            compute_sigv4_hmac_in_fips_provider(False)

    assert client.provider_hmac_when_signing == [provider_hmac]


@pytest.fixture
def aws_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", _AWS_SECRET_KEY)
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


def test_the_kms_decrypt_of_environment_variables_turns_on_hmac_digest_when_the_fips_mode_environment_variable_is_on(
    fips_mode_env_var: None, aws_environment: None, sigv4_hmac_digest: MagicMock
) -> None:
    from litellm.secret_managers.aws_secret_manager import decrypt_env_var

    before: Final = _signs_with_hmac_digest(sigv4_hmac_digest)

    with contextlib.suppress(ValueError):
        decrypt_env_var()

    assert (before, _signs_with_hmac_digest(sigv4_hmac_digest)) == (False, True)


def test_the_config_bucket_reader_turns_on_hmac_digest_when_the_fips_mode_environment_variable_is_on(
    fips_mode_env_var: None, aws_environment: None, sigv4_hmac_digest: MagicMock
) -> None:
    from litellm.proxy.common_utils.load_config_utils import s3_object_reader

    before: Final = _signs_with_hmac_digest(sigv4_hmac_digest)

    s3_object_reader("bucket")

    assert (before, _signs_with_hmac_digest(sigv4_hmac_digest)) == (False, True)


@pytest.mark.parametrize(
    "general_settings, source",
    [
        ({}, "LITELLM_FIPS_MODE"),
        ({"fips_mode": False}, "LITELLM_FIPS_MODE"),
        ({"fips_mode": True}, "general_settings.fips_mode"),
    ],
)
def test_a_fips_mode_refusal_names_what_turned_fips_mode_on(
    fips_openssl_on_both_sides: None,
    monkeypatch: pytest.MonkeyPatch,
    general_settings: Mapping[str, object],
    source: str,
) -> None:
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    with monkeypatch.context() as environment:
        environment.setenv("LITELLM_FIPS_MODE", "true")

        refusal: Final = fips_mode_refusal(general_settings, master_key=None)

    assert refusal is not None
    assert refusal.startswith(f"{source} is on but LITELLM_SALT_KEY is not set.")
    assert refusal.endswith(f"or turn {source} off.")


@pytest.mark.parametrize("general_settings", [{}, {"fips_mode": False}, {"fips_mode": "false"}])
@pytest.mark.parametrize("env", ["true", " TRUE "])
def test_the_fips_mode_environment_variable_turns_fips_mode_on_where_the_config_leaves_it_off(
    fips_mode: None, monkeypatch: pytest.MonkeyPatch, general_settings: Mapping[str, object], env: str
) -> None:
    enforce_fips_mode({}, master_key=None)
    with monkeypatch.context() as environment:
        environment.setenv("LITELLM_FIPS_MODE", env)
        environment.setenv("LITELLM_SALT_KEY", _HEX_SALT_KEY)

        enforce_fips_mode(general_settings, master_key=None)

    assert fips_mode_active()


@pytest.mark.parametrize("env", ["false", "1", "yes", ""])
def test_a_fips_mode_environment_variable_that_is_not_true_leaves_fips_mode_to_the_config(
    monkeypatch: pytest.MonkeyPatch, env: str
) -> None:
    with monkeypatch.context() as environment:
        environment.setenv("LITELLM_FIPS_MODE", env)

        enforce_fips_mode({}, master_key=None)

    assert not fips_mode_active()


def test_the_fips_mode_environment_variable_does_not_accept_a_fips_mode_that_is_not_a_boolean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as environment:
        environment.setenv("LITELLM_FIPS_MODE", "true")

        with pytest.raises(FipsModeError, match="is not a boolean"):
            enforce_fips_mode({"fips_mode": "yes"}, master_key=None)


class _OperatorHS256(HMACAlgorithm):
    pass


@pytest.fixture
def operator_hs256() -> Iterator[_OperatorHS256]:
    stock: Final = jwt.get_algorithm_by_name("HS256")
    operator: Final = _OperatorHS256(HMACAlgorithm.SHA256)
    jwt.unregister_algorithm("HS256")
    jwt.register_algorithm("HS256", operator)
    yield operator
    enforce_fips_mode({}, master_key=None)
    jwt.unregister_algorithm("HS256")
    jwt.register_algorithm("HS256", stock)


@pytest.fixture
def hs384_unregistered() -> Iterator[None]:
    stock: Final = jwt.get_algorithm_by_name("HS384")
    jwt.unregister_algorithm("HS384")
    yield
    jwt.register_algorithm("HS384", stock)


@pytest.mark.parametrize("general_settings", [{}, {"fips_mode": False}])
def test_fips_mode_off_leaves_an_algorithm_the_operator_registered_in_place(
    operator_hs256: _OperatorHS256, general_settings: Mapping[str, object]
) -> None:
    enforce_fips_mode(general_settings, master_key=None)

    assert jwt.get_algorithm_by_name("HS256") is operator_hs256


def test_turning_fips_mode_off_puts_back_the_algorithm_the_operator_registered(
    operator_hs256: _OperatorHS256, fips_mode: None
) -> None:
    assert jwt.get_algorithm_by_name("HS256") is not operator_hs256

    enforce_fips_mode({}, master_key=None)

    assert jwt.get_algorithm_by_name("HS256") is operator_hs256


@pytest.mark.parametrize("general_settings", [{}, {"fips_mode": False}])
def test_fips_mode_off_leaves_an_algorithm_the_operator_unregistered_out(
    hs384_unregistered: None, general_settings: Mapping[str, object]
) -> None:
    enforce_fips_mode(general_settings, master_key=None)

    with pytest.raises(NotImplementedError):
        jwt.get_algorithm_by_name("HS384")


def test_fips_mode_leaves_an_algorithm_the_operator_unregistered_out(hs384_unregistered: None, fips_mode: None) -> None:
    with pytest.raises(NotImplementedError):
        jwt.get_algorithm_by_name("HS384")


def test_fips_mode_refuses_a_ui_session_cookie_signed_with_a_master_key_under_112_bits(fips_mode: None) -> None:
    with pytest.raises(jwt.InvalidKeyError, match="at least 112 bits"):
        encode_ui_session_jwt(_UI_TOKEN, _SHORT_HMAC_KEY)


def test_fips_mode_signs_the_ui_session_cookie_with_hmac_digest(fips_mode: None, hmac_digest: MagicMock) -> None:
    token: Final = encode_ui_session_jwt(_UI_TOKEN, _HMAC_KEY)

    assert jwt.PyJWT().decode(token, _HMAC_KEY, algorithms=["HS256"])["user_id"] == "u"
    assert [call.args[0] for call in hmac_digest.call_args_list] == [_HMAC_KEY.encode()]


def test_standard_mode_signs_the_ui_session_cookie_with_a_short_master_key() -> None:
    token: Final = encode_ui_session_jwt(_UI_TOKEN, _SHORT_HMAC_KEY)

    assert jwt.decode(token, _SHORT_HMAC_KEY, algorithms=["HS256"])["user_id"] == "u"
