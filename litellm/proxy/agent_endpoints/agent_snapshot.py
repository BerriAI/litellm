from base64 import b64decode, urlsafe_b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from hashlib import sha256
from json import dumps
from math import isfinite
from os import getenv, urandom
from types import MappingProxyType
from typing import Final, TypeAlias

from cryptography.exceptions import InvalidTag, UnsupportedAlgorithm
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import TypeAdapter, ValidationError

from litellm.proxy.agent_endpoints.change_refusal import HistoryKeyUnavailable, UnreadableRevision
from litellm.proxy.common_utils import encrypt_decrypt_utils as _enc
from litellm.proxy.common_utils.fips import fips_mode_active

# Deeper than the proxy itself stores, so an agent that saves today never fails to be recorded.
MAX_NESTING_DEPTH: Final = 128
_PREFIX: Final = "v1:acr-gcm:"
_FIPS_PREFIX: Final = "v1:acr-fips-gcm:"
_FIPS_LABEL: Final = b"litellm-agent-revision:aes-256-gcm:"
_NONCE_BYTES: Final = 12
_TAG_BYTES: Final = 16
_MAP: Final = TypeAdapter(dict[object, object])
_SEQUENCE: Final = TypeAdapter(list[object])
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_Scalar: TypeAlias = None | bool | int | float | str
FrozenJsonValue: TypeAlias = _Scalar | tuple["FrozenJsonValue", ...] | Mapping[str, "FrozenJsonValue"]
FrozenJsonObject: TypeAlias = Mapping[str, FrozenJsonValue]


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected a string.")
    return value.encode("utf-8").decode("utf-8")


def _enabled(value: object) -> bool:
    if type(value) is not bool:
        raise TypeError("enabled must be a bool.")
    return value


def _limit(value: object) -> int | None:
    if value is not None and type(value) is not int:
        raise TypeError("Expected an integer or None.")
    return value


def _frozen(value: object, depth: int = 0) -> FrozenJsonValue:
    if depth > MAX_NESTING_DEPTH:
        raise ValueError("Snapshot nesting exceeds maximum depth.")
    if isinstance(value, Mapping):
        return MappingProxyType(
            {_text(key): _frozen(item, depth + 1) for key, item in _MAP.validate_python(value).items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(item, depth + 1) for item in _SEQUENCE.validate_python(value))
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, float) and isfinite(value):
        return value
    raise ValueError(f"Unsupported snapshot value: {type(value).__name__}")


def _frozen_object(value: object) -> FrozenJsonObject | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("Expected a mapping.")
    return MappingProxyType({_text(key): _frozen(item) for key, item in _MAP.validate_python(value).items()})


def _frozen_headers(value: object) -> Mapping[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("static_headers must be a mapping.")
    return MappingProxyType({_text(key): _text(item) for key, item in _MAP.validate_python(value).items()})


def _frozen_names(value: object) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("extra_headers must be a sequence of strings.")
    return tuple(_text(item) for item in _SEQUENCE.validate_python(value))


@dataclass(frozen=True, slots=True, repr=False)
class AgentSnapshot:
    """An agent's configuration, deeply immutable and compared by canonical JSON. It prints no values, since some are credentials.

    Permissions, access groups and identity are left out on purpose: restoring an old version must not bring back access that was taken away.
    A new field records every agent once more at its next save, unless ``normalized`` makes its empty value equal to none.
    """

    agent_name: str
    agent_card_params: FrozenJsonObject | None = None
    litellm_params: FrozenJsonObject | None = None
    static_headers: Mapping[str, str] | None = None
    extra_headers: tuple[str, ...] | None = None
    kill_switch: FrozenJsonObject | None = None
    enabled: bool = True
    execution_mode: str = "autonomous"
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    session_tpm_limit: int | None = None
    session_rpm_limit: int | None = None

    def __post_init__(self) -> None:
        _text(self.agent_name)
        _text(self.execution_mode)
        _enabled(self.enabled)
        for limit in (self.tpm_limit, self.rpm_limit, self.session_tpm_limit, self.session_rpm_limit):
            _limit(limit)
        object.__setattr__(self, "agent_card_params", _frozen_object(self.agent_card_params))
        object.__setattr__(self, "litellm_params", _frozen_object(self.litellm_params))
        object.__setattr__(self, "static_headers", _frozen_headers(self.static_headers))
        object.__setattr__(self, "extra_headers", _frozen_names(self.extra_headers))
        object.__setattr__(self, "kill_switch", _frozen_object(self.kill_switch))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentSnapshot):
            return NotImplemented
        return same_configuration(self, other)

    def __hash__(self) -> int:
        return hash(canonical_json_bytes(self.normalized()))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "AgentSnapshot":
        return cls(
            agent_name=_text(raw.get("agent_name")),
            agent_card_params=_frozen_object(raw.get("agent_card_params")),
            litellm_params=_frozen_object(raw.get("litellm_params")),
            static_headers=_frozen_headers(raw.get("static_headers")),
            extra_headers=_frozen_names(raw.get("extra_headers")),
            kill_switch=_frozen_object(raw.get("kill_switch")),
            enabled=_enabled(raw.get("enabled", True)),
            execution_mode=_text(raw.get("execution_mode", "autonomous")),
            tpm_limit=_limit(raw.get("tpm_limit")),
            rpm_limit=_limit(raw.get("rpm_limit")),
            session_tpm_limit=_limit(raw.get("session_tpm_limit")),
            session_rpm_limit=_limit(raw.get("session_rpm_limit")),
        )

    def columns(self) -> FrozenJsonObject:
        return MappingProxyType({column.name: getattr(self, column.name) for column in fields(self)})

    def normalized(self) -> "AgentSnapshot":
        """The agents table cannot tell empty headers from absent ones, so neither does a comparison."""
        return replace(self, static_headers=self.static_headers or None, extra_headers=self.extra_headers or None)


def canonical_json_bytes(value: AgentSnapshot | FrozenJsonValue) -> bytes:
    def plain(item: object) -> object:
        if isinstance(item, MappingProxyType):
            return _MAP.validate_python(item)
        raise TypeError(f"Unsupported type: {type(item).__name__}")

    body: Final = value.columns() if isinstance(value, AgentSnapshot) else value
    return dumps(
        body, default=plain, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()


def same_configuration(left: AgentSnapshot, right: AgentSnapshot) -> bool:
    return canonical_json_bytes(left.normalized()) == canonical_json_bytes(right.normalized())


def _configured_history_key() -> str | None:
    key: Final = getenv("LITELLM_SALT_KEY") if fips_mode_active() else _enc.get_salt_key()
    return key if isinstance(key, str) and key.strip() else None


def _usable_key(signing_key: str | None) -> str:
    key: Final = _configured_history_key() if signing_key is None else signing_key
    if not isinstance(key, str) or not key.strip():
        raise HistoryKeyUnavailable("Encryption key is unavailable.")
    return key


def _standard_cipher(key: str) -> AESGCM:
    try:
        return AESGCM(sha256(key.encode()).digest())
    except UnicodeEncodeError:
        raise HistoryKeyUnavailable("Encryption key is not valid text.") from None


def seal(snapshot: AgentSnapshot, *, signing_key: str | None = None) -> str:
    key: Final = _usable_key(signing_key)
    plaintext: Final = canonical_json_bytes(snapshot)
    try:
        if not fips_mode_active():
            nonce: Final = urandom(_NONCE_BYTES)
            cipher: Final = _standard_cipher(key)
            return _PREFIX + urlsafe_b64encode(nonce + cipher.encrypt(nonce, plaintext, _PREFIX.encode())).decode()
        sealed: Final = _enc.fips_seal_with_derived_key(key, _FIPS_LABEL, _FIPS_PREFIX.encode(), plaintext)
    except (OSError, ValueError, UnsupportedAlgorithm):
        raise HistoryKeyUnavailable("History key or encryption provider unavailable.") from None
    if sealed is None:
        raise HistoryKeyUnavailable("FIPS provider unavailable.")
    return _FIPS_PREFIX + urlsafe_b64encode(sealed).decode("ascii")


def is_sealed(value: str) -> bool:
    return value.startswith((_PREFIX, _FIPS_PREFIX))


def _opened(envelope: str, key: str) -> bytes:
    fips: Final = fips_mode_active()
    prefix: Final = _FIPS_PREFIX if fips else _PREFIX
    encoded: Final = envelope.removeprefix(prefix)
    if encoded == envelope:
        raise ValueError("Not an envelope this mode writes.")
    sealed: Final = b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
    if len(sealed) < _NONCE_BYTES + _TAG_BYTES:
        raise ValueError("Truncated revision envelope.")
    if not fips:
        cipher: Final = _standard_cipher(key)
        return cipher.decrypt(sealed[:_NONCE_BYTES], sealed[_NONCE_BYTES:], prefix.encode())
    try:
        return _enc.fips_open_with_derived_key(key, _FIPS_LABEL, prefix.encode(), sealed)
    except ValueError:
        raise HistoryKeyUnavailable("Key fails FIPS requirements.") from None


def unseal(envelope: str, *, signing_key: str | None = None) -> AgentSnapshot:
    key: Final = _usable_key(signing_key)
    try:
        stored: Final = _JSON_OBJECT.validate_json(_opened(envelope, key))
        if stored.keys() - {column.name for column in fields(AgentSnapshot)}:
            raise ValueError("Snapshot payload has unexpected fields.")
        return AgentSnapshot.from_mapping(stored)
    except (InvalidTag, UnsupportedAlgorithm, OSError, ValidationError, ValueError, TypeError, RecursionError):
        raise UnreadableRevision("Snapshot cannot be decrypted or parsed.") from None


def opens(envelope: str, signing_key: str) -> bool:
    try:
        unseal(envelope, signing_key=signing_key)
    except (UnreadableRevision, HistoryKeyUnavailable):
        return False
    return True


def resealed(envelope: str, *, from_key: str, to_key: str) -> str | None:
    """The same configuration under ``to_key``. None when ``from_key`` cannot open it or it needs no change.

    Raises HistoryKeyUnavailable when ``to_key`` cannot encrypt, so that a rotation stops instead of skipping it.
    """
    if from_key == to_key:
        return None
    try:
        snapshot: Final = unseal(envelope, signing_key=from_key)
    except (UnreadableRevision, HistoryKeyUnavailable):
        return None
    return seal(snapshot, signing_key=to_key)
