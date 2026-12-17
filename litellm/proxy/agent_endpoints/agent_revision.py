from base64 import b64decode, urlsafe_b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from hashlib import sha256
from json import dumps
from math import isfinite
from os import urandom
from types import MappingProxyType
from typing import Final, TypeAlias

from cryptography.exceptions import InvalidTag, UnsupportedAlgorithm
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import TypeAdapter, ValidationError

from litellm.proxy.common_utils import encrypt_decrypt_utils as _enc
from litellm.proxy.common_utils.fips import fips_mode_active

MAX_PROPOSAL_CONFIG_BYTES: Final[int] = 262_144
MAX_SNAPSHOT_NESTING_DEPTH: Final = 64
REVISION_ENVELOPE_PREFIX: Final[str] = "v1:acr-gcm:"
FIPS_REVISION_ENVELOPE_PREFIX: Final[str] = "v1:acr-fips-gcm:"
_FIPS_LABEL: Final[bytes] = b"litellm-agent-revision:aes-256-gcm:"
_MAP: Final = TypeAdapter(dict[object, object])
_SEQ: Final = TypeAdapter(list[object])
_JSON_OBJ: Final = TypeAdapter(dict[str, object])
_J: TypeAlias = None | bool | int | float | str
FrozenJsonValue: TypeAlias = _J | tuple["FrozenJsonValue", ...] | Mapping[str, "FrozenJsonValue"]


@dataclass(frozen=True, slots=True)
class Refused:
    http_status: int
    code: str
    message: str
    field: str | None = None
    current_version: int | None = None


class HistoryKeyUnavailable(Exception):
    http_status: Final[int] = 500
    code: Final[str] = "history_key_unavailable"


class UnreadableRevision(Exception):
    http_status: Final[int] = 409
    code: Final[str] = "unreadable_version"


def _s(v: object) -> str:
    if not isinstance(v, str):
        raise TypeError("Expected a string.")
    return v.encode("utf-8").decode("utf-8")


def _i(v: object) -> int | None:
    if v is not None and type(v) is not int:
        raise TypeError("Expected an integer or None.")
    return v


def _freeze(value: object, depth: int = 0) -> FrozenJsonValue:
    if depth > MAX_SNAPSHOT_NESTING_DEPTH:
        raise ValueError("Snapshot nesting exceeds maximum depth.")
    if isinstance(value, Mapping):
        return MappingProxyType({_s(k): _freeze(v, depth + 1) for k, v in _MAP.validate_python(value).items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, depth + 1) for item in _SEQ.validate_python(value))
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return _s(value)
    if isinstance(value, float) and isfinite(value):
        return value
    raise ValueError(f"Unsupported snapshot value: {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class ManagedAgentSnapshot:
    agent_name: str
    agent_card_params: Mapping[str, FrozenJsonValue] | None = None
    litellm_params: Mapping[str, FrozenJsonValue] | None = None
    static_headers: Mapping[str, str] | None = None
    extra_headers: tuple[str, ...] | None = None
    kill_switch: Mapping[str, FrozenJsonValue] | None = None
    enabled: bool = True
    execution_mode: str = "autonomous"
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    session_tpm_limit: int | None = None
    session_rpm_limit: int | None = None

    @staticmethod
    def _fm(v: object) -> Mapping[str, FrozenJsonValue] | None:
        if v is not None and not isinstance(v, Mapping):
            raise TypeError("Expected a mapping.")
        return None if v is None else MappingProxyType({_s(k): _freeze(x) for k, x in _MAP.validate_python(v).items()})

    @staticmethod
    def _fs(v: object) -> tuple[str, ...] | None:
        if v is not None and (isinstance(v, (str, bytes)) or not isinstance(v, Sequence)):
            raise TypeError("extra_headers must be a sequence of strings.")
        return None if v is None else tuple(_s(x) for x in _SEQ.validate_python(v))

    def __post_init__(self) -> None:
        if not (_s(self.agent_name).strip() and _s(self.execution_mode).strip() and type(self.enabled) is bool):
            raise ValueError("agent_name, execution_mode, and enabled must be valid.")
        _ = tuple(_i(x) for x in (self.tpm_limit, self.rpm_limit, self.session_tpm_limit, self.session_rpm_limit))
        h: Final = self.static_headers
        sh: Final = None if h is None else MappingProxyType({_s(k): _s(x) for k, x in _MAP.validate_python(h).items()})
        object.__setattr__(self, "agent_card_params", self._fm(self.agent_card_params))
        object.__setattr__(self, "litellm_params", self._fm(self.litellm_params))
        object.__setattr__(self, "static_headers", sh)
        object.__setattr__(self, "extra_headers", self._fs(self.extra_headers))
        object.__setattr__(self, "kill_switch", self._fm(self.kill_switch))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "ManagedAgentSnapshot":
        enabled: Final = raw.get("enabled", True)
        headers: Final = raw.get("static_headers")
        if type(enabled) is not bool or (headers is not None and not isinstance(headers, Mapping)):
            raise TypeError("enabled must be bool and static_headers a mapping.")
        return cls(
            agent_name=_s(raw.get("agent_name")),
            agent_card_params=cls._fm(raw.get("agent_card_params")),
            litellm_params=cls._fm(raw.get("litellm_params")),
            static_headers=None
            if headers is None
            else {_s(k): _s(v) for k, v in _MAP.validate_python(headers).items()},
            extra_headers=cls._fs(raw.get("extra_headers")),
            kill_switch=cls._fm(raw.get("kill_switch")),
            enabled=enabled,
            execution_mode=_s(raw.get("execution_mode", "autonomous")),
            tpm_limit=_i(raw.get("tpm_limit")),
            rpm_limit=_i(raw.get("rpm_limit")),
            session_tpm_limit=_i(raw.get("session_tpm_limit")),
            session_rpm_limit=_i(raw.get("session_rpm_limit")),
        )


def canonical_json_bytes(s: ManagedAgentSnapshot | FrozenJsonValue) -> bytes:
    def _d(o: object) -> object:
        if isinstance(o, MappingProxyType):
            return _MAP.validate_python(o)
        raise TypeError(f"Unsupported type: {type(o).__name__}")

    b: Final[object] = {f.name: getattr(s, f.name) for f in fields(s)} if isinstance(s, ManagedAgentSnapshot) else s
    return dumps(b, default=_d, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()


def check_proposal_size(payload: ManagedAgentSnapshot | bytes) -> Refused | None:
    b: Final = payload if isinstance(payload, bytes) else canonical_json_bytes(payload)
    if len(b) > MAX_PROPOSAL_CONFIG_BYTES:
        return Refused(413, "config_too_large", "Reduce the proposed configuration to 256 KiB or less.", "change")
    return None


def _key(signing_key: str | None) -> str:
    r: Final = _enc.get_salt_key() if signing_key is None else signing_key
    if not isinstance(r, str) or not r.strip():
        raise HistoryKeyUnavailable("Encryption key is unavailable.")
    return r


def encrypt_snapshot(snapshot: ManagedAgentSnapshot, *, signing_key: str | None = None) -> str:
    key, pt = _key(signing_key), canonical_json_bytes(snapshot)
    try:
        if not fips_mode_active():
            n, p = urandom(12), REVISION_ENVELOPE_PREFIX
            return p + urlsafe_b64encode(n + AESGCM(sha256(key.encode()).digest()).encrypt(n, pt, p.encode())).decode()
        sf: Final = _enc.fips_seal_with_derived_key(key, _FIPS_LABEL, FIPS_REVISION_ENVELOPE_PREFIX.encode(), pt)
        if sf is None:
            raise ValueError("FIPS provider unavailable.")
    except (OSError, ValueError, UnsupportedAlgorithm):
        raise HistoryKeyUnavailable("History key or encryption provider unavailable.") from None
    return FIPS_REVISION_ENVELOPE_PREFIX + urlsafe_b64encode(sf).decode("ascii")


def decrypt_snapshot(envelope: str, *, signing_key: str | None = None) -> ManagedAgentSnapshot:
    key, is_fips = _key(signing_key), envelope.startswith(FIPS_REVISION_ENVELOPE_PREFIX)
    p: Final = FIPS_REVISION_ENVELOPE_PREFIX if is_fips else REVISION_ENVELOPE_PREFIX

    def _fips(s: bytes) -> bytes:
        try:
            return _enc.fips_open_with_derived_key(key, _FIPS_LABEL, p.encode(), s)
        except ValueError:
            raise HistoryKeyUnavailable("Key fails FIPS requirements.") from None

    try:
        enc: Final = envelope.removeprefix(p)
        s: Final = b"" if enc == envelope else b64decode(enc + "=" * (-len(enc) % 4), altchars=b"-_", validate=True)
        if len(s) < 28:
            raise ValueError("Invalid or truncated revision envelope.")
        pt: Final = _fips(s) if is_fips else AESGCM(sha256(key.encode()).digest()).decrypt(s[:12], s[12:], p.encode())
        if set(obj := _JSON_OBJ.validate_json(pt)) - {f.name for f in fields(ManagedAgentSnapshot)}:
            raise ValueError("Snapshot payload has unexpected fields.")
        return ManagedAgentSnapshot.from_mapping(obj)
    except (InvalidTag, UnicodeDecodeError, ValidationError, ValueError, TypeError, RecursionError):
        raise UnreadableRevision("Snapshot cannot be decrypted or parsed.") from None
