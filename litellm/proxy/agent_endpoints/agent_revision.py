from base64 import b64decode, urlsafe_b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from hashlib import sha256
from json import dumps
from math import isfinite
from os import urandom
from types import MappingProxyType
from typing import Final, TypeAlias

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import TypeAdapter, ValidationError

from litellm.proxy.common_utils import encrypt_decrypt_utils as _enc
from litellm.proxy.common_utils.fips import fips_mode_active

MAX_PROPOSAL_CONFIG_BYTES: Final[int] = 262_144
REVISION_ENVELOPE_PREFIX: Final[str] = "v1:acr-gcm:"
FIPS_REVISION_ENVELOPE_PREFIX: Final[str] = "v1:acr-fips-gcm:"
_FIPS_LABEL: Final[bytes] = b"litellm-agent-revision:aes-256-gcm:"
_MAP: Final = TypeAdapter(dict[object, object])
_SEQ: Final = TypeAdapter(list[object])
_JSON_OBJ: Final = TypeAdapter(dict[str, object])
_J: TypeAlias = None | bool | int | float | str
FrozenJsonValue: TypeAlias = _J | tuple["FrozenJsonValue", ...] | Mapping[str, "FrozenJsonValue"]
REVISION_STATUSES: Final = frozenset({"proposed", "deployed", "rejected", "withdrawn"})
PROPOSAL_KINDS: Final = frozenset({"proposal_create", "proposal_edit"})
REVISION_KINDS: Final = PROPOSAL_KINDS | {"admin_create", "admin_edit", "admin_delete", "rollback", "legacy_baseline"}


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


def _freeze(root: object) -> FrozenJsonValue:
    work: Final = list[tuple[int, int, object]]([(0, 0, root)])
    done: Final = list[FrozenJsonValue]()
    while work:
        op, depth, item = work.pop()
        if op:
            ks = tuple(_s(k) for k in _SEQ.validate_python(item)) if op == 1 else ()
            vals = tuple(done.pop() for _ in range(len(ks) if op == 1 else int(str(item))))
            done.append(MappingProxyType(dict(zip(ks, vals, strict=True))) if op == 1 else vals)
        elif depth > 64:
            raise ValueError("Snapshot nesting exceeds maximum depth.")
        elif isinstance(item, Mapping):
            m = _MAP.validate_python(item)
            work.extend(((1, depth, tuple(_s(k) for k in m)), *((0, depth + 1, x) for x in m.values())))
        elif isinstance(item, (list, tuple)):
            work.extend(((2, depth, len(sq := _SEQ.validate_python(item))), *((0, depth + 1, x) for x in sq)))
        elif item is None or isinstance(item, (bool, int)):
            done.append(item)
        elif isinstance(item, str):
            done.append(_s(item))
        elif isinstance(item, float) and isfinite(item):
            done.append(item)
        else:
            raise ValueError(f"Unsupported snapshot value: {type(item).__name__}")
    return done[0]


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
        g, en, sh_raw = raw.get, raw.get("enabled", True), raw.get("static_headers")
        if type(en) is not bool or (sh_raw is not None and not isinstance(sh_raw, Mapping)):
            raise TypeError("enabled must be bool and static_headers a mapping.")
        c: Final = None if sh_raw is None else {_s(k): _s(x) for k, x in _MAP.validate_python(sh_raw).items()}
        a, b = cls._fm(g("agent_card_params")), cls._fm(g("litellm_params"))
        d, e = cls._fs(g("extra_headers")), cls._fm(g("kill_switch"))
        t, r, st, sr = _i(g("tpm_limit")), _i(g("rpm_limit")), _i(g("session_tpm_limit")), _i(g("session_rpm_limit"))
        return cls(_s(g("agent_name")), a, b, c, d, e, en, _s(g("execution_mode", "autonomous")), t, r, st, sr)


def canonical_json_bytes(s: ManagedAgentSnapshot) -> bytes:
    def _d(o: object) -> object:
        if isinstance(o, MappingProxyType):
            return _MAP.validate_python(o)
        raise TypeError(f"Unsupported type: {type(o).__name__}")

    b: Final[Mapping[str, object]] = {f.name: getattr(s, f.name) for f in fields(ManagedAgentSnapshot)}
    return dumps(b, default=_d, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()


def check_proposal_size(payload: ManagedAgentSnapshot | bytes) -> Refused | None:
    b: Final = payload if isinstance(payload, bytes) else canonical_json_bytes(payload)
    return None if len(b) <= MAX_PROPOSAL_CONFIG_BYTES else Refused(413, "config_too_large", "Too large.", "change")


def _key(signing_key: str | None) -> str:
    r: Final = _enc.get_salt_key() if signing_key is None else signing_key
    if not isinstance(r, str) or not r.strip():
        raise HistoryKeyUnavailable("Encryption key is unavailable.")
    return r


def encrypt_snapshot(snapshot: ManagedAgentSnapshot, *, signing_key: str | None = None) -> str:
    key, pt = _key(signing_key), canonical_json_bytes(snapshot)
    if not fips_mode_active():
        n, p = urandom(12), REVISION_ENVELOPE_PREFIX
        return p + urlsafe_b64encode(n + AESGCM(sha256(key.encode()).digest()).encrypt(n, pt, p.encode())).decode()
    try:
        sf: Final = _enc.fips_seal_with_derived_key(key, _FIPS_LABEL, FIPS_REVISION_ENVELOPE_PREFIX.encode(), pt)
        if sf is None:
            raise ValueError("FIPS provider unavailable.")
    except ValueError:
        raise HistoryKeyUnavailable("Key fails FIPS requirements or provider unavailable.") from None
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


@dataclass(frozen=True, slots=True)
class RevisionRow:
    resource_type: str
    resource_id: str
    kind: str
    status: str
    created_by: str
    team_id: str | None = None
    team_generation: int | None = None
    made_from: int | None = None
    version: int | None = None
    restored_from: int | None = None
    config: str | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None
    note: str | None = None


def validate_revision_row(row: RevisionRow) -> Refused | None:
    def _bad(msg: str, field: str) -> Refused:
        return Refused(400, "invalid_revision_row", msg, field=field)

    v, mf, rf, tg, dep = row.version, row.made_from, row.restored_from, row.team_generation, row.status == "deployed"
    if not (row.resource_type.strip() and row.resource_id.strip() and row.created_by.strip()):
        return _bad("identity fields are required.", "resource_id")
    if row.status not in REVISION_STATUSES or row.kind not in REVISION_KINDS:
        return _bad("invalid status or kind.", "status" if row.status not in REVISION_STATUSES else "kind")
    if any(x is not None and type(x) is not int for x in (v, mf, rf, tg)) or dep != (v is not None) or (v or 0) < 0:
        return _bad("deployed requires integer version >= 0; others null.", "version")
    if (row.config is not None) if row.kind == "admin_delete" else not (row.config and row.config.strip()):
        return _bad("admin_delete requires null config; others non-empty.", "config")
    if row.kind in PROPOSAL_KINDS:
        db, dec = (row.decided_by or "").strip(), bool((row.decided_by or "").strip()) and row.decided_at is not None
        if row.status == "proposed" and (row.decided_by is not None or row.decided_at is not None):
            return _bad("proposed rows require null decision fields.", "decided_by")
        if row.status != "proposed" and (not dec or (row.status == "withdrawn") != (db == row.created_by.strip())):
            return _bad("terminal proposal decision fields invalid.", "decided_by")
        if row.status == "rejected" and not (row.note and row.note.strip()):
            return _bad("rejected proposals require non-blank note.", "note")
        if not (row.team_id or "").strip() or (tg or 0) < 1 or rf is not None:
            return _bad("proposals require team_id, team_generation >= 1, null restored_from.", "team_id")
        if row.kind == "proposal_create":
            return _bad("invalid proposal_create.", "made_from") if mf is not None or (dep and v != 1) else None
        return _bad("invalid proposal_edit.", "made_from") if mf is None or mf < 0 or (dep and v != mf + 1) else None
    if not dep or any(x is not None for x in (row.decided_by, row.decided_at, row.team_id, tg, mf)):
        return _bad("non-proposal rows require deployed and null fields.", "status")
    if row.kind == "rollback":
        return None if rf is not None and 0 <= rf < (v or 0) else _bad("invalid rollback.", "restored_from")
    ok_v: Final = v == 0 if row.kind == "legacy_baseline" else (v == 1 if row.kind == "admin_create" else (v or 0) >= 1)
    return None if rf is None and ok_v else _bad(f"invalid {row.kind}.", "version" if rf is None else "restored_from")
